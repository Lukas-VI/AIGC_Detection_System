"""OPA 取证网络：结构与训练仓库 `OPA/code/opa` 严格一致的推理副本。

为什么单独重写而不是 import 研究代码：研究脚本带着数据集扫描、argparse、
训练循环等一堆依赖，部署侧只需要三个前向。这里的张量形状、SRM 核、
部位几何都与训练时逐字相同，权重可以直接 load_state_dict。

两个网络：
  LocaliserAIO  —— aio_loconly.pt：8 个具名部位的证据头 + 768 维嵌入（归因用）
  DetectorNet   —— ffpp_sbiL*.pt：整脸真伪判别（多个成员做 rank 平均集成）

两者都是"零伪造训练"：只用真实人脸 + 由真实人脸自行合成的伪伪造。
"""
from __future__ import annotations

import threading

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PARTS = ["forehead", "eye_l", "eye_r", "nose", "mouth", "chin", "cheek_l", "cheek_r"]
PART_ZH = {
    "forehead": "额头", "eye_l": "左眼", "eye_r": "右眼", "nose": "鼻子",
    "mouth": "嘴部", "chin": "下巴", "cheek_l": "左颊", "cheek_r": "右颊",
}


def srm_kernels() -> torch.Tensor:
    k = [np.array([[0, 0, 0], [-1, 2, -1], [0, 0, 0]], np.float32),
         np.array([[0, -1, 0], [0, 2, 0], [0, -1, 0]], np.float32),
         np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)]
    return torch.from_numpy(np.stack(k)[:, None])


SRM = srm_kernels()


def _widen_stem_torchvision(net, n_in=6):
    """把 convnext 的第一层卷积从 3 通道扩到 6 通道（RGB | 高通残差）"""
    st = net.features[0][0]
    c1 = st.out_channels
    new = nn.Conv2d(n_in, c1, st.kernel_size, st.stride, bias=st.bias is not None)
    with torch.no_grad():
        new.weight[:, :3] = st.weight
        mw = st.weight.mean(1) * 0.5
        for j in range(3, n_in):
            new.weight[:, j] = mw
        if new.bias is not None:
            new.bias.copy_(st.bias)
    net.features[0][0] = new
    return net


class LocaliserAIO(nn.Module):
    """aio_loconly.pt：定位 + 归因嵌入（检测为派生）"""

    def __init__(self, n_parts: int = len(PARTS)):
        super().__init__()
        from torchvision.models import convnext_tiny
        self.net = convnext_tiny(weights=None)          # 权重全部来自 ckpt
        self.net = _widen_stem_torchvision(self.net, 6)
        self.net.classifier[-1] = nn.Identity()
        self.det = nn.Linear(768, 1)
        self.reg = nn.Linear(768, n_parts)

    def forward(self, x):
        r = F.conv2d(x, SRM.to(x.device), padding=1, groups=3)
        f = self.net(torch.cat([x, r], 1))
        if f.ndim > 2:
            f = self.net.avgpool(f)
            f = self.net.classifier[0](f)
            f = f.flatten(1)
        return self.det(f).view(-1), self.reg(f), f


class DetectorNet(nn.Module):
    """ffpp_sbiL*.pt：整脸真伪判别（tiny 或 base，按 ckpt 的 args.backbone 决定）"""

    def __init__(self, backbone: str = "cnxt"):
        super().__init__()
        from torchvision.models import convnext_base, convnext_tiny
        self.net = (convnext_base if backbone == "cnxb" else convnext_tiny)(weights=None)
        self.net = _widen_stem_torchvision(self.net, 6)
        self.net.classifier[-1] = nn.Linear(self.net.classifier[-1].in_features, 1)

    def forward(self, x):
        r = F.conv2d(x, SRM.to(x.device), padding=1, groups=3)
        out = self.net(torch.cat([x, r], 1))
        return out.view(out.shape[0])


# ---------------------------------------------------------------- 部位几何
# YuNet 的 setInputSize 是**检测器对象上的全局状态**，而侧车是多线程 HTTP，
# 两个请求同时设置不同尺寸就会触发
#   cv::dnn ... (-215:Assertion failed) buf.shape() == m.shape()
# 所以检测器必须每线程一份，并且只在尺寸变化时设置。
_LOCAL = threading.local()


def _yunet(weights: str):
    det = getattr(_LOCAL, "det", None)
    if det is None or getattr(_LOCAL, "path", None) != weights:
        import cv2
        det = cv2.FaceDetectorYN.create(weights, "", (320, 320), 0.5, 0.3, 5000)
        _LOCAL.det = det
        _LOCAL.path = weights
        _LOCAL.size = None
    return det


def face_landmarks(rgb: np.ndarray, yunet_path: str):
    """返回 (box, 5 landmarks) 或 None；box = (x, y, w, h)

    任何异常都退化成「没找到脸」，绝不让一个奇怪尺寸的图片把整个请求打成 500。
    """
    try:
        import cv2
        rgb = np.ascontiguousarray(rgb)
        h, w = rgb.shape[:2]
        if h < 32 or w < 32:
            return None
        det = _yunet(yunet_path)
        if getattr(_LOCAL, "size", None) != (w, h):
            det.setInputSize((w, h))
            _LOCAL.size = (w, h)
        _, faces = det.detect(np.ascontiguousarray(rgb[..., ::-1]))
        if faces is None or len(faces) == 0:
            return None
        f = max(faces, key=lambda v: float(v[-1]))
        return np.asarray(f[:4], np.float32), np.asarray(f[4:14], np.float32).reshape(5, 2)
    except Exception:
        return None


def part_masks(box, lm, shape):
    """8 个具名部位的椭圆掩膜（与训练时同一套几何）"""
    import cv2
    h, w = shape
    x, y, fw, fh = box
    cx, cy = x + fw / 2, y + fh / 2
    eye_l, eye_r, nose, ml, mr = lm
    out = {}

    def ell(cx_, cy_, ax, ay):
        m = np.zeros((h, w), np.uint8)
        cv2.ellipse(m, (int(cx_), int(cy_)), (max(2, int(ax)), max(2, int(ay))),
                    0, 0, 360, 255, -1)
        return m

    out["forehead"] = ell(cx, y + fh * 0.16, fw * 0.40, fh * 0.20)
    out["eye_l"] = ell(eye_l[0], eye_l[1], fw * 0.13, fh * 0.075)
    out["eye_r"] = ell(eye_r[0], eye_r[1], fw * 0.13, fh * 0.075)
    out["nose"] = ell(nose[0], nose[1], fw * 0.11, fh * 0.13)
    out["mouth"] = ell((ml[0] + mr[0]) / 2, (ml[1] + mr[1]) / 2, fw * 0.20, fh * 0.10)
    out["chin"] = ell(cx, y + fh * 0.88, fw * 0.22, fh * 0.12)
    out["cheek_l"] = ell(cx - fw * 0.25, cy + fh * 0.10, fw * 0.14, fh * 0.14)
    out["cheek_r"] = ell(cx + fw * 0.25, cy + fh * 0.10, fw * 0.14, fh * 0.14)
    return out
