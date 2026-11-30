"""OPA 取证引擎（平台侧车）。

对外提供三件事，全部来自同一套"零伪造训练"的证据：

1. 检测      —— 多个 real-only 检测器集成的真伪概率（含每个成员的分数，便于解释）
2. 定位      —— 8 个具名面部部位各自的证据强度，并给出一张叠加图
3. 开集归因  —— 把一个目录下的样本注册成"工具原型"，查询图按余弦相似度投票，
                新工具只要放进目录即可，不需要重新训练任何东西

设计原则：
* 权重与训练仓库解耦：只通过环境变量指向 OPA/weights，不复制大文件；
* 无伪造标签：这里的任何阈值都来自真实图（检测成员是 real-only 训练，
  归因是检索式，白化统计来自图库里的真实图）；
* 每个输出都能解释：分数按成员拆开、部位有名字、归因能看到支持样本。
"""
from __future__ import annotations

import base64
import io
import json
import os
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from model import PARTS, PART_ZH, DetectorNet, LocaliserAIO, face_landmarks, part_masks


def l2n(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)

SZ = 256
GRID = 32          # 证据栅格边长（复用平台详情页的 heatmap 展示）
DEFAULT_WEIGHTS = r"E:\sysu-exchange\Projects\OPA\weights"
DET_MEMBERS = ["ffpp_sbiL", "ffpp_sbiL_b", "sbiL_cnxb"]
LOC_CKPT = "aio_loconly"


def _to_tensor(im: Image.Image, resample=Image.BICUBIC) -> torch.Tensor:
    a = np.asarray(im.convert("RGB").resize((SZ, SZ), resample), np.float32) / 255.
    return torch.from_numpy(a).permute(2, 0, 1)


class OpaEngine:
    def __init__(self,
                 weights_dir: str | None = None,
                 yunet: str | None = None,
                 device: str | None = None):
        self.wdir = Path(weights_dir or os.environ.get("OPA_WEIGHTS_DIR", DEFAULT_WEIGHTS))
        self.yunet = yunet or os.environ.get(
            "OPA_YUNET", str(self.wdir / "face" / "yunet.onnx"))
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()
        self.loaded: dict[str, object] = {}
        self.note: list[str] = []
        self.gallery: dict[str, np.ndarray] = {}
        self.gallery_samples: dict[str, np.ndarray] = {}
        # 每个主干一套白化统计（loc + 各检测器），融合嵌入用
        self._whitens: dict[str, tuple] = {}
        self.gallery_meta: dict[str, object] = {}
        # 开集拒识阈值：由支持集留一法 + 真实图两组相似度分布决定（无标签）
        self.attr_threshold: tuple | None = None
        self.attr_stats: dict[str, float | None] | None = None
        self._whiten: tuple[np.ndarray, np.ndarray] | None = None
        # 参考分布：一组**真实图**的集成分数（排序后），用来把原始分数换成百分位。
        # 这是 real-only 路线的核心可部署性主张：不需要任何伪造样本或标签。
        self.ref_scores: np.ndarray | None = None
        self.ref_meta: dict[str, object] = {}
        self._load()
        self._load_default_calibration()

    def _load_default_calibration(self):
        p = Path(__file__).with_name("calibration.json")
        if not p.exists():
            self.note.append("缺少 calibration.json，检测分数只能给原始值（未标定）")
            return
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            self.ref_scores = np.asarray(d["scores"], np.float32)
            self.ref_meta = {k: d[k] for k in ("source", "n") if k in d}
        except Exception as exc:      # noqa: BLE001
            self.note.append(f"calibration.json 读取失败：{exc}")

    def _percentile(self, score: float) -> float | None:
        """这一分数高于参考集中多少比例的真实图像（0-100）"""
        if self.ref_scores is None or len(self.ref_scores) < 20:
            return None
        i = int(np.searchsorted(self.ref_scores, score, side="right"))
        return 100.0 * i / len(self.ref_scores)

    # ------------------------------------------------------------ loading
    def _load(self):
        self.loc = None
        p = self.wdir / f"{LOC_CKPT}.pt"
        if p.exists():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            m = LocaliserAIO()
            m.load_state_dict(ck["model"])
            self.loc = m.to(self.device).eval()
            self.loaded["localiser"] = LOC_CKPT
        else:
            self.note.append(f"缺少定位/归因权重 {p}")

        self.dets = {}
        for name in DET_MEMBERS:
            q = self.wdir / f"{name}.pt"
            if not q.exists():
                continue
            ck = torch.load(q, map_location="cpu", weights_only=False)
            bb = (ck.get("args") or {}).get("backbone", "cnxt")
            m = DetectorNet(bb)
            m.load_state_dict(ck["model"])
            self.dets[name] = m.to(self.device).eval()
            self.loaded.setdefault("detectors", []).append(name)
        if not self.dets:
            self.note.append("缺少检测权重 ffpp_sbiL*.pt，检测将不可用")

    # ------------------------------------------------------------ inference
    @torch.no_grad()
    def _det_scores(self, im: Image.Image) -> dict[str, float]:
        out = {}
        for name, m in self.dets.items():
            xb = _to_tensor(im, Image.BILINEAR).unsqueeze(0).to(self.device)
            s = (torch.sigmoid(m(xb)) + torch.sigmoid(m(torch.flip(xb, dims=[3])))) / 2
            out[name] = float(s.item())
        return out

    @torch.no_grad()
    def _loc(self, im: Image.Image):
        xb = _to_tensor(im, Image.BICUBIC).unsqueeze(0).to(self.device)
        det, reg, emb = self.loc(xb)
        det2, reg2, emb2 = self.loc(torch.flip(xb, dims=[3]))
        parts = torch.sigmoid((reg + reg2) / 2)[0].float().cpu().numpy()
        emb = F.normalize((F.normalize(emb, dim=-1) + F.normalize(emb2, dim=-1)) / 2, dim=-1)
        return float(torch.sigmoid(det).item()), parts, emb[0].float().cpu().numpy()

    def _overlay(self, im: Image.Image, scores: np.ndarray, top: list[int]):
        """把被判为可疑的部位画成半透明红色区域。

        同时返回一张 32x32 的**证据栅格**：每个部位按其证据强度加权后取最大值。
        平台的详情面板本来就会画 heatmap（heatmap + heatmapSize），
        这样我们的部位证据可以直接复用同一套展示，而不是另开一个页面。
        """
        base = im.convert("RGB").resize((SZ, SZ), Image.BICUBIC)
        got = face_landmarks(np.asarray(base), self.yunet)
        ov = Image.new("RGBA", (SZ, SZ), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        grid = np.zeros((GRID, GRID), np.float32)
        if got is None:
            dr.rectangle([4, 4, SZ - 5, SZ - 5], outline=(255, 190, 0, 220), width=2)
        else:
            box, lm = got
            pm = part_masks(box, lm, (SZ, SZ))
            for j in range(len(PARTS)):
                m = (pm[PARTS[j]] > 127).astype(np.float32)
                if m.sum() == 0:
                    continue
                small = np.asarray(Image.fromarray((m * 255).astype(np.uint8))
                                   .resize((GRID, GRID), Image.BILINEAR), np.float32) / 255.
                grid = np.maximum(grid, small * float(scores[j]))
            for j in top:
                m = pm[PARTS[j]] > 127
                layer = np.zeros((SZ, SZ, 4), np.uint8)
                layer[m] = (255, 60, 60, 110)
                ov = Image.alpha_composite(ov, Image.fromarray(layer, "RGBA"))
            x, y, w, h = [int(v) for v in box]
            dr = ImageDraw.Draw(ov)
            dr.rectangle([x, y, x + w, y + h], outline=(80, 220, 160, 230), width=2)
        out = Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii"), grid.reshape(-1).tolist()

    def analyze(self, raw: bytes) -> dict:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = im.size
        res: dict[str, object] = {"size": [w, h]}

        # ---- 1. detection (ensemble of real-only detectors)
        if self.dets:
            per = self._det_scores(im)
            vals = np.array(list(per.values()), float)
            ens = float(vals.mean())
            pct = self._percentile(ens)
            res["detection"] = {
                "ensemble": ens,
                "members": per,
                "spread": float(vals.max() - vals.min()),
                "percentile": pct,
                "reference": self.ref_meta.get("source"),
                "reference_n": self.ref_meta.get("n"),
                # 判据：高于参考真实图的 95% 分位就算可疑（阈值来自真实图，零标签）
                "flagged": (pct is not None and pct >= 95.0),
            }
        # ---- 2. localisation + embedding
        if self.loc is not None:
            det_s, parts, emb = self._loc(im)
            order = np.argsort(-parts)
            res["parts"] = [
                {"name": PARTS[j], "zh": PART_ZH[PARTS[j]], "score": float(parts[j])}
                for j in order]
            res["derived_detection"] = det_s
            top2 = [int(j) for j in order[:2]]
            overlay_b64, grid = self._overlay(im, parts, top2)
            res["overlay"] = overlay_b64
            res["heatmap"] = grid           # 32x32，平台详情页直接画
            res["heatmapSize"] = GRID
            res["evidence"] = {
                "top1": PART_ZH[PARTS[int(order[0])]],
                "top2": [PART_ZH[PARTS[int(j)]] for j in top2],
                "top1_score": float(parts[order[0]]),
            }
            # ---- 3. open-set attribution (only if a gallery was registered)
            if self.gallery:
                q = np.asarray(self._fused([im])[0], np.float32).reshape(-1)
                q = q / (np.linalg.norm(q) + 1e-9)
                # 每个工具原型可能带前导维度，压平后再点积，避免 (1,) 形状拿去 float()
                sims = {t: float(np.dot(q, np.asarray(p, np.float32).reshape(-1)))
                        for t, p in self.gallery.items()}
                ranked = sorted(sims.items(), key=lambda kv: -kv[1])
                vals = np.array([v for _, v in ranked], np.float64)
                top1 = float(vals[0])
                margin = float(vals[0] - vals[1]) if len(vals) > 1 else 0.0
                z = float((top1 - vals.mean()) / (vals.std() + 1e-9))
                votes = None
                if self.attr_threshold is not None:
                    t1, tm, tz = self.attr_threshold
                    votes = int(top1 >= t1) + int(margin >= tm) + int(z >= tz)
                if votes is None:
                    decision = "属于已注册工具"
                elif votes == 3:
                    decision = "属于已注册工具（高置信）"
                elif votes == 2:
                    decision = "可能属于该工具，但证据不足，建议人工复核"
                else:
                    decision = "未知工具（拒识）"
                res["attribution"] = {
                    "top": [{"tool": t, "similarity": s} for t, s in ranked[:3]],
                    "margin": margin,
                    "gallery_size": len(self.gallery),
                    # 开集拒识：三条统计量（top1 / margin / z）各自与阈值比较，
                    # 三条全过才判"已注册"，两条过判"证据不足"，否则拒识。
                    "signals": {"top1": round(top1, 4), "margin": round(margin, 4),
                                "z": round(z, 4)},
                    "thresholds": ([round(float(v), 4) for v in self.attr_threshold]
                                   if self.attr_threshold is not None else None),
                    "votes": votes,
                    "accepted": (votes == 3) if votes is not None else True,
                    "decision": decision,
                    "stats": ({k: (round(v, 4) if isinstance(v, float) else v)
                               for k, v in (self.attr_stats or {}).items()} or None),
                }
        if self.note:
            res["notes"] = self.note
        return res

    # ------------------------------------------------------------ gallery
    @torch.no_grad()
    def _embed_paths(self, paths: list[Path]) -> np.ndarray:
        out = []
        for i in range(0, len(paths), 16):
            ts = []
            for p in paths[i:i + 16]:
                try:
                    with Image.open(p) as im:
                        ts.append(_to_tensor(im, Image.BICUBIC))
                except Exception:
                    continue
            if not ts:
                continue
            xb = torch.stack(ts).to(self.device)
            _, _, e1 = self.loc(xb)
            _, _, e2 = self.loc(torch.flip(xb, dims=[3]))
            out.append(F.normalize((F.normalize(e1, dim=-1) + F.normalize(e2, dim=-1)) / 2,
                                   dim=-1).float().cpu().numpy())
        return np.concatenate(out, 0) if out else np.zeros((0, 768), np.float32)

    # ---- 多主干融合嵌入 -------------------------------------------------
    # 实测（docs/53）：把"目标不同、都是零伪造训练"的几个主干各自白化后拼接，
    # 5-way 10-shot 从 0.703 提到 0.798。查询只需多几次前向，训练侧完全不变。
    @torch.no_grad()
    def _raw_trunk(self, trunk: str, paths: list[Path]) -> np.ndarray:
        """原始特征（未白化）：trunk='loc' 用定位/归因模型，否则用同名检测器"""
        out = []
        if trunk == "loc":
            model = self.loc
            hook = None
        else:
            model = self.dets.get(trunk)
            if model is None:
                return np.zeros((0, 768), np.float32)
            store = {}

            def _hook(m, i, o):
                store["f"] = i[0]

            hook = model.net.classifier[0].register_forward_hook(_hook)
        for i in range(0, len(paths), 16):
            ts = []
            for item in paths[i:i + 16]:
                try:
                    if isinstance(item, Image.Image):
                        ts.append(_to_tensor(item, Image.BICUBIC))
                    else:
                        with Image.open(item) as im:
                            ts.append(_to_tensor(im, Image.BICUBIC))
                except Exception:
                    continue
            if not ts:
                continue
            xb = torch.stack(ts).to(self.device)
            if trunk == "loc":
                _, _, f1 = model(xb)
                _, _, f2 = model(torch.flip(xb, dims=[3]))
            else:
                model(xb)
                f1 = store["f"].flatten(1)
                model(torch.flip(xb, dims=[3]))
                f2 = store["f"].flatten(1)
            out.append(F.normalize(F.normalize(f1.float(), dim=-1)
                                   + F.normalize(f2.float(), dim=-1), dim=-1).cpu().numpy())
        if hook is not None:
            hook.remove()
        return np.concatenate(out, 0) if out else np.zeros((0, 768), np.float32)

    def _trunk_names(self) -> list[str]:
        return ["loc"] + sorted(self.dets)

    def _fit_trunk_whitens(self, paths: list[Path]) -> int:
        """每个主干单独拟白化，统计量只来自真实图"""
        from sklearn.covariance import ledoit_wolf
        self._whitens = {}
        n_used = 0
        for tr in self._trunk_names():
            X = self._raw_trunk(tr, paths)
            if len(X) < 30:
                continue
            mu = X.mean(0, keepdims=True)
            C, _ = ledoit_wolf(X, assume_centered=False)
            w, V = np.linalg.eigh(C)
            self._whitens[tr] = (mu, V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-8))) @ V.T)
            n_used = max(n_used, len(X))
        return n_used

    def _fused(self, items) -> np.ndarray:
        """各主干白化后拼接；未拟合到的主干退化为原始 L2。

        items 可以是路径，也可以是已打开的 PIL 图像（在线查询用）。
        """
        paths = items
        parts = []
        for tr in self._trunk_names():
            X = self._raw_trunk(tr, paths)
            if len(X) == 0:
                continue
            if tr in self._whitens:
                mu, M = self._whitens[tr]
                X = l2n((X - mu.reshape(-1)) @ M)
            else:
                X = l2n(X)
            parts.append(X)
        if not parts:
            return np.zeros((0, 768), np.float32)
        return np.concatenate(parts, 1)

    def register_gallery(self, root: str, force: bool = False) -> dict:
        """root 下每个子目录当作一个"工具"，每张图是一个支持样本。

        `real` 子目录（若有）只用于估计白化统计，不进原型。
        """
        if self.loc is None:
            return {"ok": False, "error": "定位/归因权重未加载"}
        base = Path(root)
        if not base.is_dir():
            return {"ok": False, "error": f"目录不存在：{root}"}
        with self.lock:
            real_paths: list[Path] = []
            protos: dict[str, np.ndarray] = {}
            meta: dict[str, int] = {}
            raw_support: dict[str, np.ndarray] = {}
            for sub in sorted(p for p in base.iterdir() if p.is_dir()):
                # 规范化的 k-shot 工具集把注册样本放在 <tool>/support；
                # 若存在就只读那一层，避免把 query 也当支持样本（会虚高）
                sdir = sub / "support"
                src = sdir if sdir.is_dir() else sub
                files = [q for q in sorted(src.rglob("*"))
                         if q.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
                if not files:
                    continue
                if sub.name.lower() in ("real", "_real"):
                    real_paths += files
                    continue
                if not files:
                    continue
                raw_support[sub.name] = files
                meta[sub.name] = len(files)
            if not raw_support:
                return {"ok": False, "error": "没有找到任何工具子目录"}

            # 白化：优先用图库里的 real 子目录；其次用**同级目录**的 real
            # （规范化 k-shot 工具集就是 tools/ 与 real/ 并列）；最后才退化到图库自身。
            # 用伪造样本估计白化会让余弦相似度整体塌到 0.01 量级，排序也随之失真。
            ref = list(real_paths)
            if not ref:
                sib = base.parent / "real"
                if sib.is_dir():
                    ref = [q for q in sorted(sib.rglob("*"))
                           if q.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
            if not ref:
                ref = [q for sub in base.iterdir() if sub.is_dir()
                       for q in list(sub.rglob("*"))[:40]
                       if q.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
            # 多主干：每个主干各自用真实图拟白化，然后把支持样本拼到同一空间
            self._whitens = {}
            self._whiten = None
            if len(ref) >= 30:
                self._fit_trunk_whitens(ref)
            samples = {t: self._fused(P) for t, P in raw_support.items()}
            protos = {t: l2n(S.mean(0)) for t, S in samples.items()}
            X_ref = self._fused(ref) if (ref and samples) else None
            self.gallery = protos
            self.gallery_samples = samples
            # 阈值：已知工具（留一法）与真实图的相似度分布之间取 Youden 最佳点
            self.attr_threshold, self.attr_stats = self._fit_reject_threshold(
                protos, samples, X_ref)
            self.gallery_meta = {"root": str(base), "per_tool": meta,
                                 "real_samples": len(ref),
                                 "whitened": bool(getattr(self, "_whitens", {})),
                                 "trunks": list(getattr(self, "_whitens", {})),
                                 "reject_thresholds": ([round(float(v), 4)
                                                         for v in self.attr_threshold]
                                                        if self.attr_threshold is not None
                                                        else None),
                                 "known_sim": (round(self.attr_stats["known_mean"], 4)
                                               if self.attr_stats else None),
                                 "unknown_sim": (round(self.attr_stats["unknown_mean"], 4)
                                                 if self.attr_stats else None)}
            return {"ok": True, **self.gallery_meta}

    def _fit_reject_threshold(self, protos: dict, samples: dict, X_ref: np.ndarray | None):
        """用**无标签**的两组样本定三条开集拒识阈值（top1 / margin / z-score）。

        known  : 每个支持样本对它自己工具的**留一法**原型相似度（排除自己）；
        unknown: 真实图（不属于任何工具）与所有原型的最佳相似度及其派生的 margin / z。
        每条统计量各取 Youden 点（TPR - FPR 最大）；
        判据为"三条同时满足才算已注册工具"，2/3 视为证据不足、0-1/3 视为拒识。
        这样"未知"完全由真实图 + 支持集定义，不需要任何伪造标签。
        """
        try:
            names = list(protos)
            P = np.stack([protos[t] for t in names])

            def signals(Q):
                S = Q @ P.T
                srt = np.sort(S, axis=1)
                top1 = srt[:, -1]
                margin = srt[:, -1] - srt[:, -2] if S.shape[1] > 1 else np.zeros(len(S))
                z = (top1 - S.mean(1)) / (S.std(1) + 1e-9)
                return np.stack([top1, margin, z], 1)

            known = []
            for t in names:
                S = samples[t]
                if len(S) < 3:
                    continue
                for j in range(len(S)):
                    rest = np.delete(S, j, axis=0)
                    proto = l2n(rest.mean(0))
                    sims = rest @ proto
                    srt = np.sort(sims)
                    known.append([float(srt[-1]),
                                  float(srt[-1] - srt[-2]) if len(srt) > 1 else 0.0,
                                  float((srt[-1] - sims.mean()) / (sims.std() + 1e-9))])
            if not known:
                return None, None
            known = np.asarray(known, np.float32)
            if X_ref is None or len(X_ref) < 10:
                t1, tm, tz = (float(np.percentile(known[:, c], 5)) for c in range(3))
                return (t1, tm, tz), {"known_mean": float(known[:, 0].mean()),
                                      "unknown_mean": None, "youden": None}
            unk = signals(self._apply_whiten(X_ref))
            ths, youdens = [], []
            for c in range(3):
                best, best_t = -1.0, float(np.percentile(known[:, c], 5))
                for th in np.unique(np.concatenate([known[:, c], unk[:, c]])):
                    tpr = float((known[:, c] >= th).mean())
                    fpr = float((unk[:, c] >= th).mean())
                    if tpr - fpr > best:
                        best, best_t = tpr - fpr, float(th)
                ths.append(best_t)
                youdens.append(best)
            stats = {"known_mean": float(known[:, 0].mean()),
                     "unknown_mean": float(unk[:, 0].mean()),
                     "youden_top1": float(youdens[0]),
                     "youden_margin": float(youdens[1]),
                     "youden_z": float(youdens[2])}
            return tuple(ths), stats
        except Exception:
            return None, None

    def _apply_whiten(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, np.float32)
        if self._whiten is None:
            return Z / (np.linalg.norm(Z, axis=-1, keepdims=True) + 1e-9)
        mu, M = self._whiten
        return np.stack([l2n((z - mu.reshape(-1)) @ M) for z in Z]) if len(Z) else Z

    def calibrate(self, root: str) -> dict:
        """用一批**真实图**重定参考分布（不需要任何伪造样本或标签）。

        目录里可以是平铺的图片，也可以有一个 
eal 子目录；子目录优先。
        """
        if not self.dets:
            return {"ok": False, "error": "检测权重未加载"}
        base = Path(root)
        if not base.is_dir():
            return {"ok": False, "error": f"目录不存在：{root}"}
        files = [q for q in sorted(base.rglob("*"))
                 if q.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
        sub = [q for q in files if q.parent.name.lower() in ("real", "_real")]
        if sub:
            files = sub
        files = files[:2000]
        if len(files) < 20:
            return {"ok": False, "error": f"真实图太少（{len(files)} 张），至少 20 张"}
        scores = []
        for p in files:
            try:
                with Image.open(p) as im:
                    s = self._det_scores(im.convert("RGB"))
            except Exception:
                continue
            scores.append(float(np.mean(list(s.values()))))
        if len(scores) < 20:
            return {"ok": False, "error": "有效真实图不足"}
        self.ref_scores = np.asarray(sorted(scores), np.float32)
        self.ref_meta = {"source": f"用户提供：{base.name}", "n": len(scores)}
        return {"ok": True, "n": len(scores), "p50": float(np.percentile(scores, 50)),
                "p95": float(np.percentile(scores, 95))}

    def status(self) -> dict:
        return {
            "ok": self.loc is not None or bool(self.dets),
            "device": self.device,
            "weights_dir": str(self.wdir),
            "loaded": self.loaded,
            "localiser": self.loc is not None,
            "detectors": sorted(self.dets),
            "gallery": self.gallery_meta or None,
            "calibration": self.ref_meta or None,
            "notes": self.note,
        }
