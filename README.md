# AIGC_Detection_System

基于 [Effort](https://github.com/YZY-stack/Effort-AIGI-Detection)的 AI 生成图像鉴别平台。

- Node.js 单进程服务，页面为单页应用
- 支持单张 / 整个文件夹上传，逐张检测
- 模型下拉选择、加载进度与状态展示
- 结果表格、伪造概率分布、简易统计
- 导出 JSON（文件名 -> 鉴别结果）

## 快速开始

```bash
npm install
npm start
```

默认访问 `http://localhost:3100`。若端口被占用，服务会自动尝试后续端口；也可在 PowerShell 中用 `$env:PORT=3000; npm start` 指定端口。

## 模型权重

在谷歌网盘上下载权重

training on FaceForensics++:

`https://drive.google.com/file/d/1GlJ1y4xmTdqV0FfIcyBwNNU6cQird9DR/view`

training on GenImage (sdv1.4):

`https://drive.google.com/file/d/1UXf1hC9FC1yV93uKwXSkdtepsgpIAU9d/view`

training on Chameleon (sdv1.4):

`https://drive.google.com/file/d/1m4fyJecABU-Yk3bJ4b1WhUwQa0xCkMLI/view`

`weight/` 目录下放置 Effort 的 `.pth` 权重，平台从该目录自动发现模型：

- `weight/effort_clip_L14_trainOn_chameleon.pth`
- `weight/effort_clip_L14_trainOn_FaceForensic.pth`
- `weight/effort_clip_L14_trainOn_sdv14.pth`

Node.js 通过 ONNX Runtime 推理，因此需要把 `.pth` 转换为 `.onnx`，输出到 `weight/onnx/`。

```bash
# 一次性安装转换依赖（Python 3.10+）
python -m venv tools/.venv
tools\.venv\Scripts\python.exe -m pip install torch "transformers==4.57.1" onnx

# 逐个转换（文件名与 .pth 保持一致）
tools\.venv\Scripts\python.exe tools\export_onnx.py --weights weight\effort_clip_L14_trainOn_chameleon.pth --output weight\onnx\effort_clip_L14_trainOn_chameleon.onnx
```

脚本会把 Effort 的 SVD 残差分量折叠回普通线性层，导出的模型与原始检测器数值等价（已验证误差 < 1e-6），同时输出 `logits` 与 16×16 的分类头热力图 `heatmap`。

未转换的模型会在页面中标记为“未转换”，无法加载。

## 目录结构

```
src/
  server.js      Express 启动与错误处理
  routes.js      /api 路由
  models.js      权重扫描、ONNX 会话加载（含进度）、串行推理
  image.js       图片预处理（224x224、CLIP 归一化）
  config.js      路径、端口、归一化参数等配置
public/          单页前端（HTML / CSS / 原生 JS）
tools/           pth -> onnx 导出脚本
weight/          权重文件（已加入 .gitignore）
```

## API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/models` | 模型列表与加载状态 |
| POST | `/api/models/:id/load` | 后台加载模型，前端轮询状态 |
| POST | `/api/detect` | 单图检测，multipart 字段 `image`，可选 `name` |

检测返回：

```json
{
  "file": "cat.jpg",
  "model": "effort_clip_L14_trainOn_chameleon",
  "label": "fake",
  "fakeProbability": 0.9312,
  "realProbability": 0.0688,
  "elapsedMs": 986
}
```

前端导出的 JSON 为 `文件名 -> { label, fake_probability, real_probability, elapsed_ms }`。

## 说明

- 默认按整图缩放到 224x224 推理；`FaceForensic` 权重在训练时使用对齐后的人脸，检测人脸图时效果更好。
- CPU 推理单张约 1 秒（视机器而定），批量检测为逐张串行。
- `weight/` 已在 `.gitignore` 中，权重与转换产物不会提交到仓库。

## 取证模块（OPA · 零伪造训练）

平台内置一套「训练完全不使用任何伪造样本」的取证模型，入口在页面顶部导航的 **取证** 标签
（`public/forensics.html`）。它同时给出三件事：

| 能力 | 输出 |
|---|---|
| **检测** | 多个 real-only 检测器集成的分数，并换算成“高于参考真实图的比例”（百分位） |
| **定位** | 8 个具名部位（额头/左右眼/鼻/嘴/下巴/左右颊）的证据强度 + 叠加图 |
| **开集归因** | 把目录注册成工具图库后可给出最可能的生成工具（k-shot 检索，新工具无需重训） |

### 为什么用百分位而不是概率

检测器的原始 sigmoid 是**未标定**的（在 Celeb-DF 真实帧上中位数就有 0.86），直接当概率会
把大量真实照片判成伪造。因此平台改为报告

> 这张图的分数高于参考集中多少比例的真实图像

参考集默认来自 `opa_service/calibration.json`（训练同域的真实帧），也可以在页面上用**你自己领域的
真实图**重定阈值——不需要任何伪造样本或标注。这正是该方法的可部署性主张。

### 启动

```powershell
# 1) 取证侧车（Python + PyTorch，默认 3210）
start_opa.bat
#    等价于：$env:OPA_WEIGHTS_DIR="...\OPA\weights"; python opa_service\server.py

# 2) 平台（Node，默认 3100）
npm start
```

侧车与权重解耦：只通过环境变量指向训练仓库，不复制大文件。

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `OPA_WEIGHTS_DIR` | `E:\sysu-exchange\Projects\OPA\weights` | 权重目录（`aio_loconly.pt`、`ffpp_sbiL*.pt`、`face\yunet.onnx`） |
| `OPA_YUNET` | `%OPA_WEIGHTS_DIR%\face\yunet.onnx` | YuNet 人脸检测器（部位几何用） |
| `OPA_PORT` | `3210` | 侧车端口 |
| `OPA_URL` | `http://127.0.0.1:3210` | 平台侧访问侧车的地址 |

### 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/opa/status` | 已加载模型 / 参考分布 / 图库状态 |
| POST | `/api/opa/analyze` | `multipart/form-data`，字段 `image`；返回检测百分位、部位证据、叠加图、归因 |
| POST | `/api/opa/calibrate` | `{dir}`，用一批真实图重定阈值（零标签） |
| POST | `/api/opa/gallery` | `{dir}`，每个子目录 = 一个生成工具，注册后即可归因 |
| POST | `/api/opa/gallery/reset` | 清空图库 |

### 自检

```powershell
python opa_service\make_calibration.py --n 600   # 重新生成默认参考分布
python opa_service\selftest.py                   # 直连侧车的冒烟测试
node  tools\opa_e2e_test.mjs                      # 走平台 API 的端到端测试
```

## 取证模型（OPA）· 零伪造训练

平台内置一套「训练完全不使用任何伪造样本」的取证模型，在**分析页面**的模型下拉选单里选择
**“OPA 真伪取证（零伪造训练）”** 即可，与其它模型共用同一套结果表格、详情侧栏、统计与导出。

### 它给出的三件事

| 能力 | 在界面上的位置 |
|---|---|
| **检测** | 行内判定 + 伪造/真实概率条；详情里写明“可疑度 = 分数高于参考真实图的比例” |
| **定位** | 详情里的 8 个具名部位证据条形 + 热力图（复用平台的 heatmap 画布）+ 部位叠加图 |
| **开集归因** | 详情里给出最可能的生成工具与相似度（需要先在“关于”页注册工具图库） |

### 为什么分数不是概率

检测器的原始 sigmoid **未标定**（Celeb-DF 真实帧的中位数就有 0.86），直接当概率会把大量真实照片
判成伪造。平台因此报告

> 可疑度 = 这张图的分数高于参考集中多少比例的真实图像

参考集默认来自 `opa_service/calibration.json`（训练同域真实帧），也可在**关于 → 取证模型**里
用你自己领域的真实图重定阈值（`POST /api/opa/calibrate`，零标签、零伪造）。

同一处还可以注册工具图库（`POST /api/opa/gallery`）：每个子目录是一个工具，
样本取 `<tool>/support/`（若存在），因此不会把 query 当支持样本。
现成的工具集：`E:\datasets\kshot_tools\tools`（25 个工具，见该目录 README）。

### 实测（走平台 API）

| 项目 | 数值 |
|---|---|
| 检测：同域参考下的真实/伪造 | 真实 pct 70.8（不报警）、伪造 pct 97.5（报警） |
| 归因：25 工具 top-1（20-shot，多主干融合） | **62.7%**（chance 4%）；5-way 情节 **79.8% @10-shot** |
| 单图耗时 | 150–250 ms（GPU） |

### 启动

```powershell
start_opa.bat     # 侧车（Python + PyTorch，默认 3210）
npm start         # 平台（默认 3100）
```

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `OPA_WEIGHTS_DIR` | `E:\sysu-exchange\Projects\OPA\weights` | 权重目录（`aio_loconly.pt`、`ffpp_sbiL*.pt`、`face\yunet.onnx`） |
| `OPA_YUNET` | `%OPA_WEIGHTS_DIR%\face\yunet.onnx` | YuNet 人脸检测器（部位几何用） |
| `OPA_PORT` / `OPA_URL` | `3210` / `http://127.0.0.1:3210` | 侧车端口 / 平台侧访问地址 |

侧车与权重解耦：只通过环境变量指向训练仓库，不复制大文件。

### 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/models` | 含虚拟模型 `opa-forensics` |
| POST | `/api/detect` | `model=opa-forensics` 时由侧车回答，返回与其它模型一致的结构 |
| GET | `/api/opa/status` | 模型 / 参考分布 / 图库状态 |
| POST | `/api/opa/calibrate` | `{dir}` 用真实图重定阈值 |
| POST | `/api/opa/gallery` | `{dir}` 注册工具图库（子目录 = 工具） |

### 自检

```powershell
python opa_service\make_calibration.py --n 600   # 重新生成默认参考分布
python opa_service\selftest.py                   # 直连侧车
node  tools\opa_e2e_test.mjs                      # 走平台 API
node  tools\opa_gallery_check.mjs                 # 归因准确率抽查
```

### 开集拒识（新）

归因是开集任务，因此系统不会硬选一个最像的工具。注册图库时会用**无标签**的两组样本定三条阈值
（都取 Youden 点）：

- `known`：每个支持样本对它自己工具的**留一法**原型相似度；
- `unknown`：真实图（不属于任何工具）对全部原型的最佳相似度及其派生的 margin / z。

判定时三条统计量各自与阈值比较，**3/3 判已注册（高置信）· 2/3 判证据不足建议复核 · 0–1/3 判未知工具（拒识）**。

留一工具（25 折）实测：

| 规则 | 未知工具拒识率 | 已知工具接受率 | 接受后 top-1 |
|---|---|---|---|
| 仅 top1 | 0.318 | 0.818 | 0.635 |
| 仅 margin | 0.647 | 0.513 | 0.772 |
| 仅 z | 0.793 | 0.398 | 0.802 |
| **三条全过（单主干）** | 0.832 | 0.356 | 0.850 |
| **三条全过（三主干融合，当前部署）** | **0.842** | 0.366 | **0.927** |

即：**把未注册工具挡掉 83%，被接受的 36% 里有 85% 正确**——宁可拒识也不瞎猜，符合取证场景。

复现：`python opa_service\openset_eval.py`
