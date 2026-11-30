import { Router } from 'express';
import multer from 'multer';
import { MAX_UPLOAD_BYTES } from './config.js';
import { HttpError, asyncHandler } from './errors.js';
import { imageToTensor } from './image.js';
import { modelManager } from './models.js';
import { opaAnalyze, opaCalibrate, opaDetectResult, opaGallery, opaGalleryReset, opaStatus,
         OPA_MODEL_ID } from './opa.js';
import {
  MULTIMODAL_MODEL_ID,
  detectWithProvider,
  getProviderSettings,
  updateProviderSettings,
} from './multimodal.js';

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { files: 1, fileSize: MAX_UPLOAD_BYTES },
});

export const api = Router();

api.get('/models', asyncHandler(async (req, res) => {
  res.json(await modelManager.list());
}));

api.post('/models/:id/load', asyncHandler(async (req, res) => {
  const model = await modelManager.startLoad(req.params.id);
  res.status(202).json({ model });
}));

api.post('/models/:id/unload', asyncHandler(async (req, res) => {
  const model = await modelManager.unload(req.params.id);
  res.json({ model });
}));

/** 多模态提供商设置（Base URL / 模型 / 是否已配置 Key） */
api.get('/multimodal/config', asyncHandler(async (req, res) => {
  res.json(getProviderSettings());
}));

api.post('/multimodal/config', asyncHandler(async (req, res) => {
  res.json(updateProviderSettings(req.body ?? {}));
}));

api.post('/detect', upload.single('image'), asyncHandler(async (req, res) => {
  if (!req.file) {
    throw new HttpError(400, '请上传一张图片');
  }

  // 文件名由前端单独传递，避免 multipart 对中文文件名编码不一致
  const name = typeof req.body.name === 'string' && req.body.name
    ? req.body.name
    : req.file.originalname;

  // 指定本次推理使用的模型；未指定时使用最后加载的模型
  const modelId = typeof req.body.model === 'string' && req.body.model ? req.body.model : undefined;

  // 多模态模型通过外部 API 判定，不经过 ONNX 预处理
  if (modelId === MULTIMODAL_MODEL_ID) {
    const result = await detectWithProvider({
      buffer: req.file.buffer,
      mime: req.file.mimetype,
      prompt: typeof req.body.prompt === 'string' ? req.body.prompt : '',
    });
    res.json({ file: name, ...result });
    return;
  }

  // OPA 取证模型由本地 Python 侧车回答，结果结构与其它模型一致，
  // 因此直接复用同一套结果表格 / 详情 / 统计 / 导出
  if (modelId === OPA_MODEL_ID) {
    const startedAt = Date.now();
    const base64 = req.file.buffer.toString('base64');
    const payload = await opaAnalyze(base64, name);
    res.json({ file: name, ...opaDetectResult(payload, Date.now() - startedAt) });
    return;
  }

  const tensor = await imageToTensor(req.file.buffer);
  const result = await modelManager.infer(tensor, modelId);

  res.json({ file: name, ...result });
}));

/* ===== OPA 真伪取证：转发到本地 Python 侧车（零伪造训练） ===== */

const opaUpload = multer({
  storage: multer.memoryStorage(),
  limits: { files: 1, fileSize: MAX_UPLOAD_BYTES },
});

api.get('/opa/status', asyncHandler(async (req, res) => {
  res.json(await opaStatus());
}));

/** 单图分析：检测百分位 + 8 个具名部位证据 + 叠加图 + 开集归因 */
api.post('/opa/analyze', opaUpload.single('image'), asyncHandler(async (req, res) => {
  if (!req.file) throw new HttpError(400, '缺少图片文件');
  const base64 = req.file.buffer.toString('base64');
  res.json(await opaAnalyze(base64, req.file.originalname ?? ''));
}));

/** 用一批真实图重定检测阈值（零标签、零伪造样本） */
api.post('/opa/calibrate', asyncHandler(async (req, res) => {
  const dir = req.body?.dir;
  if (!dir) throw new HttpError(400, '缺少 dir');
  res.json(await opaCalibrate(dir));
}));

/** 注册归因图库：每个子目录 = 一个生成工具 */
api.post('/opa/gallery', asyncHandler(async (req, res) => {
  const dir = req.body?.dir;
  if (!dir) throw new HttpError(400, '缺少 dir');
  res.json(await opaGallery(dir, Boolean(req.body?.force)));
}));

api.post('/opa/gallery/reset', asyncHandler(async (req, res) => {
  res.json(await opaGalleryReset());
}));
