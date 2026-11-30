import { OPA_URL } from './config.js';
import { HttpError } from './errors.js';

/** 虚拟模型 id：不走 ONNX，直接由 OPA 侧车回答 */
export const OPA_MODEL_ID = 'opa-forensics';
export const OPA_MODEL_NAME = 'OPA 真伪取证（零伪造训练）';

/**
 * OPA 取证侧车（Python）的转发层。
 *
 * 平台本身不跑 PyTorch：Node 只负责把图片/指令转发到本地侧车，
 * 侧车返回「检测分数 + 百分位 + 8 部位证据 + 叠加图 + 开集归因」。
 * 侧车不可用时给出明确提示，而不是让前端看到 500。
 */
const TIMEOUT_MS = Number(process.env.OPA_TIMEOUT_MS) || 120_000;

async function call(path, { method = 'GET', body } = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const response = await fetch(`${OPA_URL}${path}`, {
      method,
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });
    const text = await response.text();
    let payload = null;
    try {
      payload = text ? JSON.parse(text) : null;
    } catch {
      payload = { error: text };
    }
    if (!response.ok) {
      throw new HttpError(response.status, payload?.error ?? 'OPA 侧车返回错误');
    }
    return payload;
  } catch (error) {
    if (error instanceof HttpError) throw error;
    if (error.name === 'AbortError') {
      throw new HttpError(504, 'OPA 侧车响应超时');
    }
    throw new HttpError(
      503,
      `无法连接 OPA 侧车（${OPA_URL}）。请先启动：python opa_service/server.py`,
    );
  } finally {
    clearTimeout(timer);
  }
}

export const opaStatus = () => call('/health');

export const opaAnalyze = (base64, name) =>
  call('/analyze', { method: 'POST', body: { image: base64, name } });

export const opaCalibrate = (dir) =>
  call('/calibrate', { method: 'POST', body: { dir } });

export const opaGallery = (dir, force = false) =>
  call('/gallery', { method: 'POST', body: { dir, force } });

export const opaGalleryReset = () =>
  call('/gallery/reset', { method: 'POST', body: {} });

/**
 * 把侧车的分析结果映射成平台既有的结果结构，让 OPA 与其它模型共用同一套
 * 表格 / 详情 / 统计 / 导出，而不需要一个独立页面。
 *
 * 注意分数语义：我们的检测器**没有标定好的概率**（Celeb-DF 真实帧的中位数就有 0.86），
 * 所以 fakeProbability 用的是「可疑度」= 分数高于参考集中真实图像的百分比。
 * 详情面板会明确写出这一点，不能当成校准过的概率去用。
 */
export function opaDetectResult(payload, elapsedMs) {
  const det = payload?.detection ?? {};
  const pct = Number.isFinite(det.percentile) ? det.percentile : null;
  const suspicion = pct == null ? 0.5 : Math.min(1, Math.max(0, pct / 100));
  const label = det.flagged ? 'fake' : 'real';
  return {
    model: OPA_MODEL_ID,
    label,
    fakeProbability: suspicion,
    realProbability: 1 - suspicion,
    elapsedMs: Math.round(elapsedMs),
    percentiles: pct,
    heatmap: Array.isArray(payload?.heatmap) ? payload.heatmap : null,
    heatmapSize: payload?.heatmapSize ?? null,
    opa: {
      ensemble: det.ensemble ?? null,
      members: det.members ?? {},
      spread: det.spread ?? null,
      percentile: pct,
      reference: det.reference ?? null,
      referenceN: det.reference_n ?? null,
      flagged: Boolean(det.flagged),
      derivedDetection: payload?.derived_detection ?? null,
      parts: Array.isArray(payload?.parts) ? payload.parts : [],
      evidence: payload?.evidence ?? null,
      overlay: payload?.overlay ?? null,
      attribution: payload?.attribution ?? null,
      notes: payload?.notes ?? [],
    },
  };
}
