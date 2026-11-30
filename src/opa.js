import { OPA_URL } from './config.js';
import { HttpError } from './errors.js';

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
