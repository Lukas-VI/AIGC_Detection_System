// End-to-end check through the platform's HTTP API (not the sidecar directly).
import { readFileSync } from 'node:fs';
import { basename } from 'node:path';

const BASE = process.env.BASE || 'http://127.0.0.1:3199';
const index = readFileSync('D:/celebdf_frames/index.csv', 'utf8').trim().split(/\r?\n/);
const header = index[0].split(',');
const col = (name) => header.indexOf(name);
const rows = index.slice(1).map((line) => {
  const parts = line.split(',');
  return { path: parts[col('path')], label: parts[col('label')] };
});
const pick = (label, n) => rows.filter((r) => r.label === label).slice(n, n + 1)[0];

async function analyze(row) {
  const form = new FormData();
  form.append('image', new Blob([readFileSync(row.path)]), basename(row.path));
  const response = await fetch(`${BASE}/api/opa/analyze`, { method: 'POST', body: form });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error);
  return payload;
}

const status = await (await fetch(`${BASE}/api/opa/status`)).json();
console.log('status:', JSON.stringify(status.calibration), '| detectors:', status.detectors.join(','));

for (const [label, n] of [['real', 3], ['fake', 3]]) {
  const row = pick(label, n);
  const out = await analyze(row);
  const d = out.detection;
  console.log(
    `${label.padEnd(4)} ${basename(row.path).padEnd(26)} ` +
      `pct=${d.percentile.toFixed(1).padStart(5)} flag=${String(d.flagged).padEnd(5)} ` +
      `top=${out.evidence?.top1 ?? '-'}(${out.evidence?.top1_score.toFixed(2) ?? '-'}) ` +
      `overlay=${Math.round((out.overlay?.length ?? 0) * 0.75 / 1024)}KB`,
  );
}

const calib = await (
  await fetch(`${BASE}/api/opa/calibrate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ dir: 'D:/celebdf_frames/real_sample' }),
  })
).json().catch((e) => ({ ok: false, error: String(e) }));
console.log('calibrate(missing dir) ->', JSON.stringify(calib).slice(0, 120));
