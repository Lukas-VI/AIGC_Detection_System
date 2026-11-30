// Verify: (1) OPA appears as a normal model, (2) /api/detect returns the shared result
// shape, (3) a registered k-shot gallery no longer crashes /analyze.
import { readFileSync } from 'node:fs';
import { basename } from 'node:path';

const BASE = process.env.BASE || 'http://127.0.0.1:3199';

const index = readFileSync('D:/celebdf_frames/index.csv', 'utf8').trim().split(/\r?\n/);
const header = index[0].split(',');
const rows = index.slice(1).map((line) => {
  const parts = line.split(',');
  return { path: parts[header.indexOf('path')], label: parts[header.indexOf('label')] };
});
const pick = (label, n) => rows.filter((r) => r.label === label)[n];

const models = await (await fetch(`${BASE}/api/models`)).json();
const opa = models.models.find((m) => m.id === 'opa-forensics');
console.log('model list contains OPA:', Boolean(opa), JSON.stringify(opa ?? {}).slice(0, 160));

const load = await (
  await fetch(`${BASE}/api/models/opa-forensics/load`, { method: 'POST' })
).json();
console.log('load ->', JSON.stringify(load).slice(0, 140));

async function detect(row) {
  const form = new FormData();
  form.append('image', new Blob([readFileSync(row.path)]), basename(row.path));
  form.append('name', basename(row.path));
  form.append('model', 'opa-forensics');
  const response = await fetch(`${BASE}/api/detect`, { method: 'POST', body: form });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error);
  return payload;
}

for (const [label, n] of [['real', 11], ['fake', 11]]) {
  const out = await detect(pick(label, n));
  console.log(
    `${label.padEnd(4)} label=${out.label} fakeP=${out.fakeProbability.toFixed(3)} ` +
      `realP=${out.realProbability.toFixed(3)} pct=${out.opa?.percentile?.toFixed(1)} ` +
      `heat=${out.heatmap?.length}/${out.heatmapSize} parts=${out.opa?.parts?.length} ` +
      `overlay=${Math.round((out.opa?.overlay?.length ?? 0) * 0.75 / 1024)}KB ` +
      `elapsed=${out.elapsedMs}ms`,
  );
}

// gallery registration against the unified k-shot tool set, then analyse again
const gal = await (
  await fetch(`${BASE}/api/opa/gallery`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ dir: 'E:/datasets/kshot_tools/tools' }),
  })
).json();
console.log('gallery ->', gal.ok ? `${Object.keys(gal.per_tool).length} tools, real ${gal.real_samples}` : gal.error);

const after = await detect(pick('fake', 12));
console.log('after gallery: attribution =', JSON.stringify(after.opa?.attribution ?? null).slice(0, 180));
