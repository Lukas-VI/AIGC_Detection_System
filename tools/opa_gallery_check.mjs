// Accuracy sanity check for the deployed gallery: does the sidecar attribute Celeb-DF
// fakes to celebdf_resynth, and DF40 fakes to their own tool? Uses the platform API only.
import { readFileSync, readdirSync } from 'node:fs';
import { basename, join } from 'node:path';

const BASE = process.env.BASE || 'http://127.0.0.1:3199';
const KSET = 'E:/datasets/kshot_tools/tools';

const gal = await (
  await fetch(`${BASE}/api/opa/gallery`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ dir: KSET }),
  })
).json();
console.log(`gallery: ${Object.keys(gal.per_tool ?? {}).length} tools, real ${gal.real_samples}, whitened ${gal.whitened}`);

async function attribute(path) {
  const form = new FormData();
  form.append('image', new Blob([readFileSync(path)]), basename(path));
  form.append('name', basename(path));
  form.append('model', 'opa-forensics');
  const response = await fetch(`${BASE}/api/detect`, { method: 'POST', body: form });
  const out = await response.json();
  return out.opa?.attribution?.top?.[0]?.tool ?? null;
}

const N = Number(process.env.PER_TOOL || 3);
const cases = [];
for (const tool of readdirSync(KSET).filter((d) => !d.startsWith('.'))) {
  const dir = join(KSET, tool, 'query');
  for (const f of readdirSync(dir).slice(0, N)) cases.push({ tool, path: join(dir, f) });
}

let hit = 0;
let rejected = 0;
const perTool = {};
for (const c of cases) {
  const got = await attribute(c.path);
  if (got === null) rejected += 1;
  const ok = got === c.tool;
  hit += ok ? 1 : 0;
  perTool[c.tool] ??= { ok: 0, n: 0 };
  perTool[c.tool].n += 1;
  perTool[c.tool].ok += ok ? 1 : 0;
  if (!ok) console.log(`  miss: ${c.tool} -> ${got}`);
}
console.log(`queries=${cases.length}  top-1=${(hit / cases.length * 100).toFixed(1)}%  ` +
  `rejected=${rejected}  coverage=${((cases.length - rejected) / cases.length * 100).toFixed(1)}%`);
for (const [t, v] of Object.entries(perTool)) console.log(`  ${t.padEnd(20)} ${v.ok}/${v.n}`);
