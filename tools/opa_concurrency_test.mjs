// Stress the sidecar the way the UI does: several concurrent requests with images of
// different sizes. Before the fix this triggered
//   cv::dnn ... (-215:Assertion failed) buf.shape() == m.shape()
// because YuNet's setInputSize is global state shared by the HTTP threads.
import { readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { basename } from 'node:path';

const BASE = process.env.BASE || 'http://127.0.0.1:3199';
const PY = 'E:\\conda\\envs\\pytorch\\python.exe';
const SRC = 'D:/celebdf_frames/fake';

// make five differently sized copies so setInputSize has to change under contention
const sizes = [128, 192, 256, 320, 448];
const files = execFileSync(PY, ['-c', `
import sys, glob
from PIL import Image
src = sorted(glob.glob(r"${SRC}/*.png"))[:${sizes.length}]
for i, (p, s) in enumerate(zip(src, ${JSON.stringify(sizes)})):
    im = Image.open(p).convert("RGB").resize((s, s), Image.BICUBIC)
    out = rf"E:\\sysu-exchange\\Projects\\AIGC_opa\\_tmp_size_{i}.png"
    im.save(out)
    print(out)
`], { encoding: 'utf8' }).trim().split(/\r?\n/);

async function analyze(path, i) {
  const form = new FormData();
  form.append('image', new Blob([readFileSync(path)]), basename(path));
  form.append('name', basename(path));
  form.append('model', 'opa-forensics');
  const response = await fetch(`${BASE}/api/detect`, { method: 'POST', body: form });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error);
  return payload;
}

let ok = 0;
const rounds = 3;
for (let r = 0; r < rounds; r += 1) {
  const results = await Promise.allSettled(files.map((f, i) => analyze(f, i)));
  for (const res of results) {
    if (res.status === 'fulfilled') ok += 1;
    else console.log('  FAIL:', String(res.reason).slice(0, 160));
  }
}
console.log(`concurrent requests: ${ok}/${files.length * rounds} succeeded`);
