const $ = (id) => document.getElementById(id);

const state = { files: [] };

function setErr(msg) {
  const el = $('err');
  if (!msg) {
    el.hidden = true;
    el.textContent = '';
    return;
  }
  el.hidden = false;
  el.textContent = msg;
}

async function jsonFetch(url, options) {
  const response = await fetch(url, options);
  const text = await response.text();
  let payload = null;
  try {
    payload = text ? JSON.parse(text) : null;
  } catch {
    payload = { error: text };
  }
  if (!response.ok) throw new Error(payload?.error ?? `HTTP ${response.status}`);
  return payload;
}

/* ------------------------------------------------------------------ 状态 */
async function refreshStatus() {
  const el = $('status');
  try {
    const s = await jsonFetch('/api/opa/status');
    const det = (s.detectors ?? []).join('、') || '（无）';
    const cal = s.calibration
      ? `<b>${s.calibration.source}</b>（${s.calibration.n} 张真实图）`
      : '<span class="pill bad">未标定</span>';
    const gal = s.gallery
      ? `<b>${Object.keys(s.gallery.per_tool).length}</b> 个工具 / 共 ${Object.values(s.gallery.per_tool).reduce((a, b) => a + b, 0)} 张`
      : '<span class="pill bad">未注册</span>';
    el.innerHTML = `
      <div>设备：<b>${s.device}</b>　${s.localiser ? '<span class="pill ok">定位/归因已加载</span>' : '<span class="pill bad">定位模型缺失</span>'}</div>
      <div>检测成员：<b>${det}</b></div>
      <div>参考分布：${cal}</div>
      <div>归因图库：${gal}</div>
      ${(s.notes ?? []).length ? `<div style="color:#ffb340">提示：${s.notes.join('；')}</div>` : ''}
    `;
  } catch (error) {
    el.innerHTML = `<span class="pill bad">侧车未启动</span>　${error.message}<br />
      启动命令：<code>python opa_service/server.py</code>`;
  }
}

/* ------------------------------------------------------------------ 上传 */
$('drop').addEventListener('click', () => $('file').click());
$('file').addEventListener('change', (event) => {
  state.files = [...event.target.files];
  $('drop').innerHTML = state.files.length
    ? `<strong>已选择 ${state.files.length} 张</strong>（点击可重新选择）`
    : '<strong>点击选择</strong> 或把图片拖到这里（支持多张）';
});
for (const type of ['dragover', 'dragenter']) {
  $('drop').addEventListener(type, (event) => {
    event.preventDefault();
    $('drop').classList.add('over');
  });
}
for (const type of ['dragleave', 'drop']) {
  $('drop').addEventListener(type, (event) => {
    event.preventDefault();
    $('drop').classList.remove('over');
  });
}
$('drop').addEventListener('drop', (event) => {
  state.files = [...(event.dataTransfer?.files ?? [])].filter((f) => f.type.startsWith('image/'));
  $('drop').innerHTML = `<strong>已选择 ${state.files.length} 张</strong>（点击可重新选择）`;
});

/* ------------------------------------------------------------------ 渲染 */
function partBars(parts) {
  const max = Math.max(...parts.map((p) => p.score), 1e-6);
  return parts
    .map((p, index) => {
      const width = Math.max(2, (p.score / max) * 100);
      return `<div class="part ${index === 0 ? 'top' : ''}">
        <span>${p.zh}</span>
        <span class="t"><i style="width:${width}%"></i></span>
        <span style="text-align:right;color:#93a0bd">${p.score.toFixed(2)}</span>
      </div>`;
    })
    .join('');
}

function renderCard(result) {
  const det = result.detection ?? {};
  const pct = det.percentile;
  const flagged = det.flagged;
  const verdictText = pct == null ? '未标定' : flagged ? '超出参考阈值' : '未见异常';
  const color = flagged ? '#ff5d6c' : '#38d39f';
  const members = Object.entries(det.members ?? {})
    .map(([k, v]) => `${k} ${v.toFixed(3)}`)
    .join(' · ');
  const attribution = result.attribution
    ? `<div style="margin-top:8px">归因：<b>${result.attribution.top[0].tool}</b>
         (sim ${result.attribution.top[0].similarity.toFixed(3)},
          margin ${result.attribution.margin?.toFixed(3) ?? '-'})</div>`
    : '';
  const scores = result.parts ? partBars(result.parts) : '<div class="note">无面部，未做部位定位</div>';
  return `<div class="face">
    <img src="data:image/png;base64,${result.overlay ?? ''}" alt="overlay" />
    <div class="meta">
      <div class="verdict">
        <span class="big" style="color:${color}">${pct == null ? '—' : pct.toFixed(1) + '%'}</span>
        <span class="sub">${verdictText}</span>
      </div>
      <div class="note" style="margin:6px 0 0">
        高于参考真实图的比例（参考：${det.reference ?? '未标定'}，n=${det.reference_n ?? '-'}）
      </div>
      <div class="bar ${flagged ? 'hot' : ''}"><i style="width:${pct ?? 0}%"></i></div>
      <div class="kv" style="margin-top:10px">
        <div>文件</div><div style="word-break:break-all">${result.name || '(未命名)'}</div>
        <div>成员分数</div><div>${members || '-'}</div>
        <div>证据部位</div><div>${result.evidence?.top1 ?? '-'} ${result.evidence ? '(' + result.evidence.top1_score.toFixed(2) + ')' : ''}</div>
      </div>
      ${attribution}
      <div class="parts">${scores}</div>
    </div>
  </div>`;
}

/* ------------------------------------------------------------------ 动作 */
$('run').addEventListener('click', async () => {
  setErr('');
  if (!state.files.length) {
    setErr('请先选择图片');
    return;
  }
  const cards = $('cards');
  cards.innerHTML = '';
  $('results').hidden = false;
  for (const file of state.files) {
    const form = new FormData();
    form.append('image', file);
    try {
      const result = await jsonFetch('/api/opa/analyze', { method: 'POST', body: form });
      cards.insertAdjacentHTML('beforeend', renderCard(result));
    } catch (error) {
      setErr(`${file.name}：${error.message}`);
    }
  }
});

$('clear').addEventListener('click', () => {
  state.files = [];
  $('file').value = '';
  $('cards').innerHTML = '';
  $('results').hidden = true;
  $('drop').innerHTML = '<strong>点击选择</strong> 或把图片拖到这里（支持多张）';
  setErr('');
});

$('calibBtn').addEventListener('click', async () => {
  const dir = $('calibDir').value.trim();
  if (!dir) return setErr('请填写真实图目录');
  $('calibMsg').textContent = '正在用真实图重定阈值…';
  try {
    const out = await jsonFetch('/api/opa/calibrate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dir }),
    });
    $('calibMsg').textContent = out.ok
      ? `已用 ${out.n} 张真实图重定：p50=${out.p50.toFixed(3)}，p95=${out.p95.toFixed(3)}`
      : `失败：${out.error}`;
    refreshStatus();
  } catch (error) {
    $('calibMsg').textContent = `失败：${error.message}`;
  }
});

$('galBtn').addEventListener('click', async () => {
  const dir = $('galDir').value.trim();
  if (!dir) return setErr('请填写图库目录');
  $('calibMsg').textContent = '正在注册工具图库…';
  try {
    const out = await jsonFetch('/api/opa/gallery', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dir }),
    });
    $('calibMsg').textContent = out.ok
      ? `已注册 ${Object.keys(out.per_tool).length} 个工具：${Object.entries(out.per_tool).map(([k, v]) => `${k}(${v})`).join('、')}`
      : `失败：${out.error}`;
    refreshStatus();
  } catch (error) {
    $('calibMsg').textContent = `失败：${error.message}`;
  }
});

refreshStatus();
