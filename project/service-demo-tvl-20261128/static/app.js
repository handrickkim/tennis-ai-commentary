'use strict';
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
let ITEMS = [];

async function load() {
  const r = await (await fetch('/api/items')).json();
  ITEMS = r.items; $('#note').textContent = r.note;
  [...new Set(ITEMS.map((x) => x.dataset))].forEach((d) => { const o = document.createElement('option'); o.value = d; o.textContent = d; $('#ds').appendChild(o); });
  render();
}

function render() {
  const ds = $('#ds').value, src = $('#src').value;
  $('#list').innerHTML = ITEMS.filter((x) => (!ds || x.dataset === ds) && (!src || x.final_winner_source === src))
    .map((x) => `<li data-id="${esc(x.id)}"><b>${esc(x.id)}</b><span class="na">${esc(x.dataset)}</span><span>최종:${esc(x.final_winner_source)}</span><span class="na">${esc(x.route)}</span></li>`).join('');
  document.querySelectorAll('#list li').forEach((li) => li.addEventListener('click', () => show(li.dataset.id)));
}

function mark(ok) { return ok === true ? '<span class="ok">✔ 정답</span>' : ok === false ? '<span class="bad">✘ 오답</span>' : '<span class="na">채점 없음</span>'; }

async function show(id) {
  const x = await (await fetch('/api/items/' + encodeURIComponent(id))).json();
  const q = x.qwen || {}, o = x.ocr || {}, b = x.bridge || {};
  $('#detail').innerHTML = `
    <h2>${esc(x.id)} <span class="saved-tag">저장 결과</span></h2>
    <p class="note">${esc(x.dataset_note)}</p>
    ${x.video ? `<video id="vid" controls preload="metadata" src="/video/${esc(x.video)}"></video>` : '<p class="note">영상 없음</p>'}
    <div class="grid">
      <div class="box"><h3>① 점수판 OCR <span class="saved-tag">저장</span></h3>
        <div class="v">${esc(o.winner ?? 'unknown')}</div>
        <p class="note">${esc(o.method)}</p><p class="note">전: ${esc(JSON.stringify(o.before))} → 후: ${esc(JSON.stringify(o.after))}</p><p class="note">${esc(o.reason)}</p></div>
      <div class="box"><h3>② Qwen 영상 예측 <span class="saved-tag">저장</span></h3>
        <div class="v">득점: ${esc(q.point_winner_name ?? q.point_winner ?? '없음')}</div>
        <p class="note">${esc(q.model)}</p><p class="note">${esc(JSON.stringify(q.fields ?? {}))}</p></div>
      <div class="box final"><h3>③ 최종 득점 선수</h3>
        <div class="v">${esc(x.final_winner ?? 'unknown')}</div>
        <p class="note">출처: ${esc(x.final_winner_source)} — OCR 이 판별하면 OCR, 아니면 Qwen</p>
        <p class="note">정답 비교(표시용): ${mark(x.final_correct)}</p></div>
      <div class="box"><h3>④ 해설 경로: ${esc(b.route)}</h3>
        <div class="cm">${esc(x.commentary)}</div>
        <p class="note">${esc(x.commentary_source)}</p>
        <p class="note">점검: ${esc(b.check ? b.check.verdict : '-')} ${esc((b.notes || []).join(' / '))}</p></div>
    </div>
    <h3>⑤ 해설 연결기 직접 실행 <span class="live-tag">실시간 CPU</span></h3>
    <div class="live">
      서버 <select id="l_s"><option>위쪽</option><option>아래쪽</option><option value="">없음</option></select>
      득점 <select id="l_w"><option>위쪽</option><option>아래쪽</option><option value="">없음</option></select>
      타구 수 <input id="l_n" type="number" min="0" max="20" style="width:60px">
      마지막 타구 <select id="l_l"><option value="">없음</option><option>서브</option><option>포핸드</option><option>백핸드</option></select>
      종료 단계 <select id="l_p"><option value="">없음</option><option>서브 종료</option><option>랠리 종료</option></select>
      <button id="l_go">연결기 실행</button>
      <div id="l_out" class="liveout"></div>
    </div>`;
  const inp = b.input || {};
  if (inp.server !== undefined) $('#l_s').value = inp.server || '';
  if (inp.point_winner !== undefined) $('#l_w').value = inp.point_winner || '';
  if (inp.rally_count) $('#l_n').value = inp.rally_count;
  $('#l_l').value = inp.last_shot || ''; $('#l_p').value = inp.serve_or_rally || '';
  $('#l_go').addEventListener('click', async () => {
    const n = $('#l_n').value === '' ? null : Number($('#l_n').value);
    const body = { server: $('#l_s').value || null, point_winner: $('#l_w').value || null, rally_count: n, last_shot: $('#l_l').value || null,
      serve_or_rally: $('#l_p').value || null, players: inp.players || {} };
    const r = await (await fetch('/api/bridge', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })).json();
    $('#l_out').textContent = JSON.stringify(r, null, 1);
  });
  const v = $('#vid');
  if (v && x.start != null) {
    v.addEventListener('loadedmetadata', () => { v.currentTime = x.start; }, { once: true });
    v.addEventListener('timeupdate', () => { if (x.end != null && v.currentTime > x.end + 0.5) v.pause(); });
  }
}

$('#ds').addEventListener('change', render); $('#src').addEventListener('change', render);
load();
