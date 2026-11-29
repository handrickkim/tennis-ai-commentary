'use strict';
const $ = (s, r = document) => r.querySelector(s);
const el = (t, cls, txt) => { const e = document.createElement(t); if (cls) e.className = cls; if (txt !== undefined) e.textContent = txt; return e; };
let POINTS = [], CASES = {}, caseOf = {};
const CASE_NAMES = { success_all_correct: '성공 사례', qlora_more_natural_than_base: 'QLoRA vs Base', video_finish_error: '영상 모델 오류',
  checker_caught_name: '점검기: 이름 오류 검출', checker_caught_finish: '점검기: 종료 방식 누락 검출' };
const FIN = ['위너', '아웃', '네트 실수', '서브 에이스', '서비스 위너', '더블폴트'];

async function init() {
  POINTS = await (await fetch('/api/points')).json();
  CASES = await (await fetch('/api/cases')).json();
  for (const [k, v] of Object.entries(CASES)) if (v && v.id) caseOf[v.id] = k;
  $('#ds').onchange = renderList; $('#onlyCases').onchange = renderList; renderList();
}

function renderList() {
  const ds = $('#ds').value, only = $('#onlyCases').checked, ul = $('#list'); ul.textContent = '';
  for (const p of POINTS) {
    if (ds && p.dataset !== ds) continue; if (only && !caseOf[p.id]) continue;
    const li = el('li'); const ok = Object.values(p.event_correct).every(Boolean);
    li.append(el('span', 'pid', p.id), el('span', ok ? 'ok' : 'bad', ok ? '이벤트 정답' : '이벤트 오류'));
    if (caseOf[p.id]) li.append(el('span', 'case', CASE_NAMES[caseOf[p.id]]));
    li.onclick = () => show(p.id); ul.append(li);
  }
}

function row(label, pred, gold, ok) {
  const tr = el('tr'); tr.append(el('th', '', label), el('td', '', pred ?? '—'), el('td', '', gold ?? '—'),
    el('td', ok === null || ok === undefined ? 'na' : (ok ? 'ok' : 'bad'), ok === null || ok === undefined ? '정답 미확인' : (ok ? '일치' : '불일치'))); return tr;
}

async function show(id) {
  const p = await (await fetch('/api/points/' + id)).json(); const d = $('#detail'); d.textContent = '';
  const h = el('h2', '', `${p.id} · ${p.dataset === 'AF' ? 'AF 최종 평가' : 'ZA 개발 데이터'}`); d.append(h, el('p', 'note', p.dataset_note));
  if (caseOf[id]) d.append(el('p', 'casebox', `시연용 선정 사례(${CASE_NAMES[caseOf[id]]}): ${CASES[caseOf[id]].rule}. ${CASES.note}`));
  // 영상: 원본 세트 영상에서 포인트 구간만 재생
  const v = el('video'); v.controls = true; v.preload = 'metadata'; v.src = '/video/' + p.video + `#t=${p.start},${p.end}`;
  v.addEventListener('loadedmetadata', () => { v.currentTime = p.start; });
  v.addEventListener('timeupdate', () => { if (v.currentTime > p.end + 0.5) v.pause(); });
  d.append(v, el('p', 'note', `구간 ${p.start.toFixed(1)}–${p.end.toFixed(1)}초 (원본 세트 영상)`));
  // 1. 영상 이벤트
  d.append(el('h3', '', '① 영상 이벤트 예측 [저장 결과: Qwen3-VL-4B QLoRA v3]'));
  const t = el('table'); t.append(Object.assign(el('tr'), {}));
  t.firstChild.append(el('th', '', ''), el('th', '', '모델 예측'), el('th', '', '정답'), el('th', '', ''));
  for (const [k, lab] of [['server', '서브 선수 위치'], ['point_winner', '득점 선수 위치'], ['finish_type', '종료 방식']])
    t.append(row(lab, p.v3_events[k], p.gold_events[k], p.event_correct[k]));
  d.append(t);
  // 2. 이름 매핑
  d.append(el('h3', '', '② 선수 이름 매핑 [저장 결과: 점수판 서브 표시등 + v3 서브 위치]'));
  const nm = p.name_mapping ? Object.entries(p.name_mapping).map(([k, x]) => `${k}=${x}`).join(', ') : '판단불가(' + p.name_undecided.join('; ') + ') → 위치 표현 사용';
  const ng = p.gold_names ? Object.entries(p.gold_names).map(([k, x]) => `${k}=${x}`).join(', ') : null;
  const t2 = el('table'); t2.append(row('이름', nm, ng, p.names_correct)); d.append(t2, el('p', 'note', '이름 정답: ' + p.gold_names_source));
  // 3. 해설
  d.append(el('h3', '', '③ 해설 생성 [저장 결과] — 입력: ' + JSON.stringify(p.input)));
  const cj = p.claude_judgment || {};
  for (const [k, lab] of [['B', 'B · Qwen Base Few-shot'], ['C', 'C · 해설 QLoRA v2'], ['A', 'A · 규칙 템플릿'], ['D', 'D · QLoRA + 사실 점검 + 규칙 대체 (최종)']]) {
    const box = el('div', 'cm ' + k); box.append(el('div', 'cml', lab), el('div', 'cmt', p.commentary[k] ?? '—'));
    if (cj[k]) box.append(el('div', 'note', `Claude 잠정 판정: 사실 ${cj[k].fact_ok === 1 ? '일치' : cj[k].fact_ok === 0 ? '불일치' : '—'}, 자연스러움 ${cj[k].naturalness}/5 ${cj[k].note || ''}`));
    d.append(box);
  }
  const ck = p.D_check || {};
  d.append(el('p', p.D_source === 'C_qlora' ? 'ok' : 'bad', `사실 점검 결과: ${ck.verdict || '입력 모순'} → ${p.D_source === 'C_qlora' ? 'QLoRA 해설 유지' : p.D_source === 'A_fallback' ? '규칙 해설로 대체' : '판단 보류'}` +
    ((ck.errors || []).length ? ' · 오류: ' + ck.errors.join(' / ') : '') + ((ck.uncertain || []).length ? ' · 불확실: ' + ck.uncertain.join(' / ') : '')));
  const anyBad = !Object.values(p.event_correct).every(Boolean);
  if (anyBad) d.append(el('p', 'warn', '⚠ 영상 이벤트 예측이 정답과 다릅니다. 해설은 입력(예측)에는 충실하지만 실제 경기와 다를 수 있습니다.'));
  // 4. 실시간 CPU 점검
  d.append(el('h3', '', '④ 실시간 실행: 규칙 해설 + 사실 점검기 (CPU)'));
  const form = el('div', 'live'); const sv = el('input'); sv.value = p.input.server; const pw = el('input'); pw.value = p.input.point_winner;
  const ft = el('select'); for (const f of FIN) { const o = el('option', '', f); o.value = f; if (f === p.input.finish_type) o.selected = true; ft.append(o); }
  const tx = el('textarea'); tx.value = p.commentary.C || ''; const btn = el('button', '', '점검 실행'); const out = el('pre', 'liveout');
  form.append(el('label', '', '서브 선수 '), sv, el('label', '', ' 득점 선수 '), pw, el('label', '', ' 종료 방식 '), ft, el('label', 'blk', '점검할 해설 문장(수정 가능)'), tx, btn, out);
  btn.onclick = async () => {
    const players = p.name_mapping ? Object.values(p.name_mapping).map(x => x.split('.').pop()) : ['위쪽 선수', '아래쪽 선수'];
    const r = await fetch('/api/live', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ server: sv.value, point_winner: pw.value, finish_type: ft.value, text: tx.value, players }) });
    out.textContent = JSON.stringify(await r.json(), null, 1);
  };
  d.append(form);
}
init();
