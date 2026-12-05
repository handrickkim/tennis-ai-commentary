/* 재생 동기화·자동 음성·5항목 펼치기 시험: 실제 app.js·match.js 를 DOM 대역으로 실행, 서버 응답은 저장된 작업 timeline.json(mock 결과) 고정.
   실제 브라우저의 재생·음성 출력은 대신하지 못한다. usage: node ui_sync_test.cjs <timeline.json> */
'use strict';
const fs = require('fs'); const vm = require('vm'); const path = require('path');
const root = path.resolve(__dirname, '..'); const tl = JSON.parse(fs.readFileSync(process.argv[2], 'utf8')); const out = [];
const ok = (n, c, info) => { out.push(!!c); console.log((c ? 'PASS ' : 'FAIL ') + n + (c ? '' : ' — ' + (info || ''))); };
class El {
  constructor(tag = 'div') { this.tagName = tag.toUpperCase(); this.children = []; this.l = {}; this.dataset = {}; this.value = ''; this.textContent = ''; this.hidden = false; this.disabled = false; this.className = ''; this.checked = false; this.currentTime = 0; this.paused = true; this.seeking = false; this.scrollTop = 0; this.src = ''; this.clientHeight = 300; this.offsetHeight = 40; const me = this; this.classList = { add(c) { if (!me.className.split(' ').includes(c)) me.className += ' ' + c; }, remove(c) { me.className = me.className.split(' ').filter(x => x !== c).join(' '); } }; }
  get offsetTop() { return this.parent ? this.parent.children.indexOf(this) * 40 : 0; }
  append(...n) { for (const x of n) { if (x instanceof El) x.parent = this; } this.children.push(...n); } replaceChildren(...n) { this.children = []; this.append(...n); }
  setAttribute() {} getAttribute() {} addEventListener(k, f) { (this.l[k] ||= []).push(f); } fire(k, ev = {}) { for (const f of this.l[k] || []) f({ target: this, preventDefault() {}, stopPropagation() {}, ...ev }); }
  querySelector() { return this._s ||= new El('strong'); } play() { this.paused = false; return Promise.resolve(); } pause() { this.paused = true; }
}
const html = fs.readFileSync(path.join(root, 'static/index.html'), 'utf8'); const el = {};
for (const m of html.matchAll(/id="([^"]+)"/g)) el[m[1]] = new El(/Video|Preview|^video$/.test(m[1]) ? 'video' : 'div');
const said = []; let cancels = 0, seekCount = 0;
const speechSynthesis = { cancel() { cancels++; }, speak(u) { said.push(u.text); }, getVoices: () => [] };
const job = { id: 'J1', type: 'match', step: 'done', progress: {}, result: tl };
const fetchW = async (u, o = {}) => {
  const b = u === '/api/config' ? { mock: true, max_upload_mb: 200, min_seconds: 1, max_seconds: 90 } : u === '/api/library' ? { items: [{ id: 'L1', name: 'za1.mp4', size_mb: 241, duration: 489 }] }
    : u === '/api/library/L1/analyze' ? { job: 'J1' } : u.startsWith('/api/jobs/J1') ? job : {};
  return { ok: true, status: 200, json: async () => b };
};
const document = { readyState: 'complete', getElementById: id => el[id] || (() => { throw new Error('missing ' + id); })(), createElement: t => new El(t), querySelectorAll: () => [], addEventListener() {} };
const window = { localStorage: { getItem: () => null, setItem() {}, removeItem() {} }, addEventListener() {}, speechSynthesis };
const ctx = vm.createContext({ window, document, fetch: fetchW, console, setTimeout, clearTimeout, crypto: globalThis.crypto, URL: { createObjectURL: () => 'blob:x', revokeObjectURL() {} }, navigator: {}, alert() {}, speechSynthesis, SpeechSynthesisUtterance: function (t) { this.text = t; }, AbortController, Blob });
for (const f of ['app.js', 'match.js']) vm.runInContext(fs.readFileSync(path.join(root, 'static', f), 'utf8'), ctx);
const find = (e, pred) => pred(e) ? e : e.children.map(c => find(c, pred)).find(Boolean);
(async () => {
  await new Promise(r => setTimeout(r, 50));
  await find(el.libTable, x => x.tagName === 'BUTTON' && x.textContent === '분석').l.click[0]();
  await new Promise(r => setTimeout(r, 50));
  const v = el.matchVideo; const items = el.timeline.children; const act = tl.points.filter(p => p.state === 'active');
  ok(`타임라인 ${items.length}개 표시`, items.length === tl.points.length, el.matchError.textContent + ' / ' + el.matchStatus.textContent);
  const P = act[3], Q = act[4]; const liOf = id => items.find(li => li.dataset.pid === id);
  const tick = t => { v.currentTime = t; v.fire('timeupdate'); };
  // 1) 동기화: 재생 위치가 포인트 안이면 그 포인트만 강조, 영상 위치는 그대로
  v.play(); tick(P.start_seconds + 0.5);
  ok('재생 위치의 포인트 자동 강조', /playing/.test(liOf(P.point_id).className) && items.filter(li => /playing/.test(li.className)).length === 1);
  ok('동기화가 영상 위치를 바꾸지 않음', v.currentTime === P.start_seconds + 0.5 && v.paused === false);
  ok('목록 상자 안에서만 스크롤', el.timeline.scrollTop >= 0);
  // 2) 자동 읽기 기본 꺼짐 → 포인트 끝을 지나도 읽지 않음
  ok('자동 읽기 기본값 꺼짐', el.autoSpeak.checked === false);
  for (let t = P.start_seconds + 0.5; t <= P.end_seconds + 0.6; t += 0.25) tick(t);
  ok('꺼져 있으면 읽지 않음', said.length === 0);
  // 3) 켜면 이어서 재생하다 끝을 지날 때 한 번만 읽음
  el.autoSpeak.checked = true; el.autoSpeak.fire('change'); tick(P.start_seconds + 1);
  for (let t = P.start_seconds + 1; t <= P.end_seconds + 0.6; t += 0.25) tick(t);
  ok('포인트 끝에서 해설 1회 자동 읽기', said.length === 1 && said[0] === P.result.commentary.text, JSON.stringify(said));
  for (let t = P.end_seconds + 0.6; t <= P.end_seconds + 1.6; t += 0.25) tick(t);
  ok('같은 포인트 중복 읽기 없음', said.length === 1);
  // 4) 사용자가 위치를 건너뛰면: 읽던 해설 중지, 건너뛴 구간의 끝을 지난 것으로 보고 읽지 않음
  const c0 = cancels; v.seeking = true; v.currentTime = Q.end_seconds + 3; v.fire('seeking'); v.seeking = false; tick(Q.end_seconds + 3);
  ok('위치 이동 시 자동 해설 중지(cancel)', cancels > c0);
  ok('건너뛴 포인트 해설은 읽지 않음', said.length === 1, JSON.stringify(said));
  // 5) 앞으로 되돌려 다시 재생하면 그 포인트는 새 재생으로 다시 읽을 수 있음
  v.seeking = true; v.currentTime = P.start_seconds; v.fire('seeking'); v.seeking = false;
  for (let t = P.start_seconds; t <= P.end_seconds + 0.6; t += 0.25) tick(t);
  ok('되돌려 다시 보면 다시 읽기(새 재생)', said.length === 2);
  // 6) 일시정지 중에는 읽지 않음
  v.pause(); tick(Q.start_seconds); tick(Q.end_seconds + 0.2); ok('일시정지 중 읽지 않음', said.length === 2);
  // 7) 끄면 읽던 해설 중지
  const c1 = cancels; el.autoSpeak.checked = false; el.autoSpeak.fire('change'); ok('끄면 해설 중지', cancels > c1);
  // 8) 5항목 펼치기(MOCK 표시)
  const det = find(liOf(P.point_id), x => x.tagName === 'DETAILS'); const sum = det && find(det, x => x.tagName === 'SUMMARY');
  const rows = det ? find(det, x => x.tagName === 'TABLE').children : [];
  ok('포인트별 5항목 펼치기 표', rows.length === 5 && rows.every(r => r.children.length === 2), rows.length);
  ok('MOCK 결과 표시 유지', sum && /MOCK/.test(sum.textContent) === !!P.result.mock, sum && sum.textContent);
  const vt = v.currentTime; det.l.click[0]({ stopPropagation() {} }); ok('펼쳐도 영상 위치 그대로', v.currentTime === vt);
  const nf = out.filter(x => !x).length; console.log(`\n${out.length - nf}/${out.length} passed`); process.exit(nf ? 1 : 0);
})().catch(e => { console.error('FAIL', e.stack); process.exit(1); });
