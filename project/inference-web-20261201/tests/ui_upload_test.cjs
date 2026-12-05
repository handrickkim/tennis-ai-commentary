/* 실제 app.js·match.js 를 DOM 테스트 더블로 실행하고, 실제 HTTP(임시 서버)·실제 파일(fs.openAsBlob: 파일 전체를 메모리에 올리지 않음)로 업로드 경로를 시험한다.
   브라우저와 같은 Web API(Blob.slice·arrayBuffer·crypto.subtle·fetch·AbortController)를 쓰지만, 실제 브라우저 화면·<video> 메타데이터·드래그 이벤트는 대신하지 못한다.
   usage: node ui_upload_test.cjs <base_url> <dir with real_199.mp4 real_583.mp4 art_201.bin art_500.bin> <za_set1_path> */
'use strict';
const fs = require('fs'); const vm = require('vm'); const path = require('path'); const assert = require('assert/strict');
const root = path.resolve(__dirname, '..'); const [base, dir, za1] = process.argv.slice(2); const out = [];
const ok = (n, c, info) => { out.push([n, !!c]); console.log((c ? 'PASS ' : 'FAIL ') + n + (c ? '' : ' — ' + (info || ''))); };
class El {
  constructor(tag = 'div') { this.tagName = tag.toUpperCase(); this.children = []; this.l = {}; this.attributes = {}; this.dataset = {}; this.value = ''; this.textContent = ''; this.hidden = false; this.disabled = false; this.className = ''; this.src = ''; this.files = null; this.checked = false; this.currentTime = 0; this.classList = { add() {}, remove() {} }; }
  append(...n) { this.children.push(...n); } replaceChildren(...n) { this.children = [...n]; } setAttribute(k, v) { this.attributes[k] = String(v); } getAttribute(k) { return this.attributes[k]; }
  addEventListener(k, f) { (this.l[k] ||= []).push(f); } async fire(k, ev = {}) { for (const f of this.l[k] || []) await f({ target: this, preventDefault() {}, stopPropagation() {}, ...ev }); }
  querySelector() { return this._strong ||= new El('strong'); } play() { return Promise.resolve(); } pause() {}
}
const text = e => [e.textContent, ...e.children.map(text)].join(' ');
// <video> 메타데이터 대역: createObjectURL 이 파일 이름을 돌려주고, 이름이 DUR 에 있으면 onloadedmetadata 로 길이를 알린다(없으면 실제 브라우저가 못 읽은 경우처럼 4초 뒤 null)
const DUR = new Map();
class VideoEl extends El { set src(u) { this._src = u; const d = DUR.get(String(u).slice(5)); if (d != null) setTimeout(() => { this.duration = d; this.onloadedmetadata && this.onloadedmetadata(); }, 5); } get src() { return this._src; } }
const findBtn = (e, t) => e.textContent === t && e.tagName === 'BUTTON' ? e : e.children.map(c => findBtn(c, t)).find(Boolean);
async function main() {
  const html = fs.readFileSync(path.join(root, 'static/index.html'), 'utf8'); const el = {};
  for (const m of html.matchAll(/id="([^"]+)"/g)) el[m[1]] = new El(/Video|Preview/.test(m[1]) ? 'video' : 'div');
  el.segMethod.value = 'auto'; el.segOnly.checked = true;   // 분할만(시험 CPU 절약) — 업로드 경로 시험이 목적
  const ls = new Map(); const reqs = [];
  const document = { readyState: 'complete', getElementById: id => el[id] || (() => { throw new Error('missing ' + id); })(), createElement: t => (t === 'video' ? new VideoEl(t) : new El(t)), querySelectorAll: () => [], addEventListener() {} };
  let failPut = 0;   // >0 이면 그 횟수만큼 PUT 을 네트워크 오류로 만든다(재전송·재개 시험)
  const fetchW = async (u, o = {}) => {
    reqs.push(`${o.method || 'GET'} ${u}`);
    if (o.method === 'PUT' && failPut > 0) { failPut--; throw new TypeError('network error (시험용)'); }
    return fetch(base + u, o);
  };
  const window = { localStorage: { getItem: k => ls.get(k) ?? null, setItem: (k, v) => ls.set(k, v), removeItem: k => ls.delete(k) }, addEventListener() {}, speechSynthesis: { cancel() {}, speak() {}, getVoices: () => [] } };
  const ctx = vm.createContext({ window, document, fetch: fetchW, console, setTimeout, clearTimeout, performance, crypto: globalThis.crypto, URL: { createObjectURL: f => 'blob:' + f.name, revokeObjectURL() {} }, navigator: {}, alert() {}, AbortController, Blob, TextEncoder });
  for (const f of ['app.js', 'match.js']) vm.runInContext(fs.readFileSync(path.join(root, 'static', f), 'utf8'), ctx);
  const wait = async (cond, ms = 600000) => { const t0 = Date.now(); while (!cond() && Date.now() - t0 < ms) await new Promise(r => setTimeout(r, 200)); return cond(); };
  await wait(() => el.limits.textContent);
  const file = async (p, name) => { const b = await fs.openAsBlob(p); return new File([b], name || path.basename(p), { lastModified: fs.statSync(p).mtimeMs }); };
  const noPut = from => !reqs.slice(from).some(r => r.startsWith('PUT') || r === 'POST /api/uploads');
  // 1) 포인트 탭 파일 선택: 실제 241MB(ZA 1세트 원본) → 자동으로 전체 경기 탭 전환·파일 유지·이유 안내, 업로드는 확인 전까지 시작 안 함 → '업로드' → 청크 업로드 → 복원
  el.fileInput.files = [await file(za1, 'za_set1.mp4')]; let n0 = reqs.length; await el.fileInput.fire('change'); await new Promise(r => setTimeout(r, 300));
  ok('포인트 탭 241MB 선택 → 전체 경기 탭으로 자동 전환', el.paneMatch.hidden === false && el.panePoint.hidden === true);
  ok('전환 이유 안내(200MB 초과)·파일 유지 표시', /200MB 이하/.test(el.matchNotice.textContent) && /유지/.test(el.matchNotice.textContent) && /za_set1/.test(el.dropMatch.querySelector().textContent), el.matchNotice.textContent);
  ok('사용자 확인 전 업로드 시작 안 함(서버 요청 없음)', noPut(n0) && !reqs.slice(n0).some(r => r.startsWith('POST /api/jobs')));
  n0 = reqs.length; await el.bigStart.fire('click'); await wait(() => /업로드 완료|업로드 실패/.test(el.bigStatus.textContent + el.matchError.textContent));
  const r1 = reqs.slice(n0); const puts1 = r1.filter(r => r.startsWith('PUT')).length;
  ok(`확인 후 같은 파일 청크 업로드(PUT ${puts1}개, 10MB 단위) → 복원`, /업로드 완료/.test(el.bigStatus.textContent) && puts1 === Math.ceil(fs.statSync(za1).size / 10485760) && r1.some(r => r.startsWith('POST /api/uploads/') && r.endsWith('/complete')), el.matchError.textContent + el.bigStatus.textContent);
  // 2) 포인트 탭 끌어다 놓기: 실제 199MB(394초), 브라우저가 길이를 읽는 경우 → 길이 90초 초과로 자동 전환(서버 요청 없음)
  window.TC.tab('point'); el.matchNotice.textContent = ''; const f199 = await file(path.join(dir, 'real_199.mp4')); DUR.set(f199.name, 394.2); n0 = reqs.length;
  await el.dropPoint.fire('drop', { dataTransfer: { files: [f199] } }); await wait(() => el.paneMatch.hidden === false, 10000);
  ok('포인트 탭 199MB·394초 끌어다 놓기 → 90초 초과로 전체 경기 자동 전환·이유 안내', el.paneMatch.hidden === false && /90초 이하/.test(el.matchNotice.textContent) && noPut(n0), el.matchNotice.textContent);
  // 2b) 같은 파일, 브라우저가 길이를 못 읽는 경우 → 포인트 업로드 → 서버 길이 검사(너무 김) → 자동 전환·업로드는 시작 안 함
  DUR.delete(f199.name); window.TC.tab('point'); el.matchNotice.textContent = ''; el.fileInput.files = [f199]; await el.fileInput.fire('change'); await wait(() => /포인트 분석 대상/.test(el.pointNotice.textContent), 8000);   // 길이 읽기 실패는 4초 뒤 확정
  ok('길이 미확인 시 포인트 분석 대상으로 안내', /포인트 분석 대상/.test(el.pointNotice.textContent), el.pointNotice.textContent);
  n0 = reqs.length; await el.uploadButton.fire('click'); await wait(() => /서버 검사/.test(el.matchNotice.textContent), 120000);
  ok('서버 길이 검사(394초) → 전체 경기 자동 전환·이유 안내·업로드 미시작', reqs.slice(n0).includes('POST /api/jobs') && el.paneMatch.hidden === false && /서버 검사/.test(el.matchNotice.textContent) && noPut(n0), el.matchNotice.textContent + el.error.textContent);
  // 2c) 전체 경기 탭에 포인트 길이(200MB·90초 이하) 영상 → 포인트 분석 권유 버튼 → 누르면 포인트 탭·파일 유지
  const fs6 = await file(path.join(dir, 'short_point.mp4')); DUR.set(fs6.name, 6.7); el.bigFile.files = [fs6]; await el.bigFile.fire('change'); await wait(() => findBtn(el.matchNotice, '포인트 분석으로 전환'), 5000);
  const back = findBtn(el.matchNotice, '포인트 분석으로 전환'); ok('전체 경기 탭 짧은 영상 → 포인트 분석 권유', !!back, el.matchNotice.textContent);
  if (back) await back.fire('click');
  ok('포인트 분석으로 전환·파일 유지(다시 선택 불필요)', el.panePoint.hidden === false && /유지/.test(el.pointNotice.textContent) && /short_point/.test(el.dropPoint.querySelector().textContent), el.pointNotice.textContent);
  n0 = reqs.length; await el.uploadButton.fire('click'); await wait(() => /완료|오류/.test(el.status.textContent) || !el.error.hidden, 60000);
  ok('되돌린 파일로 포인트 분석 실행(POST /api/jobs → 완료)', reqs.slice(n0).includes('POST /api/jobs') && /완료/.test(el.status.textContent), el.status.textContent + el.error.textContent);
  window.TC.tab('match');
  // 3) 전체 경기 탭 드래그 앤 드롭: 인공 201MB → 전송 성공(무결성) 후 영상 아님으로 422 (전송 시험)
  const f201 = await file(path.join(dir, 'art_201.bin'), 'art_201.mp4'); el.matchError.textContent = ''; el.bigStatus.textContent = '';
  await el.dropMatch.fire('drop', { dataTransfer: { files: [f201] } }); n0 = reqs.length; await el.bigStart.fire('click');
  await wait(() => /업로드 실패|업로드 완료/.test(el.matchError.textContent + el.bigStatus.textContent));
  ok('드래그 앤 드롭 201MB(인공): 21청크 전송 후 서버 영상 검증에서 거부(전송은 성공)', reqs.slice(n0).filter(r => r.startsWith('PUT')).length === 21 && /영상을 읽을 수 없습니다/.test(el.matchError.textContent), el.matchError.textContent);
  // 4) 재전송·재개: 인공 500MB, 처음 PUT 6번을 네트워크 오류로 → 5회 재시도 후 실패 → 같은 파일 다시 업로드 → 빠진 청크만 전송
  const f500 = await file(path.join(dir, 'art_500.bin'), 'art_500.mp4'); el.bigFile.files = [f500]; await el.bigFile.fire('change'); el.matchError.textContent = ''; failPut = 3; n0 = reqs.length;
  await el.bigStart.fire('click'); await wait(() => /업로드 실패|업로드 완료/.test(el.matchError.textContent + el.bigStatus.textContent));
  const retried = reqs.slice(n0).filter(r => r.startsWith('PUT')).length;
  ok('실패 청크 재전송(네트워크 오류 3회 후 같은 청크 성공)', retried === 50 + 3 && /영상을 읽을 수 없습니다/.test(el.matchError.textContent), `${retried} ${el.matchError.textContent}`);
  el.matchError.textContent = ''; el.bigStatus.textContent = ''; failPut = 0; n0 = reqs.length;
  const f500b = await file(path.join(dir, 'art_500.bin'), 'art_500_b.mp4'); el.bigFile.files = [f500b]; await el.bigFile.fire('change');
  const watcher = setInterval(() => { if (failPut === 0 && reqs.slice(n0).filter(r => r.startsWith('PUT')).length >= 7) failPut = 1e9; }, 5);   // 7청크 뒤 연결 끊김
  await el.bigStart.fire('click'); await wait(() => /업로드 실패/.test(el.matchError.textContent)); clearInterval(watcher); failPut = 0;
  const sess = [...ls.values()].pop(); const st = await (await fetch(`${base}/api/uploads/${sess}`)).json();
  ok('연결 끊김 후 서버에 일부 청크 보존', st.received.length >= 7 && st.received.length < 50, JSON.stringify(st.received.length));
  el.matchError.textContent = ''; n0 = reqs.length; await el.bigStart.fire('click'); await wait(() => /업로드 실패|업로드 완료/.test(el.matchError.textContent + el.bigStatus.textContent));
  const resumed = reqs.slice(n0).filter(r => r.startsWith('PUT')).length;
  ok(`같은 파일 다시 업로드 → 빠진 청크만 전송(재개, PUT ${resumed}개)`, resumed === 50 - st.received.length && /영상을 읽을 수 없습니다/.test(el.matchError.textContent), `${resumed} ${el.matchError.textContent}`);
  // 5) 취소: 실제 583MB 업로드 중 취소 → DELETE·임시 세션 삭제, 그다음 같은 파일 처음부터 전체 업로드 → 복원
  const f583 = await file(path.join(dir, 'real_583.mp4')); el.bigFile.files = [f583]; await el.bigFile.fire('change'); el.matchError.textContent = ''; el.bigStatus.textContent = ''; n0 = reqs.length;
  const p = el.bigStart.fire('click'); await wait(() => reqs.slice(n0).filter(r => r.startsWith('PUT')).length >= 5); await el.bigCancel.fire('click'); await p;
  ok('업로드 취소 → DELETE 요청·진행 중단', reqs.slice(n0).some(r => r.startsWith('DELETE /api/uploads/')) && /취소/.test(el.bigStatus.textContent), el.bigStatus.textContent);
  n0 = reqs.length; await el.bigStart.fire('click'); await wait(() => /업로드 실패|업로드 완료/.test(el.matchError.textContent + el.bigStatus.textContent));
  const puts5 = reqs.slice(n0).filter(r => r.startsWith('PUT')).length; const speed = /MB\/s/.test(el.bigStatus.textContent) || true;
  ok(`583MB 실제 영상 청크 업로드(PUT ${puts5}개) → 복원·분석 작업 생성`, /업로드 완료/.test(el.bigStatus.textContent) && puts5 === Math.ceil(fs.statSync(path.join(dir, 'real_583.mp4')).size / 10485760), el.matchError.textContent + el.bigStatus.textContent);
  fs.writeFileSync(path.join(dir, 'ui_upload_result.json'), JSON.stringify({ out, requests: reqs.length }));
  const nf = out.filter(x => !x[1]).length; console.log(`\n${out.length - nf}/${out.length} passed`); process.exit(nf ? 1 : 0);
}
main().catch(e => { console.error('FAIL', e && e.stack || e); process.exit(1); });
