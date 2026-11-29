/* label_af.js 를 DOM 테스트 더블 + 실제 HTTP API(임시 라벨 CSV·임시 상태 폴더로 띄운 서버)로 실행한다.
   상호작용·정책 검사이며 실제 브라우저 레이아웃이나 영상 디코딩 검사를 대신하지 않는다.
   사용법: node tests/ui_af_label_test.cjs http://127.0.0.1:<임시 서버 포트> */
'use strict';
const fs = require('fs'); const vm = require('vm'); const path = require('path'); const assert = require('assert/strict');
const root = path.resolve(__dirname, '..'); const base = process.argv[2];
if (!base || base.endsWith(':8765')) { console.error('임시 서버 주소가 필요합니다(실제 8765 서버에는 쓰지 않음).'); process.exit(2); }
class Element {
  constructor(tag = 'div') { this.tagName = tag.toUpperCase(); this.children = []; this.listeners = {}; this.attributes = {}; this.dataset = {}; this.value = ''; this.textContent = ''; this.hidden = false; this.disabled = false; this.className = ''; this.src = ''; this.max = 1; this.currentTime = 0; this.playbackRate = 1; this.paused = true; this.loadCalls = 0; this.type = ''; this.duration = 600; }
  append(...n) { this.children.push(...n); }
  replaceChildren(...n) { this.children = [...n]; }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return this.attributes[k]; }
  addEventListener(k, f) { (this.listeners[k] ||= []).push(f); }
  async trigger(k, extra = {}) { await Promise.all((this.listeners[k] || []).map(f => f({ target: this, preventDefault() {}, ...extra }))); }
  pause() { this.paused = true; }
  play() { this.paused = false; return Promise.resolve(); }
  load() { this.loadCalls++; }
}
const step = name => console.log('PASS ' + name);
async function main() {
  const html = fs.readFileSync(path.join(root, 'static/label_af.html'), 'utf8'); const el = {};
  for (const m of html.matchAll(/id="([^"]+)"/g)) el[m[1]] = new Element();
  el.speedSelect.value = '1'; el.stopCheck.checked = true; el.postCheck.checked = false; el.afVideo.tagName = 'VIDEO';
  const posts = []; let confirmAnswer = true; const docListeners = {};
  const document = { getElementById: id => { assert.ok(el[id], `missing id ${id}`); return el[id]; }, createElement: tag => new Element(tag), addEventListener: (k, f) => { (docListeners[k] ||= []).push(f); } };
  const window = { location: { hash: '' }, addEventListener() {}, confirm: () => confirmAnswer, localStorage: { getItem: () => null, setItem() {} } };
  const fetchW = (uri, opts) => { if (opts && opts.method === 'POST') posts.push({ uri, body: JSON.parse(opts.body) }); return fetch(base + uri, opts); };
  const ctx = vm.createContext({ document, window, fetch: fetchW, URL, console, history: { replaceState() {} }, location: window.location, setTimeout });
  vm.runInContext(fs.readFileSync(path.join(root, 'static/label_af.js'), 'utf8'), ctx);
  const app = window.__afLabel; assert.equal(await app.ready, true);
  const text = e => [e.textContent, ...e.children.map(text)].join(' ');
  const click = async (group, value) => { const b = el['g_' + group].children.find(x => x.dataset.value === value); assert.ok(b, `${group}=${value}`); await b.trigger('click'); };

  // 1) 초기: 진행률 0/119, 첫 미검수 포인트, 상단에 세트·ID 크게 표시, 입력 비어 있음, 예측값 없음
  assert.equal(el.progressText.textContent, '0 / 119');
  const d0 = app.state.detail; assert.ok(d0 && d0.state === 'not_started');
  assert.equal(el.pointId.textContent, d0.point_id); assert.equal(el.setBig.textContent, `${d0.set_no}세트`);
  assert.equal(el.afVideo.src, d0.video_url); assert.equal(el.afVideo.loadCalls, 1);
  for (const k of ['server', 'point_winner', 'finish_type', 'certainty']) assert.equal(app.collect()[k], '');
  for (const w of ['pred', 'model', 'inference', '예측']) assert.ok(!Object.values(el).some(e => text(e).includes(w)), w);
  step('초기 0/119 · 상단 세트/ID 표시 · 입력 비어 있음 · 예측값 없음');

  // 2) 영상 이동: 시작 위치, ±1초, ±5초, 종료 3초 전, 속도, 끝에서 멈춤
  await el.afVideo.trigger('loadedmetadata'); assert.ok(Math.abs(el.afVideo.currentTime - d0.start_seconds) < 1e-9);
  await el.fwd5Button.trigger('click'); assert.ok(Math.abs(el.afVideo.currentTime - (d0.start_seconds + 5)) < 1e-9);
  await el.back1Button.trigger('click'); assert.ok(Math.abs(el.afVideo.currentTime - (d0.start_seconds + 4)) < 1e-9);
  await el.endButton.trigger('click'); assert.ok(Math.abs(el.afVideo.currentTime - Math.max(d0.start_seconds, d0.end_seconds - 3)) < 1e-9);
  el.speedSelect.value = '0.25'; await el.playButton.trigger('click'); assert.equal(el.afVideo.paused, false); assert.equal(el.afVideo.playbackRate, 0.25);
  el.afVideo.currentTime = d0.end_seconds + 0.01; await el.afVideo.trigger('timeupdate'); assert.equal(el.afVideo.paused, true);
  await el.back5Button.trigger('click'); await el.back5Button.trigger('click'); await el.back5Button.trigger('click'); await el.back5Button.trigger('click');
  assert.ok(el.afVideo.currentTime >= d0.start_seconds - 3 - 1e-9);   // 포인트 앞 3초보다 앞으로 가지 않음
  await el.startButton.trigger('click'); assert.ok(Math.abs(el.afVideo.currentTime - d0.start_seconds) < 1e-9);
  assert.ok(el.segmentClock.textContent.includes('포인트 구간'));
  step('시작·±1초·±5초·종료 3초 전·0.25배 재생·포인트 끝 자동 정지');

  // 3) 필수 누락 → 저장 안 함, 선택 후 '저장 후 다음' → POST 1건, ID 일치, 다음 포인트로, 진행률 1/119
  assert.equal(await app.save(true), false); assert.equal(posts.length, 0); assert.ok(el.saveStatus.textContent.includes('서브 선수'));
  await click('server', '아래쪽'); await click('point_winner', '아래쪽'); await click('finish_type', '서브 에이스'); await click('certainty', '확실');
  assert.ok(el.phaseBadge.textContent.includes('서브 종료')); assert.equal(app.isDirty(), true); assert.equal(el.dirtyBadge.textContent, '저장 안 됨');
  await click('out_display', 'no'); el.noteInput.value = '센터 에이스'; await el.noteInput.trigger('input');
  assert.equal(await app.save(true), true); assert.equal(posts.length, 1);
  assert.equal(posts[0].body.point_id, d0.point_id); assert.ok(posts[0].uri.endsWith(`/api/af/points/${d0.point_id}/save`));
  assert.notEqual(app.state.detail.point_id, d0.point_id); assert.equal(el.progressText.textContent, '1 / 119');
  assert.equal(app.collect().finish_type, ''); assert.equal(el.pointId.textContent, app.state.detail.point_id);
  step('필수 누락 시 저장 안 함 · 저장 후 다음 · 요청 ID = 화면 ID · 진행률 1/119');

  // 4) 저장 안 한 변경 경고: 취소하면 이동 안 함
  const d1 = app.state.detail; await click('server', '위쪽');
  confirmAnswer = false; assert.equal(await app.open(d0.point_id), false); assert.equal(app.state.detail.point_id, d1.point_id);
  confirmAnswer = true; assert.equal(await app.open(d0.point_id), true);
  step('저장 안 한 변경 → 이동 확인(취소 시 머무름)');

  // 5) 다시 열면 값 유지 + 검수 완료 표시 + 수정 저장(revision 2) + 목록 상태
  assert.equal(app.collect().finish_type, '서브 에이스'); assert.equal(app.collect().note, '센터 에이스'); assert.ok(el.stateBadge.textContent.includes('검수 완료'));
  await click('certainty', '불확실'); assert.equal(await app.save(false), true); assert.equal(app.state.detail.revision, 2);
  const listed = (await (await fetch(base + '/api/af/points')).json()).points.find(p => p.point_id === d0.point_id); assert.equal(listed.state, 'uncertain');
  step('재열기 값 유지 · 검수 완료 표시 · 수정 저장 revision 2');

  // 6) 필터·검색
  app.state.filter = 'uncertain'; await el.searchInput.trigger('input');
  const items = el.pointList.children.filter(c => c.className === 'af-item'); assert.equal(items.length, 1);
  app.state.filter = 'all'; el.searchInput.value = d1.point_id.slice(3); await el.searchInput.trigger('input');
  assert.equal(el.pointList.children.filter(c => c.className === 'af-item').length, 1);
  el.searchInput.value = ''; app.state.filter = 'excluded'; await el.searchInput.trigger('input');
  assert.equal(el.pointList.children.filter(c => c.className === 'af-item').length, app.state.progress.auto_excluded);   // v1 5 · v2 6
  step(`상태 필터(불확실 1) · 검색 · 자동 제외 필터 ${app.state.progress.auto_excluded}`);

  // 6-1) 선택 버튼: 라디오 그룹 표시(aria-checked·tabindex), 그룹당 하나, 키보드 선택, 저장·재열기·저장 후 다음 반영
  const checked = key => el['g_' + key].children.filter(b => b.getAttribute('aria-checked') === 'true').map(b => b.dataset.value);
  const btn = (key, v) => el['g_' + key].children.find(b => b.dataset.value === v);
  app.state.filter = 'all'; el.searchInput.value = ''; await el.searchInput.trigger('input');
  assert.equal(await app.open(d0.point_id, { force: true }), true);
  const saved0 = app.state.detail.labels;
  for (const k of ['server', 'point_winner', 'finish_type', 'certainty']) assert.deepEqual(checked(k), [saved0[k]], `재열기 표시 ${k}`);
  assert.ok(el.g_server.children.every(b => b.getAttribute('role') === 'radio'));
  assert.deepEqual(el.g_server.children.map(b => b.getAttribute('tabindex')), el.g_server.children.map(b => b.dataset.value === saved0.server ? '0' : '-1'));
  await click('server', '위쪽'); assert.deepEqual(checked('server'), ['위쪽']);
  await click('server', '판단불가'); assert.deepEqual(checked('server'), ['판단불가']);   // 이전 선택 즉시 해제
  await btn('server', '판단불가').trigger('keydown', { key: 'ArrowLeft' }); assert.deepEqual(checked('server'), ['아래쪽']);
  await btn('server', '아래쪽').trigger('keydown', { key: 'Home' }); assert.deepEqual(checked('server'), ['위쪽']);
  await btn('server', '위쪽').trigger('keydown', { key: 'End' }); assert.deepEqual(checked('server'), ['판단불가']);
  await btn('server', '위쪽').trigger('keydown', { key: ' ' }); assert.deepEqual(checked('server'), ['위쪽']);
  await btn('server', '위쪽').trigger('keydown', { key: 'ArrowLeft' }); assert.deepEqual(checked('server'), ['판단불가']);   // 처음에서 ← 는 끝으로
  await btn('server', '판단불가').trigger('keydown', { key: 'ArrowRight' }); assert.deepEqual(checked('server'), ['위쪽']);
  el.afVideo.pause(); for (const f of docListeners.keydown) f({ key: ' ', target: btn('server', '위쪽'), preventDefault() {} });
  assert.equal(el.afVideo.paused, true);   // 선택 버튼 위 Space 는 영상 재생 단축키로 쓰이지 않음
  await btn('finish_type', saved0.finish_type).trigger('keydown', { key: 'ArrowRight' });
  const ft = checked('finish_type')[0]; assert.notEqual(ft, saved0.finish_type);
  await click('certainty', '확실'); await click('point_winner', '위쪽');
  if (ft === '판단불가') await click('finish_type', '위너');
  const want = app.collect(); assert.equal(await app.save(false), true);
  const sent = posts.at(-1).body; for (const k of ['server', 'point_winner', 'finish_type', 'certainty']) assert.equal(sent[k], want[k]);
  const fresh = await (await fetch(base + `/api/af/points/${d0.point_id}`)).json();   // 새로고침과 같은 재조회
  for (const k of ['server', 'point_winner', 'finish_type', 'certainty']) assert.equal(fresh.labels[k], want[k], `재조회 ${k}`);
  assert.equal(await app.open(d1.point_id, { force: true }), true); assert.equal(await app.open(d0.point_id, { force: true }), true);
  for (const k of ['server', 'point_winner', 'finish_type', 'certainty']) assert.deepEqual(checked(k), [want[k]], `다시 열기 ${k}`);
  await click('certainty', '불확실'); assert.equal(await app.save(true), true);
  const nd = app.state.detail; assert.notEqual(nd.point_id, d0.point_id);
  for (const k of ['server', 'point_winner', 'finish_type', 'certainty']) assert.deepEqual(checked(k), nd.labels[k] ? [nd.labels[k]] : [], `다음 포인트 ${k}`);
  assert.equal(btn('server', '위쪽').getAttribute('tabindex'), nd.labels.server ? (nd.labels.server === '위쪽' ? '0' : '-1') : '0');
  global.__uiSaved = { id: d0.point_id, ...want, certainty: '불확실' };
  step('선택 버튼: 그룹당 하나 · 즉시 해제 · 키보드(←→ Home End Space) · 영상 단축키와 분리 · 저장·재조회·다시 열기·저장 후 다음 표시');

  // 7) 서버 거부(오래된 revision) → 실패 표시
  assert.equal(await app.open(d0.point_id, { force: true }), true);   // 저장된 포인트(revision ≥ 1)에서 오래된 revision 으로 저장 시도
  app.state.detail.revision = 0; await click('server', app.collect().server === '위쪽' ? '아래쪽' : '위쪽');
  assert.equal(await app.save(false), false); assert.ok(el.saveStatus.textContent.includes('저장 실패'));
  step('서버 거부 시 저장 실패 표시');

  // 8) 구간 수정 모드: 원본 앞뒤 자유 탐색
  assert.equal(await app.open(d1.point_id, { force: true }), true); const s1 = app.state.detail;
  app.setEdit(true); assert.equal(el.segEditor.hidden, false);
  await el.nextStartButton.trigger('click'); assert.ok(Math.abs(el.afVideo.currentTime - s1.neighbors.next.start_seconds) < 1e-9);
  el.afVideo.currentTime = s1.start_seconds; await el.back5Button.trigger('click'); await el.back5Button.trigger('click');
  assert.ok(el.afVideo.currentTime < s1.start_seconds - 3 || el.afVideo.currentTime === 0);   // 편집 모드: 포인트 앞 3초 제한 없음
  await el.fwd01Button.trigger('click');
  step('구간 수정 모드: 다음 구간 시작으로 · 구간 밖 탐색 · 0.1초 이동');

  // 9) 저장 안 한 라벨이 있으면 구간 수정 차단
  let n0 = posts.length; await click('server', '위쪽'); await el.confirmSegButton.trigger('click');
  assert.equal(posts.length, n0); assert.ok(el.segStatus.textContent.includes('저장하지 않은'));
  assert.equal(await app.open(s1.point_id, { force: true }), true);
  step('라벨 미저장 상태에서 구간 수정 차단');

  // 10) 시간 조정(끝 −0.5초) → 같은 ID, 구간 반영
  el.segEnd.value = String(s1.end_seconds - 0.5); await el.applyRangeButton.trigger('click');
  assert.equal(posts.at(-1).body.point_id, s1.point_id); assert.ok(posts.at(-1).uri.endsWith(`/api/af/segments/${s1.point_id}/adjust`));
  assert.equal(app.state.detail.point_id, s1.point_id); assert.ok(Math.abs(app.state.detail.end_seconds - (s1.end_seconds - 0.5)) < 1e-6);
  assert.ok(el.segStatus.textContent.includes('구간 저장 완료'), el.segStatus.textContent);
  step('시간 조정 저장 · 같은 ID 유지');

  // 11) 현재 위치에서 분리 → 새 ID 두 개, 진행률 분모 +1
  const s2 = app.state.detail; const before = app.state.progress.total;
  el.afVideo.currentTime = (s2.start_seconds + s2.end_seconds) / 2; await el.splitButton.trigger('click');
  assert.equal(app.state.detail.point_id, s2.point_id + 'A'); assert.equal(app.state.progress.total, before + 1);
  assert.equal(el.pointId.textContent, s2.point_id + 'A'); assert.ok(el.segOrigin.textContent.includes('분리로 생성'));
  step('현재 위치에서 분리 · 새 ID 표시 · 진행률 분모 +1');

  // 11-1) 분리된 앞 포인트는 뒤 포인트 범위로 재생·탐색되지 않음(보통 모드), 뒤 포인트는 앞 포인트 범위로 가지 않음
  app.setEdit(false); const A = app.state.detail; assert.equal(A.neighbors.next.start_seconds, A.end_seconds);
  el.afVideo.currentTime = A.end_seconds - 1; await el.fwd5Button.trigger('click');
  assert.ok(el.afVideo.currentTime <= A.end_seconds + 1e-9, `A 탐색 ${el.afVideo.currentTime} > ${A.end_seconds}`);
  el.stopCheck.checked = false; el.postCheck.checked = true; el.afVideo.currentTime = A.end_seconds - 0.5;
  await el.playButton.trigger('click'); assert.equal(el.afVideo.paused, false);
  el.afVideo.currentTime = A.end_seconds + 0.01; await el.afVideo.trigger('timeupdate'); assert.equal(el.afVideo.paused, true);   // '끝에서 멈춤'을 꺼도 뒤 포인트 시작에서 멈춤
  assert.equal(await app.open(A.neighbors.next.point_id, { force: true }), true); const Bp = app.state.detail;
  await el.back5Button.trigger('click'); assert.ok(el.afVideo.currentTime >= Bp.start_seconds - 1e-9, `B 탐색 ${el.afVideo.currentTime} < ${Bp.start_seconds}`);
  el.stopCheck.checked = true; el.postCheck.checked = false;
  assert.equal(await app.open(A.point_id, { force: true }), true); app.setEdit(true);
  step('분리된 두 포인트: 앞 포인트는 뒤 포인트 시작에서 멈춤 · 서로의 범위로 탐색 안 됨');

  // 12) 다음 구간과 병합 → 다시 하나, 분모 원복
  await el.mergeNextButton.trigger('click');
  assert.equal(app.state.detail.point_id, s2.point_id + 'C'); assert.equal(app.state.progress.total, before);
  assert.ok(el.segOrigin.textContent.includes('병합으로 생성'));
  app.state.filter = 'retired'; await el.searchInput.trigger('input');
  assert.equal(el.pointList.children.filter(c => c.className === 'af-item').length, 3);
  step('다음 구간과 병합 · 대체됨 필터 3개(원래·분리 2)');

  // 13) 라벨이 있는 포인트의 구간 조정 → 라벨 그대로, 재검수 표시
  app.state.filter = 'all'; assert.equal(await app.open(d0.point_id, { force: true }), true);
  const lab0 = app.collect().finish_type; const s3 = app.state.detail;
  el.segStart.value = String(s3.start_seconds + 0.2); await el.applyRangeButton.trigger('click');
  assert.equal(app.state.detail.state, 'stale'); assert.equal(app.collect().finish_type, lab0);
  assert.equal(el.labelNotice.hidden, false); assert.ok(el.labelNotice.textContent.includes('재검수 필요'));
  step('라벨 있는 구간 조정 → 값 유지 · 재검수 필요 표시');
  // 14) 정답 기록 영역 '포인트 아님(제외)' → 정답 입력 없이 제외, 입력 중 메모 유지, '제외' 필터, '포인트로 포함' 복구
  app.setEdit(false); app.state.filter = 'all'; el.searchInput.value = ''; await el.searchInput.trigger('input');
  const tgt = app.state.points.find(p => p.state === 'not_started' && !['excluded', 'manual_excluded'].includes(p.confidence));
  assert.equal(await app.open(tgt.point_id, { force: true }), true);
  const t0 = app.state.progress.total; assert.equal(el.excludePointButton.textContent, '포인트 아님(제외)');
  for (const k of ['server', 'point_winner', 'finish_type', 'certainty']) assert.equal(app.collect()[k], '');   // 정답 입력 없음
  el.noteInput.value = '리플레이만 있음'; await el.noteInput.trigger('input');
  const n14 = posts.length; await el.excludePointButton.trigger('click');
  assert.equal(posts.length, n14 + 1); const pe = posts.at(-1);
  assert.ok(pe.uri.endsWith(`/api/af/segments/${tgt.point_id}/status`)); assert.equal(pe.body.action, 'exclude'); assert.ok(pe.body.reason.includes('리플레이만 있음'));
  assert.ok(!posts.slice(n14).some(x => x.uri.endsWith('/save')));   // 라벨 저장 요청 없음
  assert.equal(app.state.detail.confidence, 'manual_excluded'); assert.equal(app.state.progress.total, t0 - 1);
  assert.equal(el.excludePointButton.textContent, '포인트로 포함'); assert.equal(el.noteInput.value, '리플레이만 있음');
  assert.equal(el.labelNotice.hidden, false); assert.ok(el.labelNotice.textContent.includes('제외된 구간'));
  assert.ok(el.saveStatus.textContent.includes('제외했습니다'));
  app.state.filter = 'excluded'; await el.searchInput.trigger('input');
  assert.ok(el.pointList.children.some(c => c.className === 'af-item' && text(c).includes(tgt.point_id.replace(/^AF2?_/, ''))));
  await el.excludePointButton.trigger('click');
  assert.equal(posts.at(-1).body.action, 'include'); assert.equal(app.state.progress.total, t0); assert.equal(el.excludePointButton.textContent, '포인트 아님(제외)');
  app.state.filter = 'all';
  step('정답 기록 영역 포인트 아님(제외): 정답 입력 없이 제외 · 메모 유지 · 진행률 −1 · 제외 필터 · 포인트로 포함 복구');
  console.log(JSON.stringify({ ok: true, saved: global.__uiSaved }));
}
main().catch(e => { console.error('FAIL', e); process.exit(1); });
