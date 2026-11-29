/* lastshot.js 를 DOM 테스트 더블 + 실제 HTTP API(임시 상태 폴더·임시 labels CSV 로 띄운 서버)로 실행한다.
   상호작용·정책 검사이며 실제 브라우저 레이아웃이나 영상 디코딩 검사를 대신하지 않는다.
   사용법: node tests/ui_lastshot_test.cjs http://127.0.0.1:<임시 서버 포트> */
'use strict';
const fs = require('fs'); const vm = require('vm'); const path = require('path'); const assert = require('assert/strict');
const root = path.resolve(__dirname, '..'); const base = process.argv[2];
if (!base || base.endsWith(':8765')) { console.error('임시 서버 주소가 필요합니다(실제 8765 서버에는 쓰지 않음).'); process.exit(2); }
class Element {
  constructor(tag = 'div') { this.tagName = tag.toUpperCase(); this.children = []; this.listeners = {}; this.attributes = {}; this.dataset = {}; this.value = ''; this.textContent = ''; this.hidden = false; this.disabled = false; this.className = ''; this.src = ''; this.min = ''; this.max = ''; this.currentTime = 0; this.playbackRate = 1; this.paused = true; this.loadCalls = 0; this.type = ''; }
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
const results = []; const step = (name) => { results.push({ name, ok: true }); console.log('PASS ' + name); };
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function main() {
  const html = fs.readFileSync(path.join(root, 'static/lastshot.html'), 'utf8'); const el = {};
  for (const m of html.matchAll(/id="([^"]+)"/g)) el[m[1]] = new Element();
  el.speedSelect.value = '0.25'; el.visibleSelect.value = ''; el.lsVideo.tagName = 'VIDEO';
  const posts = []; let confirmAnswer = true;
  const document = { getElementById: id => { assert.ok(el[id], `missing id ${id}`); return el[id]; }, createElement: tag => new Element(tag) };
  const window = { location: { href: base + '/lastshot' }, history: { replaceState: (_a, _b, url) => { window.location.href = base + url; } }, confirm: () => confirmAnswer };
  const fetchW = (uri, opts) => { if (opts && opts.method === 'POST') posts.push(uri); return fetch(base + uri, opts); };
  vm.runInContext(fs.readFileSync(path.join(root, 'static/lastshot.js'), 'utf8'), vm.createContext({ document, window, fetch: fetchW, URL, console }));
  const app = window.TennisLastShotApp; assert.equal(await app.ready, true);
  const text = e => [e.textContent, ...e.children.map(text)].join(' ');

  // 1) 목록 24개, 진행률 0/24, 입력란 비어 있음, 자동 탐지값 없음
  assert.equal(el.pointList.children.length, 24); assert.equal(el.progressText.textContent, '0 / 24');
  const d0 = await (await fetch(base + '/api/lastshot/points/' + app.snapshot().selected)).json();
  assert.equal(el.lastShotFrame.value, ''); assert.equal(app.snapshot().certainty, ''); assert.equal(app.snapshot().hitter, '');
  assert.equal(el.lsVideo.src, d0.video_url); assert.equal(el.lsVideo.loadCalls, 1);
  for (const w of ['A_time', 'C1', 'MAD', 'audio', 'estimate']) assert.ok(!JSON.stringify(d0).includes(w) && !Object.values(el).some(e => text(e).includes(w)), w);
  step('24개 목록 · 0/24 · 입력란 비어 있음 · 자동 탐지값 없음');

  // 2) 프레임 이동과 원본 프레임 번호 매핑 (영상 k = 원본 first_frame + k, 시간 (k+0.5)/30)
  await el.lsVideo.trigger('loadedmetadata'); assert.equal(app.snapshot().k, 0); assert.equal(el.frameNo.textContent, `#${d0.first_frame}`);
  await el.fwd1Button.trigger('click'); assert.equal(app.snapshot().original, d0.first_frame + 1); assert.ok(Math.abs(el.lsVideo.currentTime - 1.5 / 30) < 1e-9);
  await el.fwd10Button.trigger('click'); assert.equal(app.snapshot().k, 11); await el.back1Button.trigger('click'); assert.equal(app.snapshot().k, 10);
  await el.back10Button.trigger('click'); await el.back10Button.trigger('click'); assert.equal(app.snapshot().k, 0);           // 0 아래로 내려가지 않음
  el.frameSlider.value = String(d0.frame_count + 50); await el.frameSlider.trigger('input'); assert.equal(app.snapshot().k, d0.frame_count - 1);
  el.lsVideo.currentTime = 42 / 30 + 0.01; await el.lsVideo.trigger('seeked'); assert.equal(app.snapshot().k, 42); assert.equal(el.frameNo.textContent, `#${d0.first_frame + 42}`);
  await el.playButton.trigger('click'); assert.equal(el.lsVideo.paused, false); assert.equal(el.lsVideo.playbackRate, 0.25);
  el.lsVideo.currentTime = 57 / 30 + 0.02; await el.playButton.trigger('click'); assert.equal(el.lsVideo.paused, true); assert.equal(app.snapshot().k, 57);
  step('프레임 ±1·±10·슬라이더·재생/정지 후 원본 프레임 번호 매핑');

  // 3) 현재 프레임 지정 → 확실 저장 시 검증, '저장 후 다음 영상'
  await el.markLastButton.trigger('click'); assert.equal(el.lastShotFrame.value, String(d0.first_frame + 57));
  assert.equal(await app.save(true), false); assert.equal(posts.length, 0); assert.ok(el.formProblems.textContent.includes('확실성'));     // 확실성 없으면 저장 안 함
  app.setCertainty('확실'); assert.equal(await app.save(true), false); assert.ok(el.formProblems.textContent.includes('타구 선수'));
  app.setHitter('아래쪽'); el.reviewerInput.value = '검수자'; await el.reviewerInput.trigger('input');
  await el.markEndButton.trigger('click');
  const first = app.snapshot().selected; assert.equal(await app.save(true), true); assert.equal(posts.length, 1);
  assert.notEqual(app.snapshot().selected, first); assert.equal(el.progressText.textContent, '1 / 24');
  assert.equal(el.lastShotFrame.value, ''); assert.equal(el.reviewerInput.value, '검수자');            // 다음 영상은 비어 있고 검수자 이름만 유지
  step('현재 프레임 지정 · 입력 검증 · 저장 후 다음 영상 · 진행률 1/24');

  // 4) 불확실: 프레임 있으면 거부, 후보 범위로 저장 / 판단불가 저장
  const d1 = await (await fetch(base + '/api/lastshot/points/' + app.snapshot().selected)).json();
  await el.lsVideo.trigger('loadedmetadata'); app.seekFrame(20); await el.markLastButton.trigger('click'); app.setCertainty('불확실');
  assert.equal(await app.save(false), false); assert.ok(el.formProblems.textContent.includes('비워'));
  await el.clearLastButton.trigger('click'); await el.candStartButton.trigger('click'); app.seekFrame(30); await el.candEndButton.trigger('click');
  assert.equal(await app.save(false), true);
  let saved = await (await fetch(base + '/api/lastshot/points/' + d1.point_id)).json();
  assert.equal(saved.labels.candidate_frames, `${d1.first_frame + 20}-${d1.first_frame + 30}`); assert.equal(saved.labels.last_shot_frame, '');
  await app.step(1); app.setCertainty('판단불가'); el.visibleSelect.value = 'unclear'; await el.visibleSelect.trigger('change'); assert.equal(await app.save(true), true);
  assert.equal(el.progressText.textContent, '3 / 24');
  step('불확실(후보 범위)·판단불가 저장, 불확실인데 프레임이 있으면 거부');

  // 5) 이전 포인트로 돌아가 수정 · 다시 불러와도 유지(새로고침)
  await app.loadPoint(first); assert.equal(el.lastShotFrame.value, String(d0.first_frame + 57)); assert.equal(app.snapshot().certainty, '확실'); assert.equal(app.snapshot().hitter, '아래쪽');
  el.noteInput.value = '공이 선수에 가려짐'; await el.noteInput.trigger('input'); assert.equal(app.snapshot().dirty, true);
  confirmAnswer = false; assert.equal(await app.step(1), false); assert.equal(app.snapshot().selected, first);   // 저장 안 한 변경이 있으면 이동 확인
  confirmAnswer = true; assert.equal(await app.save(false), true); assert.equal(app.snapshot().revision, 2);
  saved = await (await fetch(base + '/api/lastshot/points/' + first)).json(); assert.equal(saved.labels.note, '공이 선수에 가려짐');
  step('이전 포인트 수정(revision 2) · 미저장 이동 확인 · 서버 재조회 시 유지');

  fs.writeFileSync(path.join(root, 'artifacts/ui_lastshot_test_results.json'), JSON.stringify({ success: true, tool: 'VSCode Node + VM DOM test double + actual HTTP API (temporary labels CSV/state)', base, results }, null, 2));
}
main().catch(error => { console.error(error); process.exit(1); });
