/* additional.js 를 DOM 테스트 더블 + 실제 HTTP API(임시 상태 폴더로 띄운 서버)로 실행한다.
   상호작용·정책 검사이며 실제 브라우저 레이아웃이나 영상 디코딩 검사를 대신하지 않는다.
   사용법: node tests/ui_additional_test.cjs http://127.0.0.1:<임시 서버 포트> */
'use strict';
const fs = require('fs'); const vm = require('vm'); const path = require('path'); const assert = require('assert/strict');
const root = path.resolve(__dirname, '..'); const base = process.argv[2];
if (!base || base.endsWith(':8765')) { console.error('임시 서버 주소가 필요합니다(실제 8765 서버에는 쓰지 않음).'); process.exit(2); }
class Element {
  constructor(tag = 'div') { this.tagName = tag; this.children = []; this.listeners = {}; this.attributes = {}; this.dataset = {}; this.value = ''; this.textContent = ''; this.hidden = false; this.disabled = false; this.className = ''; this.src = ''; this.checked = false; this.duration = 5.4; this.loadCalls = 0; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = [...nodes]; }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return this.attributes[k]; }
  addEventListener(k, v) { (this.listeners[k] ||= []).push(v); }
  async trigger(k) { await Promise.all((this.listeners[k] || []).map(f => f({ target: this }))); }
  pause() { this.paused = true; }
  load() { this.loadCalls++; }
}
async function main() {
  const html = fs.readFileSync(path.join(root, 'static/additional.html'), 'utf8'); const el = {};
  for (const m of html.matchAll(/id="([^"]+)"/g)) el[m[1]] = new Element();
  el.stateFilter.value = 'all'; el.candidateFilter.value = 'all';
  let confirmAnswer = true;
  const document = { getElementById: id => { assert.ok(el[id], `missing id ${id}`); return el[id]; }, createElement: tag => new Element(tag) };
  const window = { location: { href: base + '/additional' }, history: { replaceState: (_a, _b, url) => { window.location.href = base + url; } }, confirm: () => confirmAnswer };
  const context = vm.createContext({ document, window, fetch: (uri, opts) => fetch(base + uri, opts), URL, console });
  vm.runInContext(fs.readFileSync(path.join(root, 'static/additional.js'), 'utf8'), context);
  const app = window.TennisAdditionalApp; assert.equal(await app.ready, true);
  const set = async (id, value, ev = 'change') => { el[id].value = value; await el[id].trigger(ev); };
  const check = async on => { for (const id of ['checkServer', 'checkShots', 'checkWinner', 'checkFinish', 'checkCommentary']) { el[id].checked = on; await el[id].trigger('change'); } };

  // 1) 목록·초기 상태: 28개, 모두 미확정
  assert.equal(el.clipList.children.length, 28); assert.equal(app.snapshot().selected, 'ADD_01'); assert.equal(el.addProgressText.textContent, '0 / 28');
  assert.equal(el.addCounts.textContent, '검수 완료 0 · 입력 중 0 · 미입력 28');
  assert.equal(el.candidateFilter.children.length, 5); assert.equal(el.unconfirmedNotice.hidden, false);
  assert.ok(el.candidateBadge.textContent.includes('파일명 후보: 네트 실수') && el.candidateBadge.textContent.includes('미확정'));
  assert.equal(el.evFinish.value, ''); assert.equal(el.matchVideo.src, '/video/ADD_01'); assert.equal(el.originalVideoLink.href, '/original/ADD_01');
  assert.equal(el.completeButton.disabled, true);
  await el.matchVideo.trigger('loadedmetadata'); assert.ok(el.videoStatus.textContent.includes('5.4초'));

  // 2) 네트 실수 랠리 입력 → 확인 → 초안 → 검수 완료
  await set('evServer', '아래쪽'); app.addShot(); app.addShot(); app.addShot();
  const rows = app.rows(); assert.equal(rows.length, 3);
  assert.deepEqual(rows.map(r => r.player.value), ['아래쪽', '위쪽', '아래쪽']); assert.equal(rows[0].input.value, '서브');
  rows[1].input.value = '포핸드 리턴'; rows[2].input.value = '백핸드 스트로크'; await rows[2].input.trigger('input');
  app.fillCount(); assert.equal(el.evShotCount.value, '3');
  await set('evFinish', '네트 실수'); await set('evWinner', '위쪽');
  assert.equal(el.candidateNotice.hidden, true); assert.equal(el.rallyEditor.hidden, false); assert.equal(el.serveAttemptsField.hidden, true);
  assert.ok(el.blockers.textContent.includes('입력 확인'));
  const preview = await app.checkEvents(); assert.equal(preview.valid, true); assert.equal(el.eventProblems.hidden, true);
  assert.ok(el.eventSummary.textContent.includes('실수 선수 아래쪽') && el.eventSummary.textContent.includes('미확정'));
  app.useDraft(); assert.ok(el.commentaryInput.value.includes('네트에 걸리면서 위쪽 선수가 득점'));
  await check(true); await set('reviewerInput', 'UI 검수자', 'input');
  assert.equal(el.completeButton.disabled, false); assert.equal(app.isDirty(), true);
  assert.equal(await app.completeReview(), true); assert.equal(app.snapshot().state, 'completed');
  assert.equal(el.stateBadge.textContent, '검수 완료'); assert.equal(el.unconfirmedNotice.hidden, true); assert.equal(el.reopenButton.hidden, false);
  assert.equal(el.evServer.disabled, true); assert.equal(app.rows()[0].input.disabled, true); assert.equal(app.isDirty(), false);
  assert.equal(el.addProgressText.textContent, '1 / 28');
  assert.equal(el.clipList.children[0].children[0].textContent, '검수 완료');

  // 3) 잘못된 입력: 위너인데 마지막 타구에 위너 없음 / 득점 주체 반대
  await app.loadClip('ADD_21');
  await set('evServer', '위쪽'); app.addShot(); app.addShot();
  app.rows()[1].input.value = '포핸드 리턴'; app.fillCount(); await set('evFinish', '위너'); await set('evWinner', '위쪽');
  await app.checkEvents(); assert.equal(el.eventProblems.hidden, false); assert.ok(el.eventProblems.textContent.includes('위너'));
  assert.equal(el.completeButton.disabled, true); assert.equal(el.useDraftButton.disabled, true); assert.equal(el.validBadge.textContent, '모순 있음');
  // 진행 저장은 가능하고(입력 중), 다시 열어도 유지
  assert.equal(await app.saveProgress(), true); assert.equal(app.snapshot().state, 'in_progress');
  await app.loadClip('ADD_22'); await app.loadClip('ADD_21');
  assert.equal(el.evFinish.value, '위너'); assert.equal(app.rows().length, 2); assert.equal(app.rows()[1].input.value, '포핸드 리턴'); assert.equal(el.eventProblems.hidden, false);

  // 4) 파일명 후보와 다른 선택 → 검수 의견 필요
  await app.loadClip('ADD_08'); await set('evFinish', '네트 실수');
  assert.equal(el.candidateNotice.hidden, false); assert.ok(el.candidateNotice.textContent.includes('아웃'));
  assert.ok(el.blockers.textContent.includes('검수 의견'));

  // 5) 미저장 이동 확인
  confirmAnswer = false; assert.equal(await app.loadClip('ADD_09'), false); assert.equal(app.snapshot().selected, 'ADD_08'); confirmAnswer = true;

  // 6) 서브 에이스: 랠리 편집기 숨김, 몇 번째 서브 필요
  await app.loadClip('ADD_15'); await set('evFinish', '서브 에이스');
  assert.equal(el.rallyEditor.hidden, true); assert.equal(el.serveAttemptsField.hidden, false); assert.ok(el.serveOnlyNote.textContent.includes('타구 수는 1'));
  await set('evServer', '위쪽'); await set('evWinner', '위쪽'); await set('evShotCount', '1', 'input');
  let r = await app.checkEvents(); assert.equal(r.valid, false);
  await set('evServeAttempts', '2'); r = await app.checkEvents(); assert.equal(r.valid, true);
  assert.ok(el.eventSummary.textContent.includes('두 번째 서브')); app.useDraft(); assert.ok(el.commentaryInput.value.includes('에이스'));
  await set('evWinner', '아래쪽'); r = await app.checkEvents(); assert.equal(r.valid, false); assert.ok(el.eventProblems.textContent.includes('서브한 선수'));
  await set('evWinner', '위쪽'); await app.checkEvents(); await check(true); await set('reviewerInput', 'UI 검수자', 'input');
  assert.equal(await app.completeReview(), true);

  // 7) 더블폴트: 득점은 리시브 선수, 타구 수 0
  await app.loadClip('ADD_25'); await set('evFinish', '더블폴트'); await set('evServer', '아래쪽'); await set('evWinner', '아래쪽'); await set('evShotCount', '0', 'input');
  r = await app.checkEvents(); assert.equal(r.valid, false);
  await set('evWinner', '위쪽'); r = await app.checkEvents(); assert.equal(r.valid, true); assert.ok(el.eventSummary.textContent.includes('랠리 0구'));
  assert.ok(el.serveOnlyNote.textContent.includes('더블폴트'));

  // 8) 검수 완료 취소
  await app.loadClip('ADD_01'); assert.equal(await app.reopenReview(), true); assert.equal(app.snapshot().state, 'in_progress'); assert.equal(el.evServer.disabled, false);

  // 9) 필터
  el.stateFilter.value = 'completed'; await el.stateFilter.trigger('change'); assert.equal(el.clipList.children.length, 1);
  el.stateFilter.value = 'all'; el.candidateFilter.value = '더블폴트'; await el.candidateFilter.trigger('change'); assert.equal(el.clipList.children.length, 4);
  el.candidateFilter.value = 'all'; el.searchInput.value = 'serve_ace'; await el.searchInput.trigger('input'); assert.equal(el.clipList.children.length, 6);
  el.searchInput.value = ''; await el.searchInput.trigger('input');

  // 10) 합본 내보내기: 검수 완료(ADD_15)만 학습·평가 포함
  const result = await app.exportData(); assert.ok(result);
  assert.equal(result.counts.total_records, 46); assert.equal(result.counts.eligible_additional, 1);
  assert.equal(el.exportLinks.hidden, false); assert.equal(el.exportLinks.children.length, 5); assert.ok(el.exportStatus.textContent.includes('미검수 제외'));
  console.log('additional UI DOM test passed:', JSON.stringify(app.snapshot().selected), result.export_name);
}
main().catch(error => { console.error(error); process.exit(1); });
