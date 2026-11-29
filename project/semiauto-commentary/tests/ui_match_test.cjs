/* match.js 를 DOM 테스트 더블 + 실제 HTTP API(임시 상태 폴더로 띄운 서버)로 실행한다.
   상호작용·정책 검사이며 실제 브라우저 레이아웃이나 영상 디코딩 검사를 대신하지 않는다.
   사용법: node tests/ui_match_test.cjs http://127.0.0.1:<임시 서버 포트> */
'use strict';
const fs = require('fs'); const vm = require('vm'); const path = require('path'); const assert = require('assert/strict');
const root = path.resolve(__dirname, '..'); const base = process.argv[2];
if (!base || base.endsWith(':8765')) { console.error('임시 서버 주소가 필요합니다(실제 8765 서버에는 쓰지 않음).'); process.exit(2); }
class Element {
  constructor(tag = 'div') { this.tagName = tag; this.children = []; this.listeners = {}; this.attributes = {}; this.dataset = {}; this.value = ''; this.textContent = ''; this.hidden = false; this.disabled = false; this.className = ''; this.src = ''; this.checked = false; this.duration = 489.4; this.currentTime = 0; this.playbackRate = 1; this.plays = 0; this.loadCalls = 0; this.paused = true; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = [...nodes]; }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return this.attributes[k]; }
  addEventListener(k, v) { (this.listeners[k] ||= []).push(v); }
  async trigger(k) { await Promise.all((this.listeners[k] || []).map(f => f({ target: this }))); }
  pause() { this.paused = true; }
  play() { this.paused = false; this.plays++; return Promise.resolve(); }
  load() { this.loadCalls++; }
}
const results = [];
const step = (name, ok = true) => { results.push({ name, ok }); console.log((ok ? 'PASS ' : 'FAIL ') + name); };
async function main() {
  const html = fs.readFileSync(path.join(root, 'static/match.html'), 'utf8'); const el = {};
  for (const m of html.matchAll(/id="([^"]+)"/g)) el[m[1]] = new Element();
  for (const id of ['setFilter', 'stateFilter', 'agreementFilter']) el[id].value = 'all';
  el.speedSelect.value = '1';
  let confirmAnswer = true;
  const document = { getElementById: id => { assert.ok(el[id], `missing id ${id}`); return el[id]; }, createElement: tag => new Element(tag) };
  const window = { location: { href: base + '/match' }, history: { replaceState: (_a, _b, url) => { window.location.href = base + url; } }, confirm: () => confirmAnswer };
  const context = vm.createContext({ document, window, fetch: (uri, opts) => fetch(base + uri, opts), URL, console });
  vm.runInContext(fs.readFileSync(path.join(root, 'static/match.js'), 'utf8'), context);
  const app = window.TennisMatchApp; assert.equal(await app.ready, true);
  const set = async (id, value, ev = 'change') => { el[id].value = value; await el[id].trigger(ev); };
  const check = async on => { for (const id of ['checkServer', 'checkShots', 'checkWinner', 'checkFinish', 'checkCommentary']) { el[id].checked = on; await el[id].trigger('change'); } };

  // 1) 목록: 자동 확정 80개 + 검수 필요 4개 별도, 첫 포인트 선택, 입력란 비어 있음(AI 값 자동 반영 없음)
  assert.equal(el.pointList.children.length, 80); assert.equal(el.reviewList.children.length, 4); assert.equal(el.reviewCount.textContent, '4');
  assert.equal(app.snapshot().selected, 'ZA_S1_P03'); assert.equal(el.matchProgressText.textContent, '0 / 80');
  assert.equal(el.evServer.value, ''); assert.equal(el.evWinner.value, ''); assert.equal(el.evFinish.value, '');
  assert.equal(el.completeButton.disabled, true); assert.equal(el.unconfirmedNotice.hidden, false);
  step('목록 80개 + 검수 필요 4개 분리, 입력란은 AI 값 없이 비어 있음');

  // 2) AI 예측·점수판 보조 판정 표시
  assert.equal(el.aiRows.children.length, 4); assert.ok(el.aiLastShot.textContent.includes('신뢰도 낮음'));
  assert.ok(el.sbNote.textContent.includes('보조 근거')); assert.ok(el.agreementBadge.textContent.length > 0);
  step('AI 예측(미검증) 표와 점수판 보조 판정 표시');

  // 3) 구간 재생: 원본 세트 영상 + 시작 시각, 포인트 끝에서 자동 정지, 종료 후 장면, 속도
  assert.ok(el.matchVideo.src.startsWith('/match-video/set_01#t=')); assert.equal(el.matchVideo.loadCalls, 1);
  const d0 = await (await fetch(base + '/api/match/points/ZA_S1_P03')).json();
  await el.matchVideo.trigger('loadedmetadata'); assert.ok(Math.abs(el.matchVideo.currentTime - d0.start_seconds) < 0.01);
  await set('speedSelect', '0.5'); app.playPoint(); assert.equal(el.matchVideo.playbackRate, 0.5); assert.equal(el.matchVideo.paused, false);
  assert.equal(app.snapshot().stopAt, d0.end_seconds);
  el.matchVideo.currentTime = d0.end_seconds + 0.05; await el.matchVideo.trigger('timeupdate'); assert.equal(el.matchVideo.paused, true);
  app.playWithPost(); assert.equal(app.snapshot().stopAt, d0.post_end_seconds);
  el.matchVideo.currentTime = d0.end_seconds + 0.5; await el.matchVideo.trigger('timeupdate'); assert.equal(el.matchVideo.paused, false);
  assert.ok(el.segmentClock.textContent.startsWith('종료 후 장면'));
  el.loopCheck.checked = true; el.matchVideo.currentTime = d0.post_end_seconds + 0.1; await el.matchVideo.trigger('timeupdate');
  assert.equal(el.matchVideo.currentTime, d0.start_seconds); el.loopCheck.checked = false;
  app.replayEnd(); assert.ok(Math.abs(el.matchVideo.currentTime - (d0.end_seconds - 3)) < 0.01);
  step('구간 재생: 시작 위치 이동, 끝 자동 정지, 종료 후 장면, 반복, 속도');

  // 4) 같은 세트 다음 포인트: 영상 다시 불러오지 않고 위치만 이동 / 다른 세트는 새로 불러옴
  await app.step(1); assert.equal(app.snapshot().selected, 'ZA_S1_P04'); assert.equal(el.matchVideo.loadCalls, 1);
  const d1 = await (await fetch(base + '/api/match/points/ZA_S1_P04')).json(); assert.ok(Math.abs(el.matchVideo.currentTime - d1.start_seconds) < 0.01);
  await app.loadPoint('ZA_S2_P05'); assert.ok(el.matchVideo.src.startsWith('/match-video/set_02#t=')); assert.equal(el.matchVideo.loadCalls, 2);
  step('같은 세트는 위치만 이동, 다른 세트는 원본 영상 교체');

  // 5) 검수 필요 구간: 재생은 되지만 입력 불가
  await app.loadPoint('ZA_S1_P02'); assert.equal(app.snapshot().editable, false); assert.equal(el.segmentNotice.hidden, false);
  assert.equal(el.evServer.disabled, true); assert.equal(el.saveButton.hidden, true); assert.equal(el.useAiButton.disabled, true);
  app.playPoint(); assert.equal(el.matchVideo.paused, false);
  step('검수 필요 구간은 재생만 가능, 입력·저장 버튼 없음');

  // 6) AI 예측 넣기(확인 창) → 입력란 채움 + 사용 기록, 저장 → 재로딩
  const pid = 'ZA_S1_P10'; await app.loadPoint(pid); const det = await (await fetch(base + '/api/match/points/' + pid)).json();
  app.useAi(); assert.equal(el.evServer.value, det.ai.variable.prediction.server); assert.equal(app.snapshot().aiUsed, true); assert.equal(el.aiUsedNotice.hidden, false);
  const sbw = det.scoreboard.winner_side; const other = sbw === '위쪽' ? '아래쪽' : '위쪽';
  await set('evServer', other); await set('evWinner', other); await set('evFinish', '위너');
  app.addShot(); app.addShot(); app.rows()[1].input.value = '백핸드 리턴'; app.addShot(); app.rows()[2].input.value = '포핸드 스트로크 위너'; app.fillCount();
  assert.ok(el.lastShotSummary.textContent.includes(`${other} 포핸드 스트로크 위너`));
  assert.equal(el.scoreboardNotice.hidden, false);   // 점수판 판정과 다른 득점 선수 경고
  await app.checkEvents(); assert.equal(app.snapshot().preview.valid, true);
  assert.equal(await app.saveProgress(), true); assert.equal(el.saveStatus.textContent.includes('아직 검수 완료 아님'), true);
  const saved = await (await fetch(base + '/api/match/points/' + pid)).json();
  assert.equal(saved.state, 'in_progress'); assert.equal(saved.ai_reference_used, true); assert.equal(saved.events.shots.length, 3);
  await app.loadPoint('ZA_S1_P03'); await app.loadPoint(pid);
  assert.equal(el.evWinner.value, other); assert.equal(app.rows().length, 3); assert.equal(app.rows()[2].input.value, '포핸드 스트로크 위너');
  step('AI 참고값 넣기 기록 · 저장 · 재로딩 후 같은 값');

  // 7) 완료 조건: 초안 넣고 수정, 체크리스트, 검수자, 점수판과 다르면 의견 필수
  await app.checkEvents(); app.useDraft(); assert.ok(el.commentaryInput.value.includes('위너'));
  await set('commentaryInput', el.commentaryInput.value + ' 관중이 환호합니다.', 'input'); await set('reviewerInput', '검수자', 'input'); await check(true);
  assert.ok(el.blockers.textContent.includes('검수 의견')); assert.equal(el.completeButton.disabled, true);
  await set('reviewComment', '영상 9초 지점 위너 확인. 점수판 화면 위치 대응이 서브 예측에 의존해 다름.', 'input');
  assert.equal(el.completeButton.disabled, false); assert.equal(await app.completeReview(), true);
  assert.equal(app.snapshot().state, 'completed'); assert.equal(el.evServer.disabled, true); assert.equal(el.reopenButton.hidden, false);
  assert.equal(el.matchProgressText.textContent, '1 / 80');
  step('초안 수정 입력 · 점수판 불일치 의견 요구 · 검수 완료');

  // 8) 내보내기: 새 버전 폴더, 검수 완료 1개만 포함, 버전 목록 갱신
  const ex = await app.exportData(); assert.ok(ex.export_name.startsWith('gold-match-zverev-alcaraz-'));
  assert.equal(ex.counts.eligible_for_training_evaluation, 1); assert.equal(el.exportLinks.hidden, false); assert.equal(el.exportLinks.children.length, 5);
  const ex2 = await app.exportData(); assert.notEqual(ex2.export_name, ex.export_name); assert.equal(el.exportHistory.children.length, 2);
  step('버전별 내보내기(검수 완료만 포함) · 이전 버전 목록');

  // 9) 검수 완료 취소
  assert.equal(await app.reopenReview(), true); assert.equal(app.snapshot().state, 'in_progress'); assert.equal(el.evServer.disabled, false);
  step('검수 완료 취소 후 다시 수정 가능');
  fs.writeFileSync(path.join(root, 'artifacts/ui_match_test_results.json'), JSON.stringify({ success: true, tool: 'Existing VSCode Node + VM DOM test double + actual HTTP API (temporary state)', base, results }, null, 2));
}
main().catch(error => { console.error(error); process.exit(1); });
