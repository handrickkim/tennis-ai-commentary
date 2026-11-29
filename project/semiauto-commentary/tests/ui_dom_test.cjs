/* Existing VSCode Node runs application code against a DOM test double and the real HTTP API.
   This verifies interactions and policies, not browser layout or native media rendering. */
'use strict';
const fs = require('fs'); const vm = require('vm'); const path = require('path'); const assert = require('assert/strict');
const root = path.resolve(__dirname, '..'); const base = process.argv[2] || 'http://127.0.0.1:8765';
class Element {
  constructor(tag = 'div') { this.tagName=tag; this.children=[]; this.listeners={}; this.attributes={}; this.dataset={}; this.value=''; this.textContent=''; this.hidden=false; this.disabled=false; this.className=''; this.src=''; this.checked=false; this.duration=12.3; this.loadCalls=0; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children=[...nodes]; }
  setAttribute(k,v) { this.attributes[k]=String(v); }
  getAttribute(k) { return this.attributes[k]; }
  removeAttribute(k) { delete this.attributes[k]; }
  addEventListener(k,v) { (this.listeners[k] ||= []).push(v); }
  async trigger(k) { await Promise.all((this.listeners[k] || []).map(f=>f({target:this}))); }
  pause() { this.paused=true; }
  load() { this.loadCalls++; }
  focus() { this.focused=true; }
  select() { this.selected=true; }
}
async function main() {
 const html=fs.readFileSync(path.join(root,'static/index.html'),'utf8'); const elements={};
 for (const match of html.matchAll(/id="([^"]+)"/g)) elements[match[1]]=new Element();
 elements.reviewFilter.value='all';
 let copied=''; let delayRace=false; let confirmAnswer=true; let confirmCalls=0;
 const document={getElementById:id=>{assert.ok(elements[id],`missing id ${id}`);return elements[id];},createElement:tag=>new Element(tag),execCommand:name=>name==='copy'};
 const window={location:{href:base+'/'},history:{replaceState:(_a,_b,url)=>{window.location.href=base+url;}},navigator:{clipboard:{writeText:async text=>{copied=text;}}},confirm:()=>{confirmCalls++;return confirmAnswer;}};
 const wrappedFetch=async (...args)=>{
   const uri=args[0]; if (delayRace && uri.endsWith('/M03_P04')) await new Promise(r=>setTimeout(r,25));
   return fetch(base+uri,args[1]);
 };
 const context=vm.createContext({document,window,fetch:wrappedFetch,URL,console});
 vm.runInContext(fs.readFileSync(path.join(root,'static/app.js'),'utf8'),context);
 const app=window.TennisCommentaryApp; assert.equal(await app.ready,true);
 assert.equal(app.snapshot().selected,'M03_P04');assert.equal(elements.clipList.children.length,18);assert.equal(elements.datasetCounts.textContent,'검수 완료 11 · 미검수 7');
 assert.ok(elements.finalText.value.includes('3구째 포핸드 다운더라인 위너'));assert.equal(elements.draftNotice.hidden,true);
 const all=await (await fetch(base+'/api/clips')).json();
 for (const clip of all) {
   await app.loadPoint(clip.clip_id);assert.equal(app.snapshot().selected,clip.clip_id);assert.equal(app.snapshot().finalSource,'rule_template');
   assert.equal(elements.reviewBadge.textContent,clip.review_label);assert.equal(elements.draftNotice.hidden,clip.effective_reviewed);
   assert.equal(elements.matchVideo.src,'/video/'+clip.clip_id);
   await app.copyFinal();assert.equal(copied,(clip.effective_reviewed?'':'[미검수 초안] ')+elements.finalText.value);
   assert.equal(copied.startsWith('[미검수 초안]'),!clip.effective_reviewed);
   assert.equal(elements.reviewPanel.hidden,clip.commentary_reviewed);assert.equal(elements.reviewOriginalNote.hidden,!clip.commentary_reviewed);
 }
 await app.loadPoint('M04_P02');const original=elements.finalText.value;
 assert.ok(original.includes('아래쪽 선수의 포핸드 드롭샷과 양쪽 선수의 포핸드 발리'));
 assert.ok(original.includes('아래쪽 선수의 백핸드 슬라이스가 네트에 걸리면서 위쪽 선수가 득점'));
 assert.equal(elements.longBadge.hidden,false);assert.equal(elements.errorValue.textContent,'아래쪽 선수');assert.equal(elements.originalVideoLink.href,'/original/M04_P02');
 elements.qwenSelect.value='B_events_video';await elements.qwenSelect.trigger('change');
 assert.ok(elements.qwenText.textContent.includes('위쪽 선수의 포핸드 발리로 게임을 마무리'));
 assert.ok(elements.qwenWarning.textContent.includes('사실 불일치'));assert.equal(elements.finalText.value,original);
 const beforeLoads=elements.matchVideo.loadCalls;await app.regenerate();assert.equal(elements.finalText.value,original);assert.equal(elements.matchVideo.loadCalls,beforeLoads);
 await app.loadPoint('M04_P03');assert.ok(elements.finalText.value.includes('랠리 없이 더블폴트로 위쪽 선수가 득점'));assert.equal(elements.longBadge.hidden,true);assert.equal(elements.shotCountValue.textContent,'서브 2회 · 랠리 0구');
 await app.loadPoint('M01_P01');assert.equal(elements.draftNotice.hidden,false);assert.equal(elements.qwenEmpty.hidden,false);await app.copyFinal();assert.ok(copied.startsWith('[미검수 초안]'));assert.equal(elements.templateUseBadge.textContent,'미검수 초안');
 elements.reviewFilter.value='reviewed';await elements.reviewFilter.trigger('change');assert.equal(elements.clipList.children.length,11);
 elements.reviewFilter.value='draft';await elements.reviewFilter.trigger('change');assert.equal(elements.clipList.children.length,7);
 elements.reviewFilter.value='all';elements.searchInput.value='m03_p04';await elements.searchInput.trigger('input');assert.equal(elements.clipList.children.length,1);
 elements.searchInput.value='NO_SUCH_CLIP';await elements.searchInput.trigger('input');assert.equal(elements.clipList.children.length,0);assert.equal(elements.listEmpty.hidden,false);
 elements.searchInput.value='';await elements.searchInput.trigger('input');assert.equal(elements.clipList.children.length,18);
 delayRace=true;await Promise.all([app.loadPoint('M03_P04'),app.loadPoint('M04_P03')]);assert.equal(app.snapshot().selected,'M04_P03');
 elements.matchVideo.duration=7.9;await elements.matchVideo.trigger('loadedmetadata');assert.ok(elements.videoStatus.textContent.includes('7.9초'));
 await elements.matchVideo.trigger('error');assert.ok(elements.videoStatus.textContent.includes('문제가'));
 await app.loadPoint('M03_P04');
 // ---- 해설 수정·저장·복원 ----
 await app.loadPoint('M01_P01');const template=elements.finalText.value;
 elements.finalText.value='   ';await elements.finalText.trigger('input');await app.saveEdit();assert.ok(elements.copyStatus.textContent.includes('공백'));
 elements.finalText.value='DOM 테스트 수정 해설';await elements.finalText.trigger('input');assert.equal(app.snapshot().dirty,true);assert.equal(elements.dirtyNotice.hidden,false);
 assert.equal(elements.completeReviewButton.disabled,true);
 confirmAnswer=false;assert.equal(await app.loadPoint('M03_P04'),false);assert.equal(app.snapshot().selected,'M01_P01');assert.equal(elements.finalText.value,'DOM 테스트 수정 해설');confirmAnswer=true;
 await app.saveEdit();assert.equal(app.snapshot().dirty,false);assert.equal(elements.commentarySourceBadge.textContent,'사용자 수정본 (저장됨)');assert.equal(elements.editBadge.hidden,false);assert.equal(app.snapshot().finalSource,'user_edit');
 await app.loadPoint('M01_P02');assert.equal(elements.finalText.value.includes('DOM 테스트'),false);
 await app.loadPoint('M01_P01');assert.equal(elements.finalText.value,'DOM 테스트 수정 해설');
 await app.copyFinal();assert.equal(copied,'[미검수 초안] DOM 테스트 수정 해설');
 // ---- 검수 체크리스트 ----
 const boxes=['checkServer','checkShots','checkWinner','checkFinish','checkCommentary'];
 for (const id of boxes.slice(0,4)) {elements[id].checked=true;await elements[id].trigger('change');}
 elements.reviewerInput.value='DOM 검수자';await elements.reviewerInput.trigger('input');assert.equal(elements.completeReviewButton.disabled,true);
 await app.completeReview();assert.notEqual(app.snapshot().reviewState,'completed');
 elements.checkCommentary.checked=true;await elements.checkCommentary.trigger('change');assert.equal(elements.completeReviewButton.disabled,false);
 // ---- 불일치 기록이 완료를 막음 (입력 중인 체크리스트는 유지) ----
 elements.issueField.value='point_winner';elements.issueProposed.value='아래쪽';elements.issueNote.value='DOM 테스트';await app.addIssue();
 assert.equal(elements.checkCommentary.checked,true);assert.equal(elements.completeReviewButton.disabled,true);assert.ok(elements.reviewBlockers.textContent.includes('불일치'));
 const issueId=(await (await fetch(base+'/api/clips/M01_P01')).json()).issues[0].id;
 await app.resolveIssue(issueId,'영상 재확인 결과 원본이 맞음');assert.equal(elements.completeReviewButton.disabled,false);
 await app.completeReview();assert.equal(app.snapshot().reviewState,'completed');assert.equal(elements.reviewBadge.textContent,'앱 검수 완료');
 assert.equal(elements.datasetCounts.textContent,'검수 완료 12 · 미검수 6');assert.equal(elements.reviewProgressText.textContent,'1 / 7');assert.equal(elements.draftNotice.hidden,true);
 await app.copyFinal();assert.equal(copied,'DOM 테스트 수정 해설');
 // ---- 해설 수정과 검수 상태 독립 ----
 confirmCalls=0;await app.resetEdit();assert.equal(confirmCalls,1);assert.equal(elements.finalText.value,template);assert.equal(app.snapshot().reviewState,'completed');assert.equal(elements.reviewCommentaryWarning.hidden,false);
 await app.reopenReview();assert.equal(app.snapshot().reviewState,'in_progress');assert.equal(elements.datasetCounts.textContent,'검수 완료 11 · 미검수 7');
 // ---- 내보내기 ----
 const exported=await app.exportData();assert.ok(exported.export_name.startsWith('gold-reviewed-'));assert.equal(elements.exportLinks.children.length,4);assert.equal(elements.exportLinks.hidden,false);
 // ---- 승인된 이벤트 수정 (M01_P05) ----
 await app.loadPoint('M01_P05');
 elements.issueField.value='shot_sequence';elements.issueProposed.value='백핸드 크로스 패싱샷 위너';elements.issueNote.value='0:04';await app.addIssue();
 const fixId=(await (await fetch(base+'/api/clips/M01_P05')).json()).issues.find(i=>i.status==='open').id;
 app.openEditor(fixId);assert.equal(elements.eventEditor.hidden,false);const rows=app.editorRows();assert.equal(rows.length,4);assert.equal(elements.applyEventsButton.disabled,true);
 rows[3].player.value='위쪽';await rows[3].player.trigger('change');const bad=await app.previewEvents();
 assert.equal(bad.valid,false);assert.equal(elements.eventProblems.hidden,false);assert.equal(elements.applyEventsButton.disabled,true);
 rows[3].player.value='아래쪽';rows[3].input.value='백핸드 크로스 패싱샷 위너';await rows[3].input.trigger('input');
 const good=await app.previewEvents();assert.equal(good.valid,true);assert.ok(elements.templateAfterText.textContent.includes('4구째 백핸드 크로스 패싱샷 위너'));
 assert.ok(elements.eventDiffList.children.length===1);
 elements.approverInput.value='DOM 승인자';await elements.approverInput.trigger('input');elements.approvalNote.value='0:04 재확인';await elements.approvalNote.trigger('input');
 assert.equal(elements.applyEventsButton.disabled,true);
 elements.approvalCheck.checked=true;await elements.approvalCheck.trigger('change');assert.equal(elements.applyEventsButton.disabled,false);
 rows[2].input.value='포핸드';await rows[2].input.trigger('input');assert.equal(elements.applyEventsButton.disabled,true);
 rows[2].input.value='포핸드 스트로크';await rows[2].input.trigger('input');assert.equal(elements.applyEventsButton.disabled,false);
 assert.equal(await app.applyEvents(),true);assert.equal(elements.eventEditor.hidden,true);
 assert.equal(elements.overrideBadge.hidden,false);assert.equal(elements.overrideBadge.textContent,'이벤트 수정 적용 r1');assert.equal(elements.overrideDiff.hidden,false);
 assert.equal(elements.shotRows.children[3].className,'changed');assert.ok(elements.finalText.value.includes('패싱샷'));
 assert.ok((await (await fetch(base+'/api/clips/M01_P05')).json()).issues.every(i=>i.status!=='open'));
 await app.loadPoint('M03_P04');assert.equal(elements.overrideBadge.hidden,true);
 const result={success:true,tool:'Existing VSCode Node + VM DOM test double + actual HTTP API',browser_visual_rendering_tested:false,checks:['initial18 list','all18 point selection and video URLs','review11/draft7 filter and badges','draft copy marker','Qwen condition switch cannot alter final','conflicting Qwen warning','regenerate preserves video player','double fault no rally','key dropshot/volley/net flow','search and empty state','late response selection race','clipboard call','video metadata/error UI handlers','commentary edit/save/restore/reset','blank edit rejected','unsaved-change confirm on point switch','checklist gating of completion','event issue blocks completion and keeps unsaved checklist','completed review independent of commentary edit','progress counts 11/7 -> 12/6','export links','event correction: contradiction blocks apply','event correction: preview before/after and regenerated template','event correction: approver+basis+explicit approval gate','event correction: stale preview disables apply','event correction: override badge/diff and issue resolved']};
 fs.writeFileSync(process.argv[3]||path.join(root,'artifacts/review_feature_ui_dom_test_results.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result,null,2));
}
main().catch(e=>{console.error(e);process.exitCode=1;});
