/* Existing VSCode Node runs application code against a DOM test double and the real HTTP API.
   This verifies interactions and policies, not browser layout or native media rendering. */
'use strict';
const fs = require('fs'); const vm = require('vm'); const path = require('path'); const assert = require('assert/strict');
const root = path.resolve(__dirname, '..'); const base = process.argv[2] || 'http://127.0.0.1:8765';
class Element {
  constructor(tag = 'div') { this.tagName=tag; this.children=[]; this.listeners={}; this.attributes={}; this.dataset={}; this.value=''; this.textContent=''; this.hidden=false; this.disabled=false; this.className=''; this.src=''; this.duration=12.3; this.loadCalls=0; }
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
 let copied=''; let delayRace=false;
 const document={getElementById:id=>{assert.ok(elements[id],`missing id ${id}`);return elements[id];},createElement:tag=>new Element(tag),execCommand:name=>name==='copy'};
 const window={location:{href:base+'/'},history:{replaceState:(_a,_b,url)=>{window.location.href=base+url;}},navigator:{clipboard:{writeText:async text=>{copied=text;}}}};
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
   assert.equal(elements.reviewBadge.textContent,clip.review_label);assert.equal(elements.draftNotice.hidden,clip.commentary_reviewed);
   assert.equal(elements.matchVideo.src,'/video/'+clip.clip_id);
   await app.copyFinal();assert.equal(copied,elements.finalText.value);
   assert.equal(copied.startsWith('[미검수 초안]'),!clip.commentary_reviewed);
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
 const result={success:true,tool:'Existing VSCode Node + VM DOM test double + actual HTTP API',browser_visual_rendering_tested:false,checks:['initial18 list','all18 point selection and video URLs','review11/draft7 filter and badges','draft copy marker','Qwen condition switch cannot alter final','conflicting Qwen warning','regenerate preserves video player','double fault no rally','key dropshot/volley/net flow','search and empty state','late response selection race','clipboard call','video metadata/error UI handlers']};
 fs.writeFileSync(path.join(root,'artifacts/ui_dom_test_results.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result,null,2));
}
main().catch(e=>{console.error(e);process.exitCode=1;});
