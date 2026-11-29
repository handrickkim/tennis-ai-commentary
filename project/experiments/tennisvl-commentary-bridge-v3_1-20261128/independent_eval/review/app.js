// 8776 app.js 와 같은 구조(서버 상태 → 카드 렌더 → 저장 POST). 평가자별 순서·A/B 는 서버(manifest 고정)가 정함. 버전 정체는 받지 않음.
// 수정 1(2026-11-28, 승인된 UI 버그 수정 — 평가 설계 불변): 저장 처리기를 목록(#list)에 한 번만 등록(이벤트 위임), 저장 중 버튼 비활성화·중복 POST 차단,
// 실패 시 버튼 복구(같은 내용 재시도 가능), 저장 후 카드 전체 재렌더링·<video> 재생성 없음(상태 글자만 갱신, 2단계 칸은 1단계 최초 저장 때 한 번만 추가),
// 새로고침 시 첫 미완료 문항으로 이동. 문항·문장·순서·A/B·점수 기준·저장 형식은 그대로.
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const RID = (new URLSearchParams(location.search)).get('rater') || '';
const Q = s => `?rater=${encodeURIComponent(RID)}`;
const SC = ['1','2','3','4','5'], F3 = ['맞음','틀림','확인 불가'], YN = ['있음','없음'];
const S1 = s => [[`${s}_natural`,'자연스러움 (1–5)',SC],[`${s}_broadcast`,'테니스 중계 표현으로 적절한가 (1–5)',SC]];
const S2 = s => [[`${s}_winner`,'득점 선수',F3],[`${s}_server`,'서브 선수',F3],[`${s}_count`,'타구 수',F3],[`${s}_misleading`,'영상과 다르게 오해할 만한 표현',YN]];
let ST = null;
const radios = (k, o, cur) => o.map(v => `<label><input type="radio" name="${k}" value="${esc(v)}" ${cur===v?'checked':''}> ${esc(v)}</label>`).join('');
const stat = j => j ? `저장됨 v${j.version} (${esc(j.saved_at)})` : '미저장';
function prog(){ const n = st => ST.items.filter(i => ST.saved[`${i.id}|${st}`]).length;
  document.getElementById('prog').textContent = `평가자 ${ST.rater} · 1단계 ${n(1)} / ${ST.items.length} · 2단계 ${n(2)} / ${ST.items.length}`; }
const col = (it, s, qs, cur) => `<div class="cm"><h3>해설 ${s}</h3><div class="txt">${esc(it[s])}</div>${qs(s).map(([n,l,o]) => `<div class="q">${l}<br>${radios(n,o,cur[n])}</div>`).join('')}</div>`;
function stage2(it){
  const b = ST.saved[`${it.id}|2`];
  return `<details class="vid" ${b?'':'open'}><summary>2단계 — 영상 보고 사실 확인</summary><video controls preload="none" src="/video/${it.id}${Q()}"></video>
     <form class="f2" data-id="${it.id}"><div class="pair">${col(it,'A',S2,b||{})}${col(it,'B',S2,b||{})}</div>
     <fieldset><legend>메모(선택)</legend><textarea name="memo">${esc((b||{}).memo||'')}</textarea></fieldset>
     <button type="submit" class="primary">2단계 저장</button><span class="status ${b?'saved':''}">${stat(b)}</span></form></details>`;
}
function card(it, k){
  const a = ST.saved[`${it.id}|1`] || {};
  return `<section class="card" id="${it.id}"><h2>${k+1}. ${it.id}</h2>
   <form class="f1" data-id="${it.id}"><div class="pair">${col(it,'A',S1,a)}${col(it,'B',S1,a)}</div>
   <fieldset><legend>문장으로서 더 나은 쪽</legend>${radios('preference',['A','B','동률'],a.preference)}</fieldset>
   <button type="submit" class="primary">1단계 저장</button><span class="status ${a.version?'saved':''}">${stat(a.version?a:null)}</span></form>
   <div class="s2">${a.version ? stage2(it) : `<p class="mu s2hint">1단계를 저장하면 영상과 2단계가 열립니다.</p>`}</div></section>`;
}
async function onSubmit(e){
  const f = e.target; if (!f.matches('form.f1, form.f2')) return;
  e.preventDefault();
  if (f.dataset.busy === '1') return;                       // 저장 중이면 추가 제출 무시
  const btn = f.querySelector('button[type=submit]'), st = f.querySelector('.status');
  const stage = f.classList.contains('f1') ? 1 : 2, d = {id: f.dataset.id, stage};
  f.querySelectorAll('input[type=radio]:checked').forEach(r => d[r.name] = r.value); const t = f.querySelector('textarea'); if (t) d.memo = t.value;
  f.dataset.busy = '1'; btn.disabled = true; st.textContent = '저장 중…'; st.className = 'status';
  try {
    const r = await fetch('/api/save' + Q(), {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(d)});
    let j = {}; try { j = await r.json(); } catch (_) {}
    if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
    ST.saved[`${d.id}|${stage}`] = j.saved; st.textContent = stat(j.saved); st.className = 'status saved';
    if (stage === 1) {                                       // 2단계 칸은 처음 한 번만 추가(이미 있으면 그대로 → <video> 재생성 없음)
      const box = document.querySelector(`#${d.id} .s2`);
      if (box && !box.querySelector('form.f2')) box.innerHTML = stage2(ST.items.find(x => x.id === d.id));
    }
    prog();
  } catch (err) {
    st.textContent = '저장 실패: ' + err.message + ' — 다시 저장을 눌러 주세요'; st.className = 'status';
  } finally { f.dataset.busy = ''; btn.disabled = false; }
}
function firstIncomplete(){ return ST.items.find(i => !ST.saved[`${i.id}|1`] || !ST.saved[`${i.id}|2`]); }
async function main(){
  const r = await fetch('/api/state' + Q(), {cache:'no-store'}); ST = await r.json();
  if (!r.ok) { document.getElementById('prog').textContent = ST.error; return; }
  if (!ST.consented) { document.getElementById('consent').innerHTML = `<section class="card"><label><input type="checkbox" id="ai"> AI 도구의 점수 추천·메모 도움 없이 혼자 평가하겠습니다.</label> <button class="primary" id="cb">평가 시작</button> <span class="status" id="cs"></span></section>`;
    document.getElementById('cb').onclick = async () => { const x = await fetch('/api/consent' + Q(), {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({no_ai: document.getElementById('ai').checked})});
      if (!x.ok) { document.getElementById('cs').textContent = (await x.json()).error; return; } location.reload(); }; prog(); return; }
  prog(); const list = document.getElementById('list');
  list.innerHTML = ST.items.map(card).join('');
  list.addEventListener('submit', onSubmit);                 // 처리기 1개(이벤트 위임) — 저장 횟수와 무관하게 늘지 않음
  const nx = firstIncomplete();
  if (nx) { const p = document.getElementById('prog'); p.insertAdjacentHTML('beforeend', ` · <a href="#${nx.id}" id="resume">첫 미완료 문항(${ST.items.indexOf(nx)+1}번)으로 이동</a>`);
    if (Object.keys(ST.saved).length) document.getElementById(nx.id).scrollIntoView(); }
}
main();
