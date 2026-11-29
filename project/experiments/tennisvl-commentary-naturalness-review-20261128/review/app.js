// 8774/8775 검수 페이지(app.js)와 같은 구조: 서버 상태 읽기 → 카드 렌더 → 저장 POST → 상태 표시. 입력 항목·공개 조건만 다름.
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const SC = ['1','2','3','4','5'], YN = ['있음','없음'];
const Q = side => [[`${side}_natural`,'자연스러움 (1 어색함 – 5 매우 자연스러움)',SC],[`${side}_broadcast`,'테니스 중계 표현으로 적절한가 (1–5)',SC],
  [`${side}_name_repeat`,'불필요한 선수 이름 반복',YN],[`${side}_phrase_repeat`,'어색한 표현·문장 반복',YN]];
let S = {pairs:[], ratings:{}, complete:false, revealed:false};
const radios = (k, opts, cur) => opts.map(v => `<label><input type="radio" name="${k}" value="${esc(v)}" ${cur===v?'checked':''}> ${esc(v)}</label>`).join('');
const status = j => j && j.version ? `저장됨 v${j.version} (${esc(j.saved_at)})${j.saved_after_reveal?' · 공개 후 수정':''}` : '미저장';
function prog(){
  const n = Object.keys(S.ratings).length;
  document.getElementById('prog').textContent = `저장 ${n} / ${S.pairs.length}` + (S.revealed ? ' · 버전 공개됨' : S.complete ? ' · 모두 저장됨 — 아래에서 버전 공개 가능' : '');
  document.getElementById('tnote').textContent = S.complete ? '' : '(40쌍 모두 저장 후 열림 — v2 문장이 그대로 보여 블라인드가 깨지기 때문)';
}
function card(p){
  const j = S.ratings[p.id] || {};
  const side = s => `<div class="cm"><h3>해설 ${s}<span class="ver" data-side="${s}" hidden></span></h3><div class="txt">${esc(p[s])}</div>
    ${Q(s).map(([k,l,o]) => `<div class="q">${l}<br>${radios(k,o,j[k])}</div>`).join('')}</div>`;
  return `<section class="card" id="${p.id}"><h2>${p.id}</h2>
  <details class="vid"><summary class="mu">영상 보기(선택)</summary><video controls preload="none" src="/video/${p.id}"></video></details>
  <form class="audit" data-id="${p.id}"><div class="pair">${side('A')}${side('B')}</div>
  <fieldset><legend>어느 해설이 더 자연스러운가</legend>${radios('preference',['A','B','동률'],j.preference)}</fieldset>
  <fieldset><legend>메모(선택)</legend><textarea name="memo">${esc(j.memo||'')}</textarea></fieldset>
  <div><button type="submit" class="primary">평가 저장</button><span class="status ${j.version?'saved':''}">${status(j)}</span></div></form></section>`;
}
function showKey(key, sum){
  for (const [id, k] of Object.entries(key)) document.querySelectorAll(`#${id} .ver`).forEach(e => { e.textContent = k[e.dataset.side]; e.hidden = false; });
  const pv = sum.per_version, row = v => `<tr><th>${v}</th><td>${pv[v].mean_natural}</td><td>${pv[v].mean_broadcast}</td><td>${pv[v].name_repeat_있음}</td><td>${pv[v].phrase_repeat_있음}</td></tr>`;
  document.getElementById('done').innerHTML = `<section class="card"><h2>공개 결과 (평가자 1명 · 40쌍 기술 통계)</h2>
   <p>선호: v1 ${sum.preference.v1||0} · v2 ${sum.preference.v2||0} · 동률 ${sum.preference['동률']||0}</p>
   <table class="sum"><tr><th></th><th>자연스러움 평균</th><th>중계 표현 평균</th><th>이름 반복 '있음'</th><th>표현 반복 '있음'</th></tr>${row('v1')}${row('v2')}</table>
   <p class="mu">${esc(sum.note)} 공개 후에도 수정할 수 있지만 'saved_after_reveal' 로 표시됩니다.</p></section>`;
}
function doneBox(){
  if (S.revealed || !S.complete) return;
  document.getElementById('done').innerHTML = `<section class="card"><h2>40쌍 저장 완료</h2><p>저장한 평가를 다시 확인한 뒤 공개하세요. 공개 이후의 수정은 별도로 표시됩니다.</p>
   <button class="primary" id="rvb">A/B 버전 공개</button> <span class="status" id="rvs"></span></section>`;
  document.getElementById('rvb').onclick = async () => { const r = await fetch('/api/reveal'); const j = await r.json();
    if (!r.ok) { document.getElementById('rvs').textContent = j.error; return; } S.revealed = true; showKey(j.key, j.summary); prog(); };
}
async function main(){
  S = await (await fetch('/api/pairs', {cache:'no-store'})).json(); prog();
  document.getElementById('list').innerHTML = S.pairs.map(card).join('');
  if (S.revealed) showKey(S.key, S.summary); else doneBox();
  document.querySelectorAll('form.audit').forEach(f => {
    const id = f.dataset.id, st = f.querySelector('.status');
    f.addEventListener('submit', async e => { e.preventDefault(); const d = {id};
      for (const s of ['A','B']) for (const [k] of Q(s)) d[k] = (f.querySelector(`input[name=${k}]:checked`)||{}).value;
      d.preference = (f.querySelector('input[name=preference]:checked')||{}).value; d.memo = f.querySelector('textarea[name=memo]').value;
      const r = await fetch('/api/save_pair', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(d)}); const j = await r.json();
      if (!r.ok) { st.textContent = '저장 실패: ' + j.error; st.className = 'status'; return; }
      S.ratings[id] = j.saved; S.complete = j.complete; st.textContent = status(j.saved); st.className = 'status saved'; prog(); doneBox(); });
  });
}
main();
