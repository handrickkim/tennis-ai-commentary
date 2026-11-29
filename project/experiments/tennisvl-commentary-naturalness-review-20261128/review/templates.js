const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const radios = (k, opts, cur) => opts.map(v => `<label><input type="radio" name="${k}" value="${esc(v)}" ${cur===v?'checked':''}> ${esc(v)}</label>`).join('');
const status = j => j && j.version ? `저장됨 v${j.version} (${esc(j.saved_at)})` : '미저장';
let S = {templates:[], ratings:{}};
const prog = () => document.getElementById('prog').textContent = `저장 ${Object.keys(S.ratings).length} / ${S.templates.length}`;
function card(t){
  const j = S.ratings[t.id] || {};
  return `<section class="card"><h2>${t.id} <span class="mu">${esc(t.situation)} · 검증 사용 ${t.used}회</span></h2>
   <div class="tp">${esc(t.template)}</div><div class="ex">${esc(t.example)}</div>
   <form class="audit" data-id="${t.id}"><fieldset><legend>자연스러움 (1 어색함 – 5 매우 자연스러움)</legend>${radios('natural',['1','2','3','4','5'],j.natural)}</fieldset>
   <fieldset><legend>방송 중계에 사용 가능</legend>${radios('broadcast_ok',['Y','N'],j.broadcast_ok)}</fieldset>
   <fieldset><legend>어색한 부분(선택)</legend><textarea name="awkward">${esc(j.awkward||'')}</textarea></fieldset>
   <div><button type="submit" class="primary">저장</button><span class="status ${j.version?'saved':''}">${status(j)}</span></div></form></section>`;
}
async function main(){
  const r = await fetch('/api/templates', {cache:'no-store'}); const j = await r.json();
  if (!r.ok) { document.getElementById('list').innerHTML = `<section class="card"><p>${esc(j.error)}</p><p><a href="index.html">해설 40쌍 평가로 이동</a></p></section>`; return; }
  S = j; prog(); document.getElementById('list').innerHTML = S.templates.map(card).join('');
  document.querySelectorAll('form.audit').forEach(f => { const id = f.dataset.id, st = f.querySelector('.status');
    f.addEventListener('submit', async e => { e.preventDefault();
      const d = {id, natural:(f.querySelector('input[name=natural]:checked')||{}).value, broadcast_ok:(f.querySelector('input[name=broadcast_ok]:checked')||{}).value, awkward:f.querySelector('textarea').value};
      const r = await fetch('/api/save_template', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(d)}); const j = await r.json();
      if (!r.ok) { st.textContent = '저장 실패: ' + j.error; st.className = 'status'; return; }
      S.ratings[id] = j.saved; st.textContent = status(j.saved); st.className = 'status saved'; prog(); }); });
}
main();
