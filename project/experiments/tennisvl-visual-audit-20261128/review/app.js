const F = [['winner','득점자',['서버','리시버','판단 불가']],
  ['decidable_from_video','영상만으로 득점자를 판단할 수 있는가',['가능','불가능','불확실']],
  ['last_shot_visible','마지막 타구가 영상에 보이는가',['보임','일부만 보임','안 보임']],
  ['landing_or_net_visible','공의 착지 또는 네트 접촉이 보이는가',['착지 보임','네트 접촉 보임','둘 다 안 보임','불확실']],
  ['point_end_included','실제 포인트 종료 장면이 포함되어 있는가',['포함','미포함','불확실']],
  ['technical_result','(선택) 마지막 타구 기술 판정 — 득점자와 별개',['winner','error','불확실','미기록']]];
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let S = {judgments:{}, revealed:[]};
async function state(){ S = await (await fetch('/api/state',{cache:'no-store'})).json(); }
function prog(){ const n = Object.keys(S.judgments).length; document.getElementById('prog').textContent = `저장 ${n} / 30`; }
function card(no){
  const j = S.judgments[no] || {}; const fs = F.map(([k,l,opts]) => `<fieldset><legend>${l}</legend>${opts.map(o =>
    `<label><input type="radio" name="${k}" value="${esc(o)}" ${(j[k] ?? (k==='technical_result'?'미기록':null))===o?'checked':''}> ${esc(o)}</label>`).join('')}</fieldset>`).join('');
  return `<section class="card" id="c${no}"><h2>#${no}</h2><div class="row"><video controls preload="metadata" src="/video/${no}"></video>
  <form class="audit" data-no="${no}">${fs}<fieldset><legend>판단 불가·불확실 이유(해당 시 필수)</legend><textarea name="reason">${esc(j.reason||'')}</textarea></fieldset>
  <div><button type="submit" class="primary">판정 저장</button><button type="button" class="rv" ${j.no?'':'disabled'}>저장 후 주석 보기</button>
  <span class="status ${j.no?'saved':''}">${j.no?`저장됨 v${j.version} (${esc(j.saved_at)})${j.saved_after_reveal?' · 주석 확인 후 수정':''}`:'미저장'}</span></div></form></div><div class="reveal" hidden></div></section>`;
}
function reveal(a){
  const rl = a.rally.map(s => `<tr><td>${s.k}</td><td>${s.t}</td><td>${esc(s.hitter)} (${s.side})</td><td>${esc(s.type)}</td><td>${esc(s.wing)}</td><td><b>${esc(s.outcome)}</b></td><td>${esc(JSON.stringify(s.bounce_xy))}</td></tr>`).join('');
  const role = r => r==='server'?'서버':r==='returner'?'리시버':'판단 불가';
  return `<table class="kv"><tr><th>클립</th><td>${esc(a.clip_id)} · turn ${a.turn}</td></tr><tr><th>서버 / 리시버</th><td>${esc(a.server)} (${a.server_side}) / ${esc(a.returner)}</td></tr>
  <tr><th>원본 라벨 5필드</th><td>${esc(JSON.stringify(a.label_5fields))}</td></tr><tr><th>A 랠리 규칙</th><td><b>${role(a.A_rule)}</b> 득점 (${esc(a.subtype)}; ${esc(a.point_outcome)})</td></tr>
  <tr><th>C 점수 전이</th><td><b>${role(a.C_score)}</b> 득점 (${esc(a.C_status)})</td></tr><tr><th>포인트 전 점수</th><td>${esc(JSON.stringify(a.score_before))}</td></tr>
  <tr><th>다음 turn 점수</th><td>${esc(JSON.stringify(a.score_next_turn))}</td></tr><tr><th>클립 / 마지막 타구</th><td>${a.clip_len_s}s / ${a.last_hit_s}s</td></tr></table>
  <table class="rl"><tr><th>#</th><th>시각(s)</th><th>타구 선수(위치)</th><th>type</th><th>wing</th><th>shot_outcome</th><th>bounce_xy(m)</th></tr>${rl}</table>
  <img src="/strip/${a.no}" alt="종료 구간 프레임 #${a.no}"><details><summary>원본 영어 해설</summary><p>${esc(a.commentary_en)}</p></details>`;
}
async function main(){
  await state(); prog(); document.getElementById('list').innerHTML = Array.from({length:S.n}, (_, i) => card(i+1)).join('');
  document.querySelectorAll('form.audit').forEach(f => {
    const no = +f.dataset.no, st = f.querySelector('.status'), rb = f.querySelector('.rv'), box = f.closest('.card').querySelector('.reveal');
    f.addEventListener('submit', async e => { e.preventDefault(); const d = {no}; for (const [k] of F) d[k] = (f.querySelector(`input[name=${k}]:checked`)||{}).value;
      d.reason = f.querySelector('textarea').value;
      const r = await fetch('/api/save', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(d)}); const j = await r.json();
      if (!r.ok) { st.textContent = '저장 실패: ' + j.error; st.className = 'status'; return; }
      S.judgments[no] = j; st.textContent = `저장됨 v${j.version} (${j.saved_at})${j.saved_after_reveal?' · 주석 확인 후 수정':''}`; st.className = 'status saved'; rb.disabled = false; prog(); });
    rb.addEventListener('click', async () => { const r = await fetch('/api/reveal/' + no); const j = await r.json();
      if (!r.ok) { st.textContent = j.error; return; } box.innerHTML = reveal(j); box.hidden = false; });
  });
}
main();
