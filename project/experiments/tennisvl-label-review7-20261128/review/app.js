// 8774 검수 페이지(app.js)와 같은 구조 — 입력 항목과 공개 정보만 다름
const F = [['winner','득점자',['서버','리시버','판단 불가']],
  ['decidable_from_video','영상만으로 득점자를 판단할 수 있는가',['가능','불가능','불확실']],
  ['serve_order_visible','서브 순서(첫/두 번째)를 영상만으로 확인할 수 있는가',['영상만으로 확인 가능','영상만으로 확인 불가','이 포인트 판정과 무관']],
  ['serve_number_seen','영상에서 본 서브',['첫 서브','두 번째 서브','알 수 없음']]];
const T = [['visual_evidence','득점자를 판단한 시각적 근거(득점자를 정했다면 필수)'],['uncertainty','불확실성 메모(판단 불가·불확실이면 필수)']];
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let S = {judgments:{}, revealed:[], n:0};
const prog = () => document.getElementById('prog').textContent = `저장 ${Object.keys(S.judgments).length} / ${S.n}`;
const status = j => j.no ? `저장됨 v${j.version} (${esc(j.saved_at)})${j.saved_after_reveal ? ' · 공개 후 수정' : ''}` : '미저장';
function card(no){
  const j = S.judgments[no] || {};
  const fs = F.map(([k,l,o]) => `<fieldset><legend>${l}</legend>${o.map(v => `<label><input type="radio" name="${k}" value="${esc(v)}" ${j[k]===v?'checked':''}> ${esc(v)}</label>`).join('')}</fieldset>`).join('');
  const ts = T.map(([k,l]) => `<fieldset><legend>${l}</legend><textarea name="${k}">${esc(j[k]||'')}</textarea></fieldset>`).join('');
  return `<section class="card" id="c${no}"><h2>#${no}${no===8?' <span class="tag unk">추가 검토 대상</span>':''}</h2><div class="row"><video controls preload="metadata" src="/video/${no}"></video>
  <form class="audit" data-no="${no}">${fs}${ts}<div><button type="submit" class="primary">판정 저장</button><button type="button" class="rv" ${j.no?'':'disabled'}>저장 후 정보 보기</button>
  <span class="status ${j.no?'saved':''}">${status(j)}</span></div></form></div><div class="reveal" hidden></div></section>`;
}
const role = r => r==='server'?'서버':r==='returner'?'리시버':esc(r);
function reveal(a){
  const rl = a.rally.map(s => `<tr><td>${s.k}</td><td>${s.t}</td><td>${esc(s.hitter)} (${s.side})</td><td>${esc(s.type)}</td><td>${esc(s.wing)}</td><td><b>${esc(s.outcome)}</b></td><td>${esc(JSON.stringify(s.bounce_xy))}</td></tr>`).join('');
  const p = a.prev_clip_annotation, sc = a.serve_context;
  return `<p class="mu">${esc(a.group)}</p><table class="kv"><tr><th>클립</th><td>${esc(a.clip_id)} · turn ${a.turn}</td></tr>
  <tr><th>서버 / 리시버</th><td>${esc(a.server)} (${a.server_side}) / ${esc(a.returner)}</td></tr>
  <tr><th>기존 라벨</th><td><b>${role(a.label_winner_role)}</b> 득점 · ${esc(JSON.stringify(a.label_5fields))}</td></tr>
  <tr><th>r1 epoch2 예측</th><td><b>${role(a.r1_pred_role)}</b> 득점 · ${esc(JSON.stringify(a.r1_pred))}</td></tr>
  <tr><th>점수 변화(C)</th><td><b>${role(a.C_score)}</b> (${esc(a.C_status)}) · 점수 상황 ${esc(a.score_situation)} · AD→듀스 모순 ${esc(a.AD_to_deuce_contradiction)}</td></tr>
  <tr><th>포인트 전 / 다음 클립 점수</th><td>${esc(JSON.stringify(a.score_before))}<br>${esc(JSON.stringify(a.score_next_turn))}</td></tr>
  <tr><th>서브 맥락(주석)</th><td>${esc(sc.context)} · 주석 서브 ${esc(sc.serve_type)} · 이전 클립 첫 서브 폴트 ${esc(sc.prev_is_first_serve_fault)} · 간격 ${esc(sc.gap_s)}s</td></tr>
  <tr><th>이전 클립</th><td>${p?`${esc(p.clip_id)} · ${esc(JSON.stringify(p.rally))} · ${esc(p.point_outcome)}<br><span class="mu">${esc(p.commentary_en)}</span>`:'없음'}
  ${a.prev_clip_video_local?`<br><video controls preload="none" src="/prevvideo/${a.no}" style="width:360px"></video>`:'<br><span class="mu">이전 클립 영상은 로컬에 없음</span>'}</td></tr></table>
  <table class="rl"><tr><th>#</th><th>시각(s)</th><th>타구 선수(위치)</th><th>type</th><th>wing</th><th>shot_outcome</th><th>bounce_xy(m)</th></tr>${rl}</table>
  <details open><summary>원본 영어 해설(주석 텍스트)</summary><p>${esc(a.commentary_en)}</p></details><p class="mu">r1 원문 출력: ${esc(a.r1_raw_output)}</p>`;
}
async function main(){
  S = await (await fetch('/api/state', {cache:'no-store'})).json(); prog();
  document.getElementById('list').innerHTML = Array.from({length:S.n}, (_, i) => card(i+1)).join('');
  document.querySelectorAll('form.audit').forEach(f => {
    const no = +f.dataset.no, st = f.querySelector('.status'), rb = f.querySelector('.rv'), box = f.closest('.card').querySelector('.reveal');
    f.addEventListener('submit', async e => { e.preventDefault(); const d = {no};
      for (const [k] of F) d[k] = (f.querySelector(`input[name=${k}]:checked`)||{}).value; for (const [k] of T) d[k] = f.querySelector(`textarea[name=${k}]`).value;
      const r = await fetch('/api/save', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(d)}); const j = await r.json();
      if (!r.ok) { st.textContent = '저장 실패: ' + j.error; st.className = 'status'; return; }
      S.judgments[no] = j; st.textContent = status(j); st.className = 'status saved'; rb.disabled = false; prog(); });
    rb.addEventListener('click', async () => { const r = await fetch('/api/reveal/' + no); const j = await r.json();
      if (!r.ok) { st.textContent = j.error; return; } box.innerHTML = reveal(j); box.hidden = false; });
  });
}
main();
