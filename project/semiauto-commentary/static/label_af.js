(function () {
  'use strict';
  // 알카라스–프리츠 독립 평가 정답 라벨 화면. /api/af/* 만 사용한다. 모델 예측·자동 추정값은 서버가 보내지 않으며 이 화면도 다루지 않는다.
  const $ = id => document.getElementById(id);
  const SIDES = [['위쪽', '위쪽'], ['아래쪽', '아래쪽'], ['판단불가', '판단불가']];
  const GROUPS = {
    server: SIDES, point_winner: SIDES,
    finish_type: [['서브 에이스', '서브 에이스'], ['서비스 위너', '서비스 위너'], ['더블폴트', '더블폴트'], ['위너', '일반 위너'], ['아웃', '아웃'], ['네트 실수', '네트 실수'], ['판단불가', '판단불가']],
    certainty: [['확실', '확실'], ['불확실', '불확실'], ['판단불가', '판단불가']],
    out_display: [['yes', 'yes'], ['no', 'no'], ['unclear', 'unclear'], ['', '선택 안 함']],
    return_type: [['아웃', '아웃'], ['네트', '네트'], ['리턴 위너', '리턴 위너'], ['기타', '기타'], ['해당 없음', '해당 없음'], ['판단불가', '판단불가'], ['', '선택 안 함']],
    last_hitter: [['위쪽', '위쪽'], ['아래쪽', '아래쪽'], ['판단불가', '판단불가'], ['', '선택 안 함']],
    segment_issue: [['정상', '정상'], ['시작 누락', '시작 누락'], ['종료 누락', '종료 누락'], ['리플레이', '리플레이'], ['기타', '기타'], ['', '선택 안 함']],
  };
  const REQUIRED = ['server', 'point_winner', 'finish_type', 'certainty'];
  const SERVE_END = ['서브 에이스', '서비스 위너', '더블폴트'], RALLY_END = ['위너', '아웃', '네트 실수'];
  const STATE_LABEL = { not_started: '미검수', done: '완료(확실)', uncertain: '불확실', undecidable: '판단불가', stale: '재검수 필요', relabel: '재라벨 필요', retired: '대체됨' };
  const FILTERS = [['all', '전체'], ['not_started', '미검수'], ['uncertain', '불확실'], ['undecidable', '판단불가'], ['done', '완료'], ['review', '구간 검토 필요'], ['split', '분리 의심'], ['merge', '병합 의심'], ['relabel', '재검수 필요'], ['excluded', '제외'], ['retired', '대체됨(분리·병합 전)']];
  const state = { points: [], progress: null, detail: null, values: {}, baseline: '', filter: 'all', busy: false, buttons: {}, stopAt: null, edit: false };
  const ask = m => (typeof window.confirm === 'function' ? window.confirm(m) : true);
  const node = (tag, text, cls) => { const el = document.createElement(tag); if (text !== undefined) el.textContent = text; if (cls) el.className = cls; return el; };
  const clock = t => { if (!Number.isFinite(t)) return '-'; const m = Math.floor(t / 60); return `${m}:${(t - m * 60).toFixed(1).padStart(4, '0')}`; };
  const shortId = pid => pid.replace(/^AF2?_/, '');   // 목록 표시용(AF_S1_P001 / v2 AF2_S1_P001 → S1_P001)
  const phaseOf = f => SERVE_END.includes(f) ? '서브 종료' : (RALLY_END.includes(f) ? '랠리 종료' : '');

  async function getJSON(path) {
    const r = await fetch(path, { cache: 'no-store' }); const b = await r.json();
    if (!r.ok) throw new Error(b.error || `불러오기 오류 (${r.status})`); return b;
  }
  async function postJSON(path, payload) {
    const r = await fetch(path, { method: 'POST', cache: 'no-store', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    let b; try { b = await r.json(); } catch (e) { throw new Error(`저장 응답을 읽을 수 없습니다 (${r.status})`); }
    if (!r.ok) throw new Error(b.error || `저장 오류 (${r.status})`); return b;
  }

  // ---------------- 입력값
  function collect() {
    const v = {}; for (const k of Object.keys(GROUPS)) v[k] = state.values[k] || '';
    v.note = $('noteInput').value; v.reviewer = $('reviewerInput').value; return v;
  }
  const isDirty = () => !!state.detail && JSON.stringify(collect()) !== state.baseline;
  function missing(v) { return REQUIRED.filter(k => !v[k]).map(k => ({ server: '서브 선수', point_winner: '득점 선수', finish_type: '종료 방식', certainty: '정답 확실성' })[k]); }
  // 선택 버튼 = 라디오 그룹(role=radio, aria-checked). 그룹당 하나만 선택, 선택값은 state.values 에만 있고 화면은 renderGroups 로만 그린다
  function choose(key, value, focus) {
    state.values[key] = value; renderGroups(); onChange();
    if (focus) { const b = state.buttons[key].find(x => x.dataset.value === value); if (b && b.focus) b.focus(); }
  }
  function onRadioKey(key, e) {   // ←/→/↑/↓ 이웃 선택, Home/End 처음·끝, Space/Enter 현재 버튼 선택
    const list = state.buttons[key]; const i = list.indexOf(e.target); if (i < 0) return;
    const move = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    let j = null;
    if (move) j = (i + move + list.length) % list.length;
    else if (e.key === 'Home') j = 0;
    else if (e.key === 'End') j = list.length - 1;
    else if (e.key === ' ' || e.key === 'Enter') j = i;
    if (j === null) return;
    e.preventDefault(); if (e.stopPropagation) e.stopPropagation();
    choose(key, list[j].dataset.value, true);
  }
  function buildGroups() {
    for (const [key, opts] of Object.entries(GROUPS)) {
      state.buttons[key] = opts.map(([value, label]) => {
        const b = node('button', label, 'button secondary'); b.type = 'button'; b.dataset.value = value; b.dataset.group = key;
        b.setAttribute('role', 'radio'); b.setAttribute('aria-checked', 'false');
        b.addEventListener('click', () => choose(key, value, false));
        b.addEventListener('keydown', e => onRadioKey(key, e)); return b;
      });
      $('g_' + key).replaceChildren(...state.buttons[key]);
    }
  }
  function renderGroups() {
    for (const [key, list] of Object.entries(state.buttons)) {
      const cur = state.values[key] || ''; const hit = list.some(b => b.dataset.value === cur);
      list.forEach((b, i) => {
        const on = b.dataset.value === cur;
        b.setAttribute('aria-checked', String(on));
        b.setAttribute('tabindex', on || (!hit && i === 0) ? '0' : '-1');   // Tab 으로는 그룹당 한 번만 들어감(선택된 버튼 또는 첫 버튼)
      });
    }
    const ph = phaseOf(state.values.finish_type || '');
    $('phaseBadge').textContent = `상위 그룹(자동): ${ph || (state.values.finish_type === '판단불가' ? '판단불가' : '-')}`;
  }
  function onChange() {
    const d = isDirty();
    $('dirtyBadge').textContent = d ? '저장 안 됨' : '저장됨'; $('dirtyBadge').className = 'pill ' + (d ? 'draft' : 'neutral');
  }

  // ---------------- 목록·진행률
  function renderProgress() {
    const p = state.progress; if (!p) return;
    $('progressText').textContent = `${p.reviewed} / ${p.total}`;
    $('progressBar').max = Math.max(1, p.total); $('progressBar').value = p.reviewed;
    const sets = Object.entries(p.by_set).map(([k, b]) => `${k[1]}세트 ${b.reviewed}/${b.total}`).join(' · ');
    $('progressDetail').textContent = `확실 ${p.done} · 불확실 ${p.uncertain} · 판단불가 ${p.undecidable} · 미검수 ${p.not_started} · 재검수 ${p.stale + p.relabel}\n${sets} (목표 세트당 ${p.target_per_set})\n현재 포인트 ${p.total}개 · 구간 검토 필요 ${p.segment_review} (분리 의심 ${p.split_suspect} · 병합 의심 ${p.merge_suspect})\n제외 ${p.auto_excluded + p.manual_excluded}개 · 대체됨 ${p.retired}개(진행률 제외) · 구간 수정 r${p.segment_revision}`;
    $('labelsFile').textContent = p.labels_file;
  }
  function visible(p) {
    const q = $('searchInput').value.trim().toUpperCase().replace(/^AF2?_/, '');
    const num = (p.point_id.match(/_P(\d{3})/) || [])[1];
    if (q && !p.point_id.toUpperCase().includes(q) && !(/^\d+$/.test(q) && Number(num) === Number(q))) return false;
    const f = state.filter; const excl = p.confidence === 'excluded' || p.confidence === 'manual_excluded';
    if (f === 'retired') return p.state === 'retired';
    if (p.state === 'retired') return false;
    if (f === 'all') return true;
    if (f === 'review') return p.segment_status === 'review';
    if (f === 'split') return p.flags.includes('SPLIT') && p.segment_status === 'review';
    if (f === 'merge') return p.flags.includes('MERGE') && p.segment_status === 'review';
    if (f === 'relabel') return p.state === 'stale' || p.state === 'relabel';
    if (f === 'excluded') return excl;
    return p.state === f && !excl;
  }
  function renderList() {
    const nav = $('pointList'); const items = []; let lastSet = '';
    const shown = state.points.filter(visible);
    for (const p of shown) {
      if (p.set_key !== lastSet) { items.push(node('div', `${p.set_key[1]}세트`, 'af-sethead')); lastSet = p.set_key; }
      const b = node('button', undefined, 'af-item'); b.type = 'button';
      const conf = p.state === 'retired' ? '' : ({ excluded: ' · 자동 제외', manual_excluded: ' · 제외(사람)' }[p.confidence] || (p.segment_status === 'review' ? ' · 구간 검토' : '') || (p.confidence === 'manual' ? ' · 구간 확인' : ''));
      const icons = p.segment_status === 'review' ? (p.flags.includes('SPLIT') ? ' ✂' : '') + (p.flags.includes('MERGE') ? ' ⇄' : '') : '';
      b.append(node('span', `${shortId(p.point_id)} · ${clock(p.start_seconds)}${conf}${icons}`), node('span', STATE_LABEL[p.state], 'af-st st-' + p.state));
      if (state.detail && state.detail.point_id === p.point_id) b.setAttribute('aria-current', 'true');
      b.addEventListener('click', () => open(p.point_id)); items.push(b);
    }
    if (!shown.length) items.push(node('p', '조건에 맞는 포인트가 없습니다.', 'muted'));
    nav.replaceChildren(...items); $('countAll').textContent = String(state.points.filter(p => p.state !== 'retired').length);
  }
  function buildFilters() {
    $('filterGroup').replaceChildren(...FILTERS.map(([v, l]) => {
      const b = node('button', l, 'button secondary'); b.type = 'button'; b.setAttribute('aria-pressed', String(v === state.filter));
      b.addEventListener('click', () => { state.filter = v; buildFilters(); renderList(); }); return b;
    }));
  }

  // ---------------- 영상
  const V = () => $('afVideo');
  function seek(t, play) {
    const d = state.detail; if (!d) return; const v = V();
    // 보통 모드: 앞·뒤 구간 범위로 넘어가지 않는다(분리된 두 포인트가 서로 섞여 재생되지 않게). 구간 수정 모드: 원본 영상 전체 탐색
    const lo = state.edit ? 0 : Math.max(0, d.start_seconds - 3, d.neighbors.prev ? d.neighbors.prev.end_seconds : 0);
    const hi = state.edit ? (d.video_duration || v.duration || 1e9) : hardStop(d) + (d.neighbors.next ? 0 : 3);
    try { v.currentTime = Math.max(lo, Math.min(hi, t)); } catch (e) { /* 메타데이터 전 */ }
    if (play) { v.playbackRate = Number($('speedSelect').value) || 1; const p = v.play && v.play(); if (p && p.catch) p.catch(() => {}); }
    tick();
  }
  function hardStop(d) {   // 이 포인트 재생의 절대 끝: 종료 후 장면 끝, 다음 구간 시작을 넘지 않음
    const nxt = d.neighbors && d.neighbors.next ? d.neighbors.next.start_seconds : Infinity;
    return Math.min(d.post_end_seconds, nxt);
  }
  let guard = null;   // 재생 중 40ms 간격 확인(timeupdate 는 ~250ms 라 다음 포인트가 잠깐 보일 수 있음)
  function watch(on) {
    if (guard) { clearInterval(guard); guard = null; }
    if (on && typeof setInterval === 'function') guard = setInterval(tick, 40);
  }
  function togglePlay() {
    const v = V(); if (!state.detail) return;
    if (v.paused) {
      const end = $('postCheck').checked ? state.detail.post_end_seconds : state.detail.end_seconds;
      if (v.currentTime >= Math.min(end, hardStop(state.detail)) - 0.05) seek(state.detail.start_seconds);
      v.playbackRate = Number($('speedSelect').value) || 1; const p = v.play && v.play(); if (p && p.catch) p.catch(() => {});
    } else v.pause();
    setPlay();
  }
  function setPlay() { $('playButton').textContent = V().paused ? '재생' : '일시정지'; }
  function tick() {
    const d = state.detail; if (!d) return; const t = V().currentTime;
    const phase = t < d.start_seconds - 0.02 ? '포인트 이전' : (t <= d.end_seconds ? '포인트 구간' : (t <= d.post_end_seconds ? '종료 후 장면' : '다음 장면'));
    $('segmentClock').textContent = `${phase} · 시작 기준 ${(t - d.start_seconds) >= 0 ? '+' : ''}${(t - d.start_seconds).toFixed(2)}초 / 포인트 ${d.play_seconds}초 · 원본 ${clock(t)} (시작 ${clock(d.start_seconds)} · 종료 ${clock(d.end_seconds)})`;
    const stopAt = $('postCheck').checked ? d.post_end_seconds : d.end_seconds;
    if (!V().paused && !state.edit && (($('stopCheck').checked && t >= stopAt) || t >= hardStop(d) - 0.02)) { V().pause(); setPlay(); }
  }

  // ---------------- 포인트 열기·저장
  function fill(d) {
    state.detail = d;
    state.values = { ...d.labels }; $('noteInput').value = d.labels.note || '';
    $('reviewerInput').value = d.labels.reviewer || (store && store.getItem('af_reviewer')) || '';
    renderGroups();
    state.baseline = JSON.stringify(collect());   // 검수자 이름 자동 채움은 변경으로 보지 않음
    $('setBig').textContent = `${d.set_no}세트`; $('pointId').textContent = d.point_id;
    $('pointMeta').textContent = `${d.index ? d.index + ' / ' + d.total : '대체됨'} · ${d.video_file} · ${clock(d.start_seconds)}–${clock(d.end_seconds)} (${d.play_seconds}초)` + (d.saved_at ? ` · 저장 ${d.saved_at}` : '');
    $('confBadge').textContent = d.segment_state === 'retired' ? '대체된 구간' : ({ excluded: '자동 제외(리플레이 의심)', manual_excluded: '제외(사람 확인)', manual: '구간 확인됨(사람)' }[d.confidence] || (d.segment_status === 'review' ? '구간 검토 필요' : '자동 분할 신뢰 높음'));
    $('confBadge').className = 'pill ' + (d.segment_status === 'ok' || d.segment_status === 'confirmed' ? 'reviewed' : 'draft');
    const doneLike = ['done', 'uncertain', 'undecidable'].includes(d.state);
    $('stateBadge').textContent = doneLike ? `검수 완료 · ${STATE_LABEL[d.state]}` : STATE_LABEL[d.state];
    $('stateBadge').className = 'pill ' + (doneLike ? 'reviewed' : (d.state === 'not_started' ? 'neutral' : 'draft'));
    $('segNotice').hidden = !d.segment_reasons.length; $('segNotice').textContent = d.segment_reasons.length ? '자동 분할 표시: ' + d.segment_reasons.join(' · ') + ' — 실제 문제가 있으면 ‘영상 구간 문제’에 기록하세요.' : '';
    renderWarnings(d.warnings); onChange(); renderList(); renderSegment(d);
    $('prevButton').disabled = !d.prev; $('nextButton').disabled = !d.next;
    const retired = d.segment_state === 'retired';
    $('saveButton').disabled = retired; $('saveNextButton').disabled = retired;
    const ln = $('labelNotice'); let msg = '';
    if (retired) msg = `이 구간(${d.point_id})은 분리·병합으로 대체되었습니다 → 새 포인트: ${d.children.join(', ')}. 저장된 라벨은 보존만 되고 평가에 쓰이지 않습니다. 새 포인트에서 라벨링하세요.`;
    else if (d.state === 'stale') msg = `재검수 필요: 라벨을 저장한 뒤 구간이 바뀌었습니다(저장 당시 ${clock(d.label_range[0])}–${clock(d.label_range[1])} → 현재 ${clock(d.start_seconds)}–${clock(d.end_seconds)}). 라벨 값은 그대로 두었습니다. 새 구간을 다시 보고 확인한 뒤 저장하세요.`;
    else if (d.state === 'relabel') msg = `재라벨 필요: 분리·병합 전 구간(${d.relabel_from.join(', ')})에 라벨이 있었습니다(그 라벨은 보존). 이 새 구간을 보고 처음부터 기록하세요.`;
    else if (isExcluded(d)) msg = `제외된 구간입니다(${d.confidence === 'manual_excluded' ? '사람이 포인트 아님으로 제외' : '자동 분할에서 리플레이·클로즈업으로 제외'}). 라벨링 진행률과 평가에 포함되지 않습니다. 실제 포인트이면 ‘포인트로 포함’을 누르세요.`;
    ln.hidden = !msg; ln.textContent = msg; ln.className = 'af-relabel' + (isExcluded(d) && !retired && d.state !== 'stale' && d.state !== 'relabel' ? ' af-excluded-note' : '');
    renderExclude(d);
  }
  // ---------------- 구간 수정(분리·병합·시간 조정). 서버의 segments_af.json 에만 기록, 원본 영상·라벨 값은 바꾸지 않음
  function renderSegment(d) {
    const retired = d.segment_state === 'retired';
    const auto = d.auto_start_seconds != null && (d.auto_start_seconds !== d.start_seconds || d.auto_end_seconds !== d.end_seconds) ? ` · 자동 분할 원래 ${clock(d.auto_start_seconds)}–${clock(d.auto_end_seconds)}` : '';
    $('segRange').textContent = `${clock(d.start_seconds)} – ${clock(d.end_seconds)} (${d.play_seconds}초, ${d.start_seconds.toFixed(3)}–${d.end_seconds.toFixed(3)}초)`;
    const origin = { auto: '자동 분할', adjusted: '시간 조정됨', split: `분리로 생성(원래 ${d.parents.join(', ')})`, merge: `병합으로 생성(원래 ${d.parents.join(' + ')})` }[d.origin] || d.origin;
    $('segOrigin').textContent = origin + auto + (retired ? ` · 대체됨 → ${d.children.join(', ')}` : '');
    const items = d.segment_flags.filter(f => f.level !== 'info' || state.edit).map(f => {
      const li = node('li', undefined, 'lv-' + f.level); li.append(node('span', (f.level === 'strong' ? '⚠ ' : '') + f.text));
      const box = node('span');
      if (f.at != null) { const b = node('button', `${clock(f.at)}로 이동`, 'button secondary'); b.type = 'button'; b.addEventListener('click', () => { setEdit(true); seek(Math.max(0, f.at - 2)); }); box.append(b); }
      if (f.code === 'SPLIT') { const b = node('button', '분리 위치로 쓰기', 'button secondary'); b.type = 'button'; b.addEventListener('click', () => { setEdit(true); seek(f.at); $('segStatus').className = 'action-status'; $('segStatus').textContent = `영상으로 두 번째 포인트 시작(서브 준비) 지점을 찾은 뒤 ‘현재 위치에서 포인트 분리’를 누르세요. 점수판 변경 시각 ${clock(f.at)}은 참고값입니다.`; }); box.append(b); }
      if (f.code === 'MERGE' && f.with) { const b = node('button', `${shortId(f.with)}와 병합…`, 'button secondary'); b.type = 'button'; b.addEventListener('click', () => mergeWith(f.with)); box.append(b); }
      li.append(box); return li;
    });
    if (!items.length) items.push(node('li', retired ? '대체된 구간은 수정할 수 없습니다.' : '분리·병합 의심 표시 없음', 'lv-info'));
    $('segFlags').replaceChildren(...items);
    $('segStart').value = d.start_seconds.toFixed(3); $('segEnd').value = d.end_seconds.toFixed(3);
    for (const id of ['applyRangeButton', 'splitButton', 'startHereButton', 'endHereButton', 'confirmSegButton', 'excludeSegButton', 'includeSegButton']) $(id).disabled = retired;
    $('mergePrevButton').disabled = retired || !d.neighbors.prev; $('mergeNextButton').disabled = retired || !d.neighbors.next;
    $('prevEndButton').disabled = !d.neighbors.prev; $('nextStartButton').disabled = !d.neighbors.next;
    const excl = d.confidence === 'excluded' || d.confidence === 'manual_excluded';
    $('confirmSegButton').disabled = retired || excl || d.confidence === 'manual'; $('excludeSegButton').disabled = retired || d.confidence === 'manual_excluded'; $('includeSegButton').disabled = retired || !excl;
  }
  function setEdit(on) {
    state.edit = !!on; $('editCheck').checked = state.edit; $('segEditor').hidden = !state.edit;
    const card = $('afVideo'); card.className = state.edit ? 'af-edit-on' : '';
    if (state.detail) renderSegment(state.detail);
  }
  async function segOp(op, extra, confirmMsg, opts = {}) {
    const d = state.detail; if (!d || state.busy) return false;
    if (isDirty() && !opts.allowDirty) { $('segStatus').className = 'action-status af-err'; $('segStatus').textContent = '저장하지 않은 라벨 입력이 있습니다. 먼저 라벨을 저장하거나 되돌린 뒤 구간을 수정하세요.'; return false; }
    if (confirmMsg && !ask(confirmMsg)) return false;
    state.busy = true; $('segStatus').className = 'action-status'; $('segStatus').textContent = '구간 저장 중…';
    try {
      const body = { point_id: d.point_id, segment_revision: d.segment_revision, reason: opts.reason !== undefined ? opts.reason : $('segReason').value, ...extra };
      const r = await postJSON(`/api/af/segments/${encodeURIComponent(d.point_id)}/${op}`, body);
      if (r.point_id !== d.point_id) throw new Error(`서버가 처리한 포인트(${r.point_id})가 요청(${d.point_id})과 다릅니다.`);
      state.busy = false; $('segReason').value = '';
      await refreshList(); await open(r.focus, { force: true, keepEdit: true });
      let msg = `✔ 구간 저장 완료 (구간 revision ${r.segment_revision})`;
      if (r.created.length) msg += ` · 새 포인트 ${r.created.join(', ')}`;
      if (r.retired.length) msg += ` · 대체됨 ${r.retired.join(', ')}`;
      if (r.stale_labels.length) msg += ` · 재검수 필요 라벨 ${r.stale_labels.join(', ')}(값은 그대로)`;
      if (r.retired_labels.length) msg += ` · 대체된 구간의 라벨 보존 ${r.retired_labels.join(', ')}`;
      $('segStatus').className = 'action-status af-ok'; $('segStatus').textContent = msg;
      if (opts.formMsg) { $('saveStatus').className = 'action-status af-ok'; $('saveStatus').textContent = opts.formMsg; }
      return true;
    } catch (e) {
      $('segStatus').className = 'action-status af-err'; $('segStatus').textContent = `✖ 구간 저장 실패: ${e.message}`;
      if (opts.formMsg) { $('saveStatus').className = 'action-status af-err'; $('saveStatus').textContent = `✖ 제외·포함 실패: ${e.message}`; }
      return false;
    } finally { state.busy = false; }
  }
  // 정답 기록 영역의 '포인트 아님(제외)' / '포인트로 포함'. 구간 상태만 바꾸고(라벨·메모는 그대로) 정답 입력을 요구하지 않는다
  const isExcluded = d => d.confidence === 'excluded' || d.confidence === 'manual_excluded';
  function renderExclude(d) {
    const b = $('excludePointButton'); const excl = isExcluded(d);
    b.textContent = excl ? '포인트로 포함' : '포인트 아님(제외)'; b.dataset.mode = excl ? 'include' : 'exclude';
    b.setAttribute('aria-pressed', String(excl)); b.disabled = d.segment_state === 'retired';
  }
  async function toggleExclude() {
    const d = state.detail; if (!d || d.segment_state === 'retired') return false;
    const excl = isExcluded(d); const v = collect(); const typedNote = v.note;
    const lost = Object.keys(GROUPS).some(k => (v[k] || '') !== (d.labels[k] || ''));
    let msg = excl ? `${d.point_id} 를 다시 라벨링 대상 포인트로 포함할까요?`
      : `${d.point_id} 를 실제 포인트가 없는 구간으로 제외할까요?\n정답 입력 없이 제외되며 라벨링 진행률과 평가에서 빠집니다.\n저장된 라벨·메모는 지우지 않습니다. ‘제외’ 필터에서 ‘포인트로 포함’으로 되돌릴 수 있습니다.`;
    if (lost) msg += '\n(선택했지만 저장하지 않은 값은 반영되지 않습니다. 입력 중인 메모는 화면에 남겨 둡니다.)';
    const reason = (typedNote ? `라벨 화면 ${excl ? '포함' : '제외'} · 메모: ${typedNote}` : `라벨 화면에서 ${excl ? '포인트로 포함' : '포인트 아님(제외)'}`).slice(0, 300);
    const ok = await segOp('status', { action: excl ? 'include' : 'exclude' }, msg, {
      allowDirty: true, reason, formMsg: excl ? `✔ ${d.point_id} 를 라벨링 대상에 다시 포함했습니다.` : `✔ ${d.point_id} 를 제외했습니다(진행률·평가에서 빠짐). ‘제외’ 필터에서 확인·복구할 수 있습니다.` });
    if (ok && typedNote !== (state.detail.labels.note || '')) { $('noteInput').value = typedNote; onChange(); }   // 입력 중이던 메모 유지(저장은 사용자가)
    return ok;
  }
  function applyRange() {
    const d = state.detail; const s = Number($('segStart').value), e = Number($('segEnd').value);
    if (!Number.isFinite(s) || !Number.isFinite(e) || e <= s) { $('segStatus').className = 'action-status af-err'; $('segStatus').textContent = '시작·끝 시각을 확인하세요(끝 > 시작).'; return Promise.resolve(false); }
    const warn = d.state !== 'not_started' && d.state !== 'relabel' ? '\n이 포인트에는 저장된 라벨이 있습니다. 라벨 값은 바뀌지 않고 ‘재검수 필요’로 표시됩니다.' : '';
    return segOp('adjust', { start_seconds: Math.round(s * 1000) / 1000, end_seconds: Math.round(e * 1000) / 1000 }, `${d.point_id} 구간을 ${clock(s)}–${clock(e)}(으)로 바꿀까요?${warn}`);
  }
  function splitHere() {
    const d = state.detail; const t = Math.round(V().currentTime * 1000) / 1000;
    if (!(t >= d.start_seconds + 1 && t <= d.end_seconds - 1)) { $('segStatus').className = 'action-status af-err'; $('segStatus').textContent = `분리 위치(현재 ${clock(t)})는 구간 시작 +1초 ~ 끝 −1초 사이여야 합니다.`; return Promise.resolve(false); }
    return segOp('split', { at_seconds: t }, `${d.point_id} 를 ${clock(t)}에서 두 포인트로 나눌까요?\n앞: ${clock(d.start_seconds)}–${clock(t)}\n뒤: ${clock(t)}–${clock(d.end_seconds)}\n첫 서브 폴트 후 두 번째 서브라면 같은 포인트이므로 나누지 마세요.` + (d.state !== 'not_started' ? '\n기존 라벨은 원래 ID에 보존되고 새 포인트 두 개는 재라벨 대상이 됩니다.' : ''));
  }
  function mergeWith(other) {
    const d = state.detail; if (!other) return Promise.resolve(false);
    return segOp('merge', { with_point_id: other }, `${d.point_id} 와 ${other} 를 한 포인트로 합칠까요? 두 구간 사이 장면도 포함됩니다. 원래 두 ID는 ‘대체됨’으로 남습니다.`);
  }

  function renderWarnings(list) {
    const p = $('warnPanel');
    if (!list || !list.length) { p.hidden = true; p.replaceChildren(); return; }
    const ul = node('ul'); for (const w of list) ul.append(node('li', w));
    p.replaceChildren(node('strong', '확인 권장(저장은 되었음 — 값은 자동으로 바뀌지 않음)'), ul); p.hidden = false;
  }
  const store = (() => { try { return window.localStorage || null; } catch (e) { return null; } })();
  async function open(pid, opts = {}) {
    if (state.busy) return false;
    if (!opts.force && isDirty() && !ask('저장하지 않은 변경사항이 있습니다. 저장하지 않고 이동할까요?')) return false;
    try {
      const d = await getJSON(`/api/af/points/${encodeURIComponent(pid)}`);
      const v = V(); const same = state.detail && state.detail.set_key === d.set_key;
      fill(d); $('saveStatus').textContent = ''; if (!opts.keepEdit) $('segStatus').textContent = '';
      if (!same) { v.src = d.video_url; v.load(); $('videoStatus').textContent = '영상을 불러오는 중입니다.'; }
      v.pause(); seek(d.start_seconds); setPlay();
      try { history.replaceState(null, '', `#${d.point_id}`); } catch (e) { /* 무시 */ }
      $('pointPanel').hidden = false; $('loadingPanel').hidden = true; return true;
    } catch (e) { showError(e.message); return false; }
  }
  async function refreshList() {
    const r = await getJSON('/api/af/points'); state.points = r.points; state.progress = r.progress; renderProgress(); renderList();
  }
  async function save(goNext) {
    const d = state.detail; if (!d || state.busy) return false;
    const v = collect(); const miss = missing(v);
    if (miss.length) { $('saveStatus').className = 'action-status af-err'; $('saveStatus').textContent = `저장 안 됨: ${miss.join(', ')}을(를) 선택하세요(모르면 판단불가).`; return false; }
    const requested = d.point_id;
    if ($('pointId').textContent !== requested) { $('saveStatus').className = 'action-status af-err'; $('saveStatus').textContent = '화면의 포인트 ID와 저장 대상이 다릅니다. 새로고침하세요.'; return false; }
    state.busy = true; $('saveStatus').className = 'action-status'; $('saveStatus').textContent = `${requested} 저장 중…`;
    try {
      const body = { point_id: requested, base_revision: d.revision, ...v };
      const r = await postJSON(`/api/af/points/${encodeURIComponent(requested)}/save`, body);
      if (r.saved_point_id !== requested || r.point_id !== requested) throw new Error(`서버가 저장한 포인트(${r.saved_point_id})가 요청(${requested})과 다릅니다. 즉시 확인이 필요합니다.`);
      for (const k of Object.keys(GROUPS)) if ((r.labels[k] || '') !== (v[k] || '')) throw new Error(`저장 확인 실패: ${k} 값이 다릅니다.`);
      if (store && v.reviewer) { try { store.setItem('af_reviewer', v.reviewer); } catch (e) { /* 무시 */ } }
      state.busy = false; fill(r); await refreshList();
      $('saveStatus').className = 'action-status af-ok';
      $('saveStatus').textContent = `✔ ${requested} 저장 완료 (revision ${r.revision}, ${r.saved_at})` + (r.warnings.length ? ` · 확인 권장 ${r.warnings.length}건` : '');
      if (goNext) {
        const next = nextTarget(requested);
        if (next) await open(next, { force: true }); else $('saveStatus').textContent += ' · 마지막 포인트입니다.';
      }
      return true;
    } catch (e) {
      $('saveStatus').className = 'action-status af-err'; $('saveStatus').textContent = `✖ 저장 실패: ${e.message}`; return false;
    } finally { state.busy = false; }
  }
  function nextTarget(pid) {   // 현재 필터 목록 기준 다음 포인트(없으면 전체 순서 기준)
    const list = state.points.filter(visible); const i = list.findIndex(p => p.point_id === pid);
    if (i >= 0 && i + 1 < list.length) return list[i + 1].point_id;
    return state.detail && state.detail.next;
  }
  function showError(m) { $('errorPanel').hidden = false; $('errorPanel').textContent = m; }

  function bind() {
    buildGroups(); buildFilters();
    $('playButton').addEventListener('click', togglePlay);
    $('back1Button').addEventListener('click', () => seek(V().currentTime - 1));
    $('fwd1Button').addEventListener('click', () => seek(V().currentTime + 1));
    $('back5Button').addEventListener('click', () => seek(V().currentTime - 5));
    $('fwd5Button').addEventListener('click', () => seek(V().currentTime + 5));
    $('startButton').addEventListener('click', () => seek(state.detail.start_seconds));
    $('endButton').addEventListener('click', () => seek(Math.max(state.detail.start_seconds, state.detail.end_seconds - 3)));
    $('speedSelect').addEventListener('change', () => { V().playbackRate = Number($('speedSelect').value) || 1; });
    const v = V();
    v.addEventListener('timeupdate', tick); v.addEventListener('play', () => { setPlay(); watch(true); }); v.addEventListener('pause', () => { setPlay(); watch(false); });
    v.addEventListener('loadedmetadata', () => { $('videoStatus').textContent = `영상 준비됨 (${clock(v.duration)})`; if (state.detail) seek(state.detail.start_seconds); });
    v.addEventListener('error', () => { $('videoStatus').textContent = '영상을 재생할 수 없습니다. 서버 로그를 확인하세요.'; });
    $('noteInput').addEventListener('input', onChange); $('reviewerInput').addEventListener('input', onChange);
    $('saveButton').addEventListener('click', () => save(false));
    $('saveNextButton').addEventListener('click', () => save(true));
    $('excludePointButton').addEventListener('click', toggleExclude);
    $('prevButton').addEventListener('click', () => state.detail && state.detail.prev && open(state.detail.prev));
    $('nextButton').addEventListener('click', () => state.detail && state.detail.next && open(state.detail.next));
    $('searchInput').addEventListener('input', renderList);
    $('editCheck').addEventListener('change', () => setEdit($('editCheck').checked));
    $('back01Button').addEventListener('click', () => seek(V().currentTime - 0.1));
    $('fwd01Button').addEventListener('click', () => seek(V().currentTime + 0.1));
    $('prevEndButton').addEventListener('click', () => state.detail.neighbors.prev && seek(state.detail.neighbors.prev.end_seconds - 1));
    $('nextStartButton').addEventListener('click', () => state.detail.neighbors.next && seek(state.detail.neighbors.next.start_seconds));
    $('startHereButton').addEventListener('click', () => { $('segStart').value = V().currentTime.toFixed(3); });
    $('endHereButton').addEventListener('click', () => { $('segEnd').value = V().currentTime.toFixed(3); });
    $('applyRangeButton').addEventListener('click', applyRange);
    $('splitButton').addEventListener('click', splitHere);
    $('mergePrevButton').addEventListener('click', () => state.detail.neighbors.prev && mergeWith(state.detail.neighbors.prev.point_id));
    $('mergeNextButton').addEventListener('click', () => state.detail.neighbors.next && mergeWith(state.detail.neighbors.next.point_id));
    $('confirmSegButton').addEventListener('click', () => segOp('status', { action: 'confirm' }, null));
    $('excludeSegButton').addEventListener('click', () => segOp('status', { action: 'exclude' }, `${state.detail.point_id} 를 포인트가 아닌 구간(리플레이·광고 등)으로 제외할까요? 진행률 대상에서 빠집니다.`));
    $('includeSegButton').addEventListener('click', () => segOp('status', { action: 'include' }, null));
    window.addEventListener('beforeunload', e => { if (isDirty()) { e.preventDefault(); e.returnValue = ''; } });
    document.addEventListener('keydown', e => {
      const tag = (e.target && e.target.tagName) || ''; if (['INPUT', 'TEXTAREA', 'SELECT'].includes(tag) || !state.detail) return;
      if (e.target && e.target.getAttribute && e.target.getAttribute('role') === 'radio') return;   // 선택 버튼 위에서는 Space·화살표를 영상 단축키로 쓰지 않음
      if (e.key === ' ') { e.preventDefault(); togglePlay(); }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); seek(V().currentTime - (e.shiftKey ? 5 : 1)); }
      else if (e.key === 'ArrowRight') { e.preventDefault(); seek(V().currentTime + (e.shiftKey ? 5 : 1)); }
      else if (e.key === ',') seek(V().currentTime - 0.1);
      else if (e.key === '.') seek(V().currentTime + 0.1);
      else if (e.key === '[') seek(state.detail.start_seconds);
      else if (e.key === ']') seek(Math.max(state.detail.start_seconds, state.detail.end_seconds - 3));
    });
  }
  async function init() {
    bind();
    try {
      await refreshList();
      const want = decodeURIComponent((location.hash || '').slice(1));
      const first = state.points.find(p => p.point_id === want) || state.points.find(p => p.state === 'not_started' && p.confidence !== 'excluded' && p.confidence !== 'manual_excluded') || state.points[0];
      if (first) await open(first.point_id, { force: true }); else { $('loadingPanel').textContent = '포인트가 없습니다.'; }
    } catch (e) { showError(e.message); $('loadingPanel').hidden = true; return false; }
    return true;
  }
  // UI 시험용 참조(tests/ui_af_label_test.cjs). 서버 API 외의 데이터 경로는 없다
  window.__afLabel = { state, collect, isDirty, open, save, setEdit, segOp, applyRange, splitHere, mergeWith, toggleExclude, ready: init() };
})();
