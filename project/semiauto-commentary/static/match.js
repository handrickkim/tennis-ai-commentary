(function () {
  'use strict';
  // 원본 경기 자동 분할 포인트 검수 화면. additional.js 와 같은 입력·저장 흐름이며 /api/match/* 만 사용한다.
  const $ = id => document.getElementById(id);
  const POSITIONS = ['위쪽', '아래쪽'];
  const RALLY = ['위너', '네트 실수', '아웃'];
  const SERVE_ONLY = ['서브 에이스', '서비스 위너'];
  const CHECKS = [['server', 'checkServer'], ['shots', 'checkShots'], ['winner', 'checkWinner'], ['finish', 'checkFinish'], ['commentary', 'checkCommentary']];
  const AGREE = { agree: '영상·점수판 일치', disagree: '영상·점수판 불일치', scoreboard_unavailable: '점수판 판정 불가', scoreboard_only: '영상 미확정 · 점수판만' };
  const state = { points: [], detail: null, rows: [], baseline: '', version: 0, busy: false, preview: null, aiUsed: false, stopAt: null, segStart: 0 };
  const ask = message => (typeof window.confirm === 'function' ? window.confirm(message) : true);

  async function getJSON(path) {
    const response = await fetch(path, { cache: 'no-store' });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || `불러오기 오류 (${response.status})`);
    return body;
  }
  async function postJSON(path, payload) {
    const response = await fetch(path, { method: 'POST', cache: 'no-store', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload || {}) });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || `저장 오류 (${response.status})`);
    return body;
  }
  function node(tag, text, className) {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    if (className) el.className = className;
    return el;
  }
  function when(iso) {
    if (!iso) return '';
    const d = new Date(iso);
    return Number.isNaN(d.getTime()) ? iso : d.toLocaleString('ko-KR', { hour12: false });
  }
  function clock(sec) {
    if (!Number.isFinite(sec)) return '-';
    const m = Math.floor(sec / 60); const s = sec - m * 60;
    return `${m}:${s.toFixed(1).padStart(4, '0')}`;
  }
  const short = pid => pid.replace(/^ZA_/, '');
  const completed = () => state.detail?.state === 'completed';
  const editable = () => !!state.detail?.editable;
  const scoreText = s => (s ? `${s[0]}게임 ${s[1] || '-'} : ${s[2]}게임 ${s[3] || '-'} (위 줄 즈베레프 : 아래 줄 알카라스)` : '읽지 못함');

  // ---------- 목록 ----------
  function pointButton(p, review) {
    const button = node('button', undefined, 'clip-item'); button.type = 'button'; button.dataset.pointId = p.point_id;
    button.setAttribute('aria-current', String(state.detail?.point_id === p.point_id));
    const label = review ? '검수 필요' : (p.confirmed ? '검수 완료' : (p.state === 'in_progress' ? '입력 중' : '미입력'));
    button.setAttribute('aria-label', `${p.point_id}, ${label}`);
    const facts = review ? p.segmentation_reasons.join(' ') :
      (p.confirmed ? `${p.finish_type} · ${p.point_winner} 득점` : `${p.play_seconds}초 · ${AGREE[p.agreement] || ''}`);
    button.append(node('span', label, 'clip-state' + (p.confirmed ? '' : ' draft')), node('span', `${short(p.point_id)} · ${clock(p.start_seconds)}`, 'clip-id'), node('span', facts, 'clip-meta'));
    button.addEventListener('click', () => loadPoint(p.point_id));
    return button;
  }
  function renderList() {
    const search = $('searchInput').value.trim().toUpperCase();
    const setF = $('setFilter').value; const stateF = $('stateFilter').value; const agreeF = $('agreementFilter').value;
    const confirmed = state.points.filter(p => p.segmentation_status === 'confirmed');
    const visible = confirmed.filter(p => p.point_id.includes(search) && (setF === 'all' || p.set_id === setF) &&
      (stateF === 'all' || p.state === stateF) && (agreeF === 'all' || p.agreement === agreeF));
    $('pointList').replaceChildren(...visible.map(p => pointButton(p, false)));
    const review = state.points.filter(p => p.segmentation_status !== 'confirmed');
    $('reviewList').replaceChildren(...review.map(p => pointButton(p, true)));
    $('reviewCount').textContent = String(review.length);
    $('listEmpty').hidden = visible.length !== 0; $('countAll').textContent = String(visible.length);
  }
  function renderProgress(p) {
    $('matchCounts').textContent = `검수 완료 ${p.completed} · 입력 중 ${p.in_progress} · 미입력 ${p.not_started} (후보 ${p.candidates} 중 자동 확정 ${p.total})`;
    $('matchProgressText').textContent = `${p.completed} / ${p.total}`;
    $('matchProgressBar').max = p.total; $('matchProgressBar').value = p.completed; $('matchProgressBar').textContent = `${p.completed} / ${p.total}`;
    $('matchProgressDetail').textContent = '영상·점수판: ' + Object.entries(p.agreement).map(([k, v]) => `${AGREE[k]} ${v}`).join(' · ');
  }
  async function refreshOverview() {
    const [summary, points] = await Promise.all([getJSON('/api/summary'), getJSON('/api/match/points')]);
    state.points = points; renderProgress(summary.match_progress); renderList();
    return points;
  }
  async function refreshExports() {
    try {
      const list = await getJSON('/api/match/exports');
      $('exportHistory').replaceChildren(...(list.length ? list.slice().reverse().map(e => {
        const li = node('li'); const a = node('a', e.export_name); a.href = e.files['match_points_reviewed.jsonl']; a.setAttribute('download', '');
        li.append(a, node('span', ` · 포함 ${e.counts.eligible_for_training_evaluation}개`)); return li;
      }) : [node('li', '아직 내보낸 버전이 없습니다.')]));
    } catch (error) { $('exportHistory').replaceChildren(node('li', error.message)); }
  }

  // ---------- 구간 재생 ----------
  function seekPlay(start, stop) {
    const v = $('matchVideo'); if (!state.detail) return;
    state.segStart = start; state.stopAt = stop;
    try { v.currentTime = start; } catch (e) { /* 메타데이터 전 */ }
    v.playbackRate = Number($('speedSelect').value) || 1;
    const p = v.play && v.play(); if (p && p.catch) p.catch(() => {});
  }
  const playPoint = () => state.detail && seekPlay(state.detail.start_seconds, state.detail.end_seconds);
  const playWithPost = () => state.detail && seekPlay(state.detail.start_seconds, state.detail.post_end_seconds);
  const replayEnd = () => state.detail && seekPlay(Math.max(state.detail.start_seconds, state.detail.end_seconds - 3), state.detail.end_seconds);
  function onTimeUpdate() {
    const v = $('matchVideo'); const d = state.detail; if (!d) return;
    const t = v.currentTime; const rel = t - d.start_seconds;
    const phase = t < d.start_seconds ? '포인트 이전' : (t <= d.end_seconds ? '경기 구간' : (t <= d.post_end_seconds ? '종료 후 장면' : '다음 장면'));
    $('segmentClock').textContent = `${phase} · 포인트 기준 ${rel >= 0 ? '+' : ''}${rel.toFixed(1)}초 / 경기 ${d.play_seconds}초 (원본 ${clock(t)})`;
    if (state.stopAt !== null && t >= state.stopAt) {
      if ($('loopCheck').checked) { v.currentTime = state.segStart; } else { v.pause(); state.stopAt = null; }
    }
  }

  // ---------- 이벤트 입력 ----------
  function shotRow(shot) {
    const tr = node('tr'); const label = node('td');
    const player = node('select'); const blank = node('option', '선택'); blank.value = ''; player.append(blank);
    POSITIONS.forEach(p => { const o = node('option', p); o.value = p; player.append(o); });
    player.value = shot.player_position || '';
    const input = node('input'); input.type = 'text'; input.maxLength = 40; input.value = shot.shot || ''; input.setAttribute('list', 'shotOptions');
    player.addEventListener('change', onChange); input.addEventListener('input', onChange);
    const pc = node('td'); pc.append(player); const sc = node('td'); sc.append(input);
    tr.append(label, pc, sc);
    return { tr, label, player, input };
  }
  function renderRows() {
    state.rows.forEach((r, i) => { r.label.textContent = `${i + 1}구`; });
    $('shotRows').replaceChildren(...state.rows.map(r => r.tr));
    $('removeShotButton').disabled = !editable() || completed() || state.rows.length === 0;
    $('shotLengthNote').textContent = `· 샷 ${state.rows.length}개`;
  }
  function intOrNull(value) { const v = String(value ?? '').trim(); return v === '' ? null : Number(v); }
  function collectEvents() {
    return { server_position: $('evServer').value || null, point_winner: $('evWinner').value || null, finish_type: $('evFinish').value || null,
      shot_count: intOrNull($('evShotCount').value), serve_attempts: intOrNull($('evServeAttempts').value),
      shots: state.rows.map(r => ({ player_position: r.player.value || null, shot: r.input.value.trim() })) };
  }
  function collectForm() {
    const checklist = {}; for (const [key, id] of CHECKS) checklist[key] = Boolean($(id).checked);
    return { events: collectEvents(), commentary: $('commentaryInput').value.trim(), reviewer: $('reviewerInput').value.trim(),
      comment: $('reviewComment').value.trim(), checklist, ai_reference_used: state.aiUsed };
  }
  function isDirty() { return !!state.detail && editable() && !completed() && JSON.stringify(collectForm()) !== state.baseline; }
  function addShot() {
    if (!editable() || completed()) return;
    const last = state.rows[state.rows.length - 1];
    const shot = last ? { player_position: last.player.value === '위쪽' ? '아래쪽' : (last.player.value === '아래쪽' ? '위쪽' : ''), shot: '' }
      : { player_position: $('evServer').value, shot: '서브' };
    state.rows.push(shotRow(shot)); renderRows(); onChange();
  }
  function removeShot() { if (!editable() || completed() || !state.rows.length) return; state.rows.pop(); renderRows(); onChange(); }
  function fillCount() { if (!editable() || completed()) return; $('evShotCount').value = String(state.rows.length); onChange(); }
  function scoreboardWinner() { const sb = state.detail?.scoreboard; return sb && sb.decision === 'decided' ? sb.winner_side : null; }
  function lastShotText() {
    const finish = $('evFinish').value; const server = $('evServer').value;
    if (finish === '더블폴트') return `마지막 타구: ${server || '서브 선수'} 2차 서브 폴트`;
    if (SERVE_ONLY.includes(finish)) return `마지막 타구: ${server || '서브 선수'} 서브 (${finish})`;
    const last = state.rows[state.rows.length - 1];
    return last ? `마지막 타구: ${last.player.value || '선수 미선택'} ${last.input.value.trim() || '종류 미입력'}` : '';
  }
  function updateVisibility() {
    const finish = $('evFinish').value;
    const serveOnly = SERVE_ONLY.includes(finish); const double = finish === '더블폴트';
    $('serveAttemptsField').hidden = !serveOnly;
    $('rallyEditor').hidden = serveOnly || double;
    $('serveOnlyNote').hidden = !(serveOnly || double);
    $('serveOnlyNote').textContent = double ? '더블폴트: 서브 선수의 1차·2차 서브가 모두 폴트로 기록됩니다. 랠리 타구가 없으므로 타구 수는 0, 득점 선수는 리시브 선수입니다.'
      : (serveOnly ? `${finish}: 서브 한 번으로 끝난 포인트입니다. 타구 수는 1, 득점 선수는 서브 선수입니다.` : '');
    $('lastShotSummary').textContent = lastShotText();
    const sbw = scoreboardWinner(); const w = $('evWinner').value;
    const differs = !!sbw && !!w && sbw !== w;
    $('scoreboardNotice').hidden = !differs;
    $('scoreboardNotice').textContent = differs ? `입력한 득점 선수(${w})가 점수판 보조 판정(${sbw})과 다릅니다. 영상을 다시 확인하고, 그대로 두려면 검수 의견에 근거를 적어야 검수 완료할 수 있습니다.` : '';
    $('aiUsedNotice').hidden = !state.aiUsed || completed();
  }
  function clientBlockers() {
    if (!state.detail || !editable() || completed()) return [];
    const out = []; const f = collectForm();
    if (!state.preview || state.preview.key !== JSON.stringify(f.events)) out.push('‘입력 확인’으로 이벤트를 검증하세요.');
    else if (!state.preview.valid) out.push('이벤트 입력에 모순이 있습니다.');
    if (!f.commentary) out.push('해설을 입력하세요.');
    if (!f.reviewer) out.push('검수자를 입력하세요.');
    if (!Object.values(f.checklist).every(Boolean)) out.push('체크리스트 5개 항목을 모두 확인하세요.');
    const sbw = scoreboardWinner();
    if (sbw && f.events.point_winner && sbw !== f.events.point_winner && !f.comment) out.push('점수판 판정과 다른 득점 선수이므로 검수 의견을 입력하세요.');
    return out;
  }
  function updateButtons() {
    const done = completed(); const can = editable(); const blockers = clientBlockers();
    $('completeButton').disabled = !can || done || state.busy || blockers.length > 0;
    $('saveButton').disabled = !can || done || state.busy;
    $('blockers').textContent = done || !can ? '' : blockers.join(' ');
    $('dirtyNotice').hidden = !isDirty();
    $('charCount').textContent = String($('commentaryInput').value.trim().length);
    const fresh = state.preview && state.preview.key === JSON.stringify(collectEvents());
    $('validBadge').textContent = !can ? '입력 불가' : (done ? '검수 완료' : (fresh ? (state.preview.valid ? '입력 정합성 통과 · 미확정' : '모순 있음') : '확인 전'));
    $('validBadge').className = 'pill ' + (done ? 'reviewed' : (fresh && state.preview.valid ? 'neutral' : 'draft'));
    $('useDraftButton').disabled = !can || done || !(fresh && state.preview.valid && state.preview.template_draft);
    $('useAiButton').disabled = !can || done || !state.detail?.ai;
  }
  function onChange() { updateVisibility(); updateButtons(); }
  function showPreview(result, key) {
    state.preview = { key, valid: result.valid, template_draft: result.template_draft };
    $('eventProblems').hidden = result.problems.length === 0; $('eventProblems').textContent = result.problems.join('\n');
    const r = result.record;
    $('eventSummary').textContent = result.valid
      ? `정합성 통과: ${r.server_position} 서브 · ${r.finish_type} · ${r.point_winner} 득점` + (result.error_position ? ` · 실수 선수 ${result.error_position}` : '') +
        (r.finish_type === '더블폴트' ? ' · 서브 2회 · 랠리 0구' : (SERVE_ONLY.includes(r.finish_type) ? ` · ${r.serve_attempts === 2 ? '두 번째' : '첫'} 서브 · 1구` : ` · ${r.shot_count}구`)) + ' (사람 검수 전까지 미확정)'
      : '';
    $('draftText').textContent = result.template_draft ? `초안: ${result.template_draft}` : '';
    updateButtons();
  }
  async function checkEvents() {
    if (!state.detail || !editable()) return null;
    const pid = state.detail.point_id; const events = collectEvents(); const key = JSON.stringify(events);
    try {
      const result = await postJSON('/api/match/points/' + encodeURIComponent(pid) + '/preview', { events });
      if (state.detail?.point_id !== pid) return null;
      showPreview(result, key); return result;
    } catch (error) {
      if (state.detail?.point_id === pid) { state.preview = null; $('eventProblems').hidden = false; $('eventProblems').textContent = error.message; $('eventSummary').textContent = ''; updateButtons(); }
      return null;
    }
  }
  function useDraft() {
    if (!editable() || completed() || !state.preview?.template_draft) return;
    if ($('commentaryInput').value.trim() && !ask('작성 중인 해설을 이벤트 기반 초안으로 바꿀까요?')) return;
    $('commentaryInput').value = state.preview.template_draft; updateButtons();
  }
  function useAi() {
    const ai = state.detail?.ai; if (!editable() || completed() || !ai) return;
    if (!ask('AI 예측(미검증)을 서브 선수·득점 선수·종료 방식 입력란에 넣습니다. 영상으로 직접 확인해 고쳐야 합니다. 계속할까요?')) return;
    const p = ai.variable.prediction;
    if (POSITIONS.includes(p.server)) $('evServer').value = p.server;
    if (POSITIONS.includes(p.point_winner)) $('evWinner').value = p.point_winner;
    if (RALLY.concat(SERVE_ONLY, ['더블폴트']).includes(p.finish_type)) $('evFinish').value = p.finish_type;
    state.aiUsed = true; onChange();
  }

  // ---------- 저장 ----------
  async function save(action) {
    if (!state.detail || !editable() || state.busy) return false;
    const pid = state.detail.point_id;
    const payload = action === 'reopen' ? { action, base_revision: state.detail.revision } : { action, base_revision: state.detail.revision, ...collectForm() };
    state.busy = true; updateButtons();
    try {
      const detail = await postJSON('/api/match/points/' + encodeURIComponent(pid) + '/save', payload);
      if (state.detail?.point_id === pid) {
        renderDetail(detail);
        $('saveStatus').textContent = action === 'complete' ? '검수 완료로 저장했습니다.' : (action === 'reopen' ? '검수 완료를 취소했습니다. 다시 수정할 수 있습니다.' : '진행 상황을 저장했습니다. (아직 검수 완료 아님)');
      }
      await refreshOverview(); return true;
    } catch (error) {
      if (state.detail?.point_id === pid) $('saveStatus').textContent = error.message;
      return false;
    } finally { state.busy = false; updateButtons(); }
  }
  const saveProgress = () => save('save');
  async function completeReview() {
    const result = await checkEvents(); if (!result) return false;
    const blockers = clientBlockers(); if (blockers.length) { $('blockers').textContent = blockers.join(' '); return false; }
    return save('complete');
  }
  async function reopenReview() { if (!completed() || !ask('검수 완료를 취소하고 다시 입력 중 상태로 돌릴까요?')) return false; return save('reopen'); }
  async function exportData() {
    $('exportButton').disabled = true; $('exportStatus').textContent = '내보내는 중입니다.';
    try {
      const result = await postJSON('/api/match/export', {}); const c = result.counts;
      $('exportStatus').textContent = `저장 완료: ${result.export_name} · 후보 ${c.candidates}개 중 학습·평가 포함 ${c.eligible_for_training_evaluation}개 · 제외 ${c.excluded}개`;
      const labels = { 'match_points_reviewed.jsonl': '검수 완료 JSONL', 'match_points_excluded.jsonl': '제외 목록', 'match_review_export.xlsx': 'Excel', 'match_review_export.csv': 'CSV', 'manifest.json': 'manifest' };
      $('exportLinks').replaceChildren(...Object.entries(result.files).map(([name, href]) => { const a = node('a', labels[name] || name); a.href = href; a.setAttribute('download', ''); return a; }));
      $('exportLinks').hidden = false; await refreshExports(); return result;
    } catch (error) { $('exportStatus').textContent = error.message; return null; }
    finally { $('exportButton').disabled = false; }
  }

  // ---------- 화면 ----------
  function renderAux(detail) {
    const ai = detail.ai; const sb = detail.scoreboard;
    if (ai) {
      const v = ai.variable; const u = ai.uniform8;
      const cell = (x, k) => `${x.prediction[k]} (${x.votes[k]}/4)`;
      $('aiRows').replaceChildren(...[['서브 선수', 'server'], ['득점 선수', 'point_winner'], ['종료 방식', 'finish_type']].map(([label, k]) => {
        const tr = node('tr'); tr.append(node('td', label), node('td', cell(v, k)), node('td', cell(u, k))); return tr;
      }), (() => { const tr = node('tr'); tr.append(node('td', '프레임'), node('td', `${v.frame_count}장`), node('td', `${u.frame_count}장`)); return tr; })());
      const ls = ai.last_shot;
      $('aiLastShot').textContent = `마지막 타구(이벤트 어댑터 참고값, 신뢰도 낮음): ${ls ? `${ls.player_position || '?'} ${ls.shot || '?'}${ls.result ? ' · ' + ls.result : ''}` : '없음'} · 타구 수 ${ai.shot_count ?? '없음'}`;
      $('aiNote').textContent = '괄호 안은 이 경기를 학습하지 않은 어댑터 4개 중 같은 답을 낸 수입니다. 3개 미만이면 ‘미확정’입니다.';
    } else {
      $('aiRows').replaceChildren(); $('aiLastShot').textContent = '검수 필요 구간이라 AI 예측을 만들지 않았습니다.'; $('aiNote').textContent = '';
    }
    if (sb) {
      $('sbBefore').textContent = scoreText(sb.before); $('sbAfter').textContent = sb.after ? scoreText(sb.after) : '갱신 장면 없음';
      $('sbWinner').textContent = sb.decision === 'decided' ? (sb.winner_side ? `${sb.winner_side} 선수` : '판정됨 · 화면 위치 대응 불가') : '판정 불가';
      $('sbAgreement').textContent = sb.agreement_label;
      $('sbBadge').textContent = sb.agreement_label; $('sbBadge').className = 'pill ' + (sb.agreement === 'agree' ? 'agree' : (sb.agreement === 'disagree' ? 'disagree' : 'neutral'));
      $('sbNote').textContent = (sb.decision === 'decided' ? `한 포인트 변화로 설명되는 갱신: ${sb.reason}. ` : `판정 보류: ${sb.reason || ''}. `) + sb.mapping_note + '. 보조 근거이며 정답이 아닙니다.';
    } else {
      for (const id of ['sbBefore', 'sbAfter', 'sbWinner', 'sbAgreement']) $(id).textContent = '-';
      $('sbBadge').textContent = '판정 없음'; $('sbBadge').className = 'pill neutral'; $('sbNote').textContent = '';
    }
  }
  function renderDetail(detail) {
    state.detail = detail; const done = detail.state === 'completed'; const ev = detail.events; const can = detail.editable;
    state.aiUsed = !!detail.ai_reference_used;
    $('pointId').textContent = short(detail.point_id);
    $('pointMeta').textContent = `${detail.set_id === 'set_01' ? '1세트' : '2세트'} · ${detail.video_file} · ${clock(detail.start_seconds)}–${clock(detail.end_seconds)} (경기 ${detail.play_seconds}초, 종료 후 ${(detail.post_end_seconds - detail.end_seconds).toFixed(1)}초) · session ${detail.session_id}`;
    $('stateBadge').textContent = detail.state_label; $('stateBadge').className = 'pill ' + (done ? 'reviewed' : 'draft');
    $('agreementBadge').textContent = detail.scoreboard ? AGREE[detail.scoreboard.agreement] : '자동 분할 검수 필요';
    $('agreementBadge').className = 'pill ' + (detail.scoreboard?.agreement === 'agree' ? 'agree' : (detail.scoreboard?.agreement === 'disagree' ? 'disagree' : 'neutral'));
    $('segmentNotice').hidden = can; $('segmentNotice').textContent = can ? '' : `자동 분할 검수 필요 구간: ${detail.segmentation_reasons.join(' ')} — 재생·확인만 가능하며 입력·검수 완료·데이터 포함이 되지 않습니다.`;
    $('unconfirmedNotice').hidden = done || !can;
    renderAux(detail);
    $('evServer').value = ev.server_position || ''; $('evWinner').value = ev.point_winner || ''; $('evFinish').value = ev.finish_type || '';
    $('evShotCount').value = ev.shot_count ?? ''; $('evServeAttempts').value = ev.serve_attempts ? String(ev.serve_attempts) : '';
    state.rows = ev.shots.map(shotRow); renderRows();
    $('commentaryInput').value = detail.commentary || ''; $('reviewerInput').value = detail.reviewer || ''; $('reviewComment').value = detail.comment || '';
    for (const [key, id] of CHECKS) $(id).checked = Boolean(detail.checklist[key]);
    const lock = done || !can;
    for (const id of ['evServer', 'evWinner', 'evFinish', 'evShotCount', 'evServeAttempts', 'commentaryInput', 'reviewerInput', 'reviewComment', ...CHECKS.map(c => c[1])]) $(id).disabled = lock;
    for (const r of state.rows) { r.player.disabled = lock; r.input.disabled = lock; }
    for (const id of ['addShotButton', 'fillCountButton', 'checkEventsButton']) $(id).disabled = lock;
    $('saveButton').hidden = lock; $('completeButton').hidden = lock; $('reopenButton').hidden = !done;
    $('saveStatus').textContent = !can ? '' : (done ? `${detail.reviewer} · ${when(detail.completed_at)} 검수 완료` : (detail.updated_at ? `마지막 저장 ${when(detail.updated_at)}` : '아직 저장된 입력이 없습니다.'));
    state.baseline = JSON.stringify(collectForm());
    showPreview({ valid: detail.events_valid, problems: detail.state === 'not_started' ? [] : detail.problems, record: detail.record, error_position: detail.error_position, template_draft: detail.template_draft }, JSON.stringify(collectEvents()));
    if (detail.state === 'not_started') { state.preview = null; $('eventSummary').textContent = ''; $('draftText').textContent = ''; }
    onChange();
  }
  function renderPoint(detail) {
    const v = $('matchVideo'); const sameVideo = state.detail && state.detail.video_url === detail.video_url && v.src;
    renderDetail(detail);
    state.stopAt = null; state.segStart = detail.start_seconds;
    if (!sameVideo) { v.src = detail.video_url + `#t=${detail.start_seconds}`; v.load(); }
    else { try { v.pause(); v.currentTime = detail.start_seconds; } catch (e) { /* 무시 */ } }
    $('videoMeta').textContent = `${detail.playback_format} · 원본 ${(detail.video_bytes / 1048576).toFixed(0)} MB · SHA-256 ${detail.video_sha256.slice(0, 12)}… (업로드 검증값과 일치) · 원본 파일은 수정하지 않습니다.`;
    $('videoStatus').textContent = '‘포인트 처음부터’로 경기 구간만, ‘종료 후 장면까지’로 점수판 갱신 장면까지 재생합니다.';
    $('pointPanel').hidden = false; renderList();
    const url = new URL(window.location.href); url.searchParams.set('point', detail.point_id);
    window.history.replaceState(null, '', url.pathname + url.search);
  }
  async function loadPoint(pid) {
    if (state.detail && state.detail.point_id !== pid && isDirty() && !ask('저장하지 않은 입력이 있습니다. 저장하지 않고 다른 포인트로 이동할까요?')) return false;
    const version = ++state.version;
    $('errorPanel').hidden = true; $('loadingPanel').hidden = false; $('matchVideo').pause();
    try {
      const detail = await getJSON('/api/match/points/' + encodeURIComponent(pid));
      if (version !== state.version) return false;
      renderPoint(detail); return true;
    } catch (error) {
      if (version === state.version) { $('errorPanel').textContent = error.message; $('errorPanel').hidden = false; }
      return false;
    } finally { if (version === state.version) $('loadingPanel').hidden = true; }
  }
  function step(delta) {
    const list = state.points.filter(p => p.segmentation_status === 'confirmed');
    const i = list.findIndex(p => p.point_id === state.detail?.point_id);
    const next = list[i + delta]; if (next) return loadPoint(next.point_id);
    return Promise.resolve(false);
  }
  async function start() {
    $('searchInput').addEventListener('input', renderList);
    for (const id of ['setFilter', 'stateFilter', 'agreementFilter']) $(id).addEventListener('change', renderList);
    for (const id of ['evServer', 'evWinner', 'evFinish', 'evServeAttempts']) $(id).addEventListener('change', onChange);
    for (const id of ['evShotCount', 'commentaryInput', 'reviewerInput', 'reviewComment']) $(id).addEventListener('input', onChange);
    for (const [, id] of CHECKS) $(id).addEventListener('change', onChange);
    $('addShotButton').addEventListener('click', addShot); $('removeShotButton').addEventListener('click', removeShot); $('fillCountButton').addEventListener('click', fillCount);
    $('checkEventsButton').addEventListener('click', checkEvents); $('useDraftButton').addEventListener('click', useDraft); $('useAiButton').addEventListener('click', useAi);
    $('saveButton').addEventListener('click', saveProgress); $('completeButton').addEventListener('click', completeReview); $('reopenButton').addEventListener('click', reopenReview);
    $('exportButton').addEventListener('click', exportData);
    $('playPointButton').addEventListener('click', playPoint); $('playPostButton').addEventListener('click', playWithPost); $('replayEndButton').addEventListener('click', replayEnd);
    $('prevPointButton').addEventListener('click', () => step(-1)); $('nextPointButton').addEventListener('click', () => step(1));
    $('speedSelect').addEventListener('change', () => { $('matchVideo').playbackRate = Number($('speedSelect').value) || 1; });
    $('matchVideo').addEventListener('timeupdate', onTimeUpdate);
    if (typeof window.addEventListener === 'function') window.addEventListener('beforeunload', event => { if (isDirty()) { event.preventDefault(); event.returnValue = ''; } });
    $('matchVideo').addEventListener('error', () => { $('videoStatus').textContent = '영상 재생에 문제가 있습니다. 새로고침하거나 다른 브라우저에서 확인하세요.'; });
    $('matchVideo').addEventListener('loadedmetadata', () => {
      const v = $('matchVideo'); const d = state.detail;
      if (d && Math.abs(v.currentTime - d.start_seconds) > 0.5) { try { v.currentTime = d.start_seconds; } catch (e) { /* 무시 */ } }
      $('videoStatus').textContent = `원본 세트 영상 ${Number.isFinite(v.duration) ? (v.duration / 60).toFixed(1) + '분' : ''} 중 이 포인트 위치로 이동했습니다. ‘포인트 처음부터’를 누르면 경기 구간 끝에서 자동으로 멈춥니다.`;
      onTimeUpdate();
    });
    try {
      const points = await refreshOverview(); refreshExports();
      const requested = new URL(window.location.href).searchParams.get('point');
      const confirmed = points.filter(p => p.segmentation_status === 'confirmed');
      const initial = points.some(p => p.point_id === requested) ? requested : (confirmed.find(p => !p.confirmed) || confirmed[0])?.point_id;
      if (!initial) throw new Error('등록된 포인트가 없습니다.');
      await loadPoint(initial); return true;
    } catch (error) { $('errorPanel').textContent = error.message; $('errorPanel').hidden = false; $('loadingPanel').hidden = true; return false; }
  }
  const app = { start, loadPoint, addShot, removeShot, fillCount, checkEvents, useDraft, useAi, saveProgress, completeReview, reopenReview, exportData, isDirty,
    playPoint, playWithPost, replayEnd, step, rows: () => state.rows,
    snapshot: () => ({ selected: state.detail?.point_id, state: state.detail?.state, editable: state.detail?.editable, total: state.points.length,
      dirty: isDirty(), preview: state.preview, aiUsed: state.aiUsed, stopAt: state.stopAt }) };
  window.TennisMatchApp = app;
  app.ready = start();
})();
