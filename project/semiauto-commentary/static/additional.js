(function () {
  'use strict';
  // 추가 영상 검수 화면. 기존 app.js(18개 화면)와 독립적이며 /api/additional/* 만 사용한다.
  const $ = id => document.getElementById(id);
  const POSITIONS = ['위쪽', '아래쪽'];
  const RALLY = ['위너', '네트 실수', '아웃'];
  const SERVE_ONLY = ['서브 에이스', '서비스 위너'];
  const CHECKS = [['server', 'checkServer'], ['shots', 'checkShots'], ['winner', 'checkWinner'], ['finish', 'checkFinish'], ['commentary', 'checkCommentary']];
  const state = { clips: [], detail: null, rows: [], baseline: '', version: 0, busy: false, preview: null };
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
  const completed = () => state.detail?.state === 'completed';

  // ---------- 목록 ----------
  function renderList() {
    const search = $('searchInput').value.trim().toUpperCase();
    const filter = $('stateFilter').value; const candidate = $('candidateFilter').value;
    const visible = state.clips.filter(c => (c.clip_id.includes(search) || c.source_filename.toUpperCase().includes(search)) &&
      (filter === 'all' || c.state === filter) && (candidate === 'all' || c.filename_finish_candidate === candidate));
    $('clipList').replaceChildren(...visible.map(c => {
      const button = node('button', undefined, 'clip-item'); button.type = 'button'; button.dataset.clipId = c.clip_id;
      button.setAttribute('aria-current', String(state.detail?.clip_id === c.clip_id));
      const label = c.confirmed ? '검수 완료' : (c.state === 'in_progress' ? '입력 중' : '미입력');
      button.setAttribute('aria-label', `${c.clip_id}, ${c.source_filename}, ${c.state_label}`);
      const facts = c.confirmed ? `${c.finish_type} · ${c.point_winner} 득점` : `후보 ${c.filename_finish_candidate} (미확정)`;
      button.append(node('span', label, 'clip-state' + (c.confirmed ? '' : ' draft')), node('span', `${c.clip_id} · ${c.source_filename}`, 'clip-id'), node('span', facts, 'clip-meta'));
      button.addEventListener('click', () => loadClip(c.clip_id));
      return button;
    }));
    $('listEmpty').hidden = visible.length !== 0; $('countAll').textContent = String(visible.length);
  }
  function renderProgress(p) {
    $('addCounts').textContent = `검수 완료 ${p.completed} · 입력 중 ${p.in_progress} · 미입력 ${p.not_started}`;
    $('addProgressText').textContent = `${p.completed} / ${p.total}`;
    $('addProgressBar').max = p.total; $('addProgressBar').value = p.completed; $('addProgressBar').textContent = `${p.completed} / ${p.total}`;
    $('addProgressDetail').textContent = '파일명 후보: ' + Object.entries(p.by_candidate).map(([k, v]) => `${k} ${v}`).join(' · ');
    if ($('candidateFilter').children.length <= 1) {
      for (const k of Object.keys(p.by_candidate)) { const o = node('option', `후보: ${k}`); o.value = k; $('candidateFilter').append(o); }
    }
  }
  async function refreshOverview() {
    const [summary, clips] = await Promise.all([getJSON('/api/summary'), getJSON('/api/additional/clips')]);
    state.clips = clips; renderProgress(summary.additional_progress); renderList();
    return clips;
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
    $('removeShotButton').disabled = completed() || state.rows.length === 0;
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
    return { events: collectEvents(), commentary: $('commentaryInput').value.trim(), reviewer: $('reviewerInput').value.trim(), comment: $('reviewComment').value.trim(), checklist };
  }
  function isDirty() { return !!state.detail && !completed() && JSON.stringify(collectForm()) !== state.baseline; }
  function addShot() {
    if (completed()) return;
    const last = state.rows[state.rows.length - 1];
    const shot = last ? { player_position: last.player.value === '위쪽' ? '아래쪽' : (last.player.value === '아래쪽' ? '위쪽' : ''), shot: '' }
      : { player_position: $('evServer').value, shot: '서브' };
    state.rows.push(shotRow(shot)); renderRows(); onChange();
  }
  function removeShot() { if (completed() || !state.rows.length) return; state.rows.pop(); renderRows(); onChange(); }
  function fillCount() { if (completed()) return; $('evShotCount').value = String(state.rows.length); onChange(); }
  function updateVisibility() {
    const finish = $('evFinish').value; const detail = state.detail;
    const serveOnly = SERVE_ONLY.includes(finish); const double = finish === '더블폴트';
    $('serveAttemptsField').hidden = !serveOnly;
    $('rallyEditor').hidden = serveOnly || double;
    $('serveOnlyNote').hidden = !(serveOnly || double);
    $('serveOnlyNote').textContent = double ? '더블폴트: 서브 선수의 1차·2차 서브가 모두 폴트로 기록됩니다. 랠리 타구가 없으므로 타구 수는 0, 득점 선수는 리시브 선수입니다.'
      : (serveOnly ? `${finish}: 서브 한 번으로 끝난 포인트입니다. 타구 수는 1, 득점 선수는 서브 선수입니다. ${finish === '서비스 위너' ? '리시버가 공을 건드렸지만 제대로 돌려보내지 못한 경우입니다.' : '리시버가 공을 건드리지 못한 경우입니다.'}` : '');
    const candidate = detail?.filename_finish_candidate;
    const mismatch = !!finish && !!candidate && finish !== candidate;
    $('candidateNotice').hidden = !mismatch;
    $('candidateNotice').textContent = mismatch ? `파일명 후보(${candidate})와 다른 종료 방식(${finish})을 선택했습니다. 검수 의견에 확인 근거를 적어야 검수 완료할 수 있습니다.` : '';
  }
  function clientBlockers() {
    if (!state.detail || completed()) return [];
    const out = []; const f = collectForm();
    if (!state.preview || state.preview.key !== JSON.stringify(f.events)) out.push('‘입력 확인’으로 이벤트를 검증하세요.');
    else if (!state.preview.valid) out.push('이벤트 입력에 모순이 있습니다.');
    if (!f.commentary) out.push('해설을 입력하세요.');
    if (!f.reviewer) out.push('검수자를 입력하세요.');
    if (!Object.values(f.checklist).every(Boolean)) out.push('체크리스트 5개 항목을 모두 확인하세요.');
    const finish = f.events.finish_type;
    if (finish && finish !== state.detail.filename_finish_candidate && !f.comment) out.push('파일명 후보와 다르므로 검수 의견을 입력하세요.');
    return out;
  }
  function updateButtons() {
    const done = completed(); const blockers = clientBlockers();
    $('completeButton').disabled = done || state.busy || blockers.length > 0;
    $('saveButton').disabled = done || state.busy;
    $('blockers').textContent = done ? '' : blockers.join(' ');
    $('dirtyNotice').hidden = !isDirty();
    $('charCount').textContent = String($('commentaryInput').value.trim().length);
    const fresh = state.preview && state.preview.key === JSON.stringify(collectEvents());
    $('validBadge').textContent = done ? '검수 완료' : (fresh ? (state.preview.valid ? '입력 정합성 통과 · 미확정' : '모순 있음') : '확인 전');
    $('validBadge').className = 'pill ' + (done ? 'reviewed' : (fresh && state.preview.valid ? 'neutral' : 'draft'));
    $('useDraftButton').disabled = done || !(fresh && state.preview.valid && state.preview.template_draft);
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
    if (!state.detail) return null;
    const cid = state.detail.clip_id; const events = collectEvents(); const key = JSON.stringify(events);
    try {
      const result = await postJSON('/api/additional/clips/' + encodeURIComponent(cid) + '/preview', { events });
      if (state.detail?.clip_id !== cid) return null;
      showPreview(result, key); return result;
    } catch (error) {
      if (state.detail?.clip_id === cid) { state.preview = null; $('eventProblems').hidden = false; $('eventProblems').textContent = error.message; $('eventSummary').textContent = ''; updateButtons(); }
      return null;
    }
  }
  function useDraft() {
    if (completed() || !state.preview?.template_draft) return;
    if ($('commentaryInput').value.trim() && !ask('작성 중인 해설을 이벤트 기반 초안으로 바꿀까요?')) return;
    $('commentaryInput').value = state.preview.template_draft; updateButtons();
  }

  // ---------- 저장 ----------
  async function save(action) {
    if (!state.detail || state.busy) return false;
    const cid = state.detail.clip_id;
    const payload = action === 'reopen' ? { action, base_revision: state.detail.revision } : { action, base_revision: state.detail.revision, ...collectForm() };
    state.busy = true; updateButtons();
    try {
      const detail = await postJSON('/api/additional/clips/' + encodeURIComponent(cid) + '/save', payload);
      if (state.detail?.clip_id === cid) {
        renderDetail(detail);
        $('saveStatus').textContent = action === 'complete' ? '검수 완료로 저장했습니다.' : (action === 'reopen' ? '검수 완료를 취소했습니다. 다시 수정할 수 있습니다.' : '진행 상황을 저장했습니다. (아직 검수 완료 아님)');
      }
      await refreshOverview(); return true;
    } catch (error) {
      if (state.detail?.clip_id === cid) $('saveStatus').textContent = error.message;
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
      const result = await postJSON('/api/additional/export', {}); const c = result.counts;
      $('exportStatus').textContent = `저장 완료: ${result.export_name} · 전체 ${c.total_records}행 중 학습·평가 포함 ${c.eligible_for_training_evaluation}행(기존 ${c.eligible_original_18} + 추가 ${c.eligible_additional}) · 미검수 제외 ${c.excluded_unreviewed}행`;
      const labels = { 'tennis_commentary_combined_reviewed.jsonl': '검수 완료 JSONL', 'unreviewed_excluded.jsonl': '제외 목록', 'combined_review_export.xlsx': 'Excel', 'combined_review_export.csv': 'CSV', 'manifest.json': 'manifest' };
      $('exportLinks').replaceChildren(...Object.entries(result.files).map(([name, href]) => { const a = node('a', labels[name] || name); a.href = href; a.setAttribute('download', ''); return a; }));
      $('exportLinks').hidden = false; return result;
    } catch (error) { $('exportStatus').textContent = error.message; return null; }
    finally { $('exportButton').disabled = false; }
  }

  // ---------- 화면 ----------
  function renderDetail(detail) {
    state.detail = detail; const done = detail.state === 'completed'; const ev = detail.events;
    $('pointId').textContent = detail.clip_id; $('fileName').textContent = `원본 파일 ${detail.source_filename}`;
    $('candidateBadge').textContent = `파일명 후보: ${detail.filename_finish_candidate}` + (done ? '' : ' · 미확정');
    $('stateBadge').textContent = detail.state_label; $('stateBadge').className = 'pill ' + (done ? 'reviewed' : 'draft');
    $('unconfirmedNotice').hidden = done;
    $('evServer').value = ev.server_position || ''; $('evWinner').value = ev.point_winner || ''; $('evFinish').value = ev.finish_type || '';
    $('evShotCount').value = ev.shot_count ?? ''; $('evServeAttempts').value = ev.serve_attempts ? String(ev.serve_attempts) : '';
    state.rows = ev.shots.map(shotRow); renderRows();
    $('commentaryInput').value = detail.commentary || ''; $('reviewerInput').value = detail.reviewer || ''; $('reviewComment').value = detail.comment || '';
    for (const [key, id] of CHECKS) $(id).checked = Boolean(detail.checklist[key]);
    for (const id of ['evServer', 'evWinner', 'evFinish', 'evShotCount', 'evServeAttempts', 'commentaryInput', 'reviewerInput', 'reviewComment', ...CHECKS.map(c => c[1])]) $(id).disabled = done;
    for (const r of state.rows) { r.player.disabled = done; r.input.disabled = done; }
    for (const id of ['addShotButton', 'fillCountButton', 'checkEventsButton']) $(id).disabled = done;
    $('saveButton').hidden = done; $('completeButton').hidden = done; $('reopenButton').hidden = !done;
    $('saveStatus').textContent = done ? `${detail.reviewer} · ${when(detail.completed_at)} 검수 완료` : (detail.updated_at ? `마지막 저장 ${when(detail.updated_at)}` : '아직 저장된 입력이 없습니다.');
    state.baseline = JSON.stringify(collectForm());
    showPreview({ valid: detail.events_valid, problems: detail.state === 'not_started' ? [] : detail.problems, record: detail.record, error_position: detail.error_position, template_draft: detail.template_draft }, JSON.stringify(collectEvents()));
    if (detail.state === 'not_started') { state.preview = null; $('eventSummary').textContent = ''; }
    onChange();
  }
  function renderClip(detail) {
    renderDetail(detail);
    $('matchVideo').src = detail.video_url; $('matchVideo').load();
    $('videoLink').href = detail.video_url; $('originalVideoLink').href = detail.original_video_url;
    $('videoMeta').textContent = `${detail.playback_format} · ${(detail.video_bytes / 1048576).toFixed(1)} MB · SHA-256 ${detail.video_sha256.slice(0, 12)}… (업로드 검증값과 일치)`;
    $('videoStatus').textContent = '재생 버튼으로 영상을 확인하세요. 원본 파일을 그대로 재생합니다.';
    $('pointPanel').hidden = false; renderList();
    const url = new URL(window.location.href); url.searchParams.set('clip', detail.clip_id);
    window.history.replaceState(null, '', url.pathname + url.search);
  }
  async function loadClip(cid) {
    if (state.detail && state.detail.clip_id !== cid && isDirty() && !ask('저장하지 않은 입력이 있습니다. 저장하지 않고 다른 영상으로 이동할까요?')) return false;
    const version = ++state.version;
    $('errorPanel').hidden = true; $('pointPanel').hidden = true; $('loadingPanel').hidden = false; $('matchVideo').pause();
    try {
      const detail = await getJSON('/api/additional/clips/' + encodeURIComponent(cid));
      if (version !== state.version) return false;
      renderClip(detail); return true;
    } catch (error) {
      if (version === state.version) { $('errorPanel').textContent = error.message; $('errorPanel').hidden = false; }
      return false;
    } finally { if (version === state.version) $('loadingPanel').hidden = true; }
  }
  async function start() {
    $('searchInput').addEventListener('input', renderList);
    $('stateFilter').addEventListener('change', renderList); $('candidateFilter').addEventListener('change', renderList);
    for (const id of ['evServer', 'evWinner', 'evFinish', 'evServeAttempts']) $(id).addEventListener('change', onChange);
    for (const id of ['evShotCount', 'commentaryInput', 'reviewerInput', 'reviewComment']) $(id).addEventListener('input', onChange);
    for (const [, id] of CHECKS) $(id).addEventListener('change', onChange);
    $('addShotButton').addEventListener('click', addShot); $('removeShotButton').addEventListener('click', removeShot); $('fillCountButton').addEventListener('click', fillCount);
    $('checkEventsButton').addEventListener('click', checkEvents); $('useDraftButton').addEventListener('click', useDraft);
    $('saveButton').addEventListener('click', saveProgress); $('completeButton').addEventListener('click', completeReview); $('reopenButton').addEventListener('click', reopenReview);
    $('exportButton').addEventListener('click', exportData);
    if (typeof window.addEventListener === 'function') window.addEventListener('beforeunload', event => { if (isDirty()) { event.preventDefault(); event.returnValue = ''; } });
    $('matchVideo').addEventListener('error', () => { $('videoStatus').textContent = '영상 재생에 문제가 있습니다. 새 창에서 열거나 원본을 받아 확인하세요.'; });
    $('matchVideo').addEventListener('loadedmetadata', () => {
      const duration = $('matchVideo').duration;
      $('videoStatus').textContent = Number.isFinite(duration) ? `영상 길이 ${duration.toFixed(1)}초 · 재생·탐색하며 이벤트를 확인하세요.` : '영상이 준비되었습니다.';
    });
    try {
      const clips = await refreshOverview();
      const requested = new URL(window.location.href).searchParams.get('clip');
      const initial = clips.some(c => c.clip_id === requested) ? requested : (clips.find(c => !c.confirmed) || clips[0])?.clip_id;
      if (!initial) throw new Error('등록된 추가 영상이 없습니다.');
      await loadClip(initial); return true;
    } catch (error) { $('errorPanel').textContent = error.message; $('errorPanel').hidden = false; $('loadingPanel').hidden = true; return false; }
  }
  const app = { start, loadClip, addShot, removeShot, fillCount, checkEvents, useDraft, saveProgress, completeReview, reopenReview, exportData, isDirty,
    rows: () => state.rows, snapshot: () => ({ selected: state.detail?.clip_id, state: state.detail?.state, total: state.clips.length, dirty: isDirty(), preview: state.preview }) };
  window.TennisAdditionalApp = app;
  app.ready = start();
})();
