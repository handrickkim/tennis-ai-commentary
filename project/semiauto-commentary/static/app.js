(function () {
  'use strict';
  const $ = id => document.getElementById(id);
  const state = { clips: [], detail: null, selectionVersion: 0, busy: false, editor: null };
  const POSITIONS = ['위쪽', '아래쪽'];
  const CHECKS = [['server', 'checkServer'], ['shots', 'checkShots'], ['winner', 'checkWinner'], ['finish', 'checkFinish'], ['commentary', 'checkCommentary']];
  const MAX_COMMENTARY = 1000;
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

  // ---------- unsaved-change tracking ----------
  function commentaryDirty() {
    return !!state.detail && $('finalText').value.trim() !== state.detail.current_commentary.text;
  }
  function reviewDirty() {
    const review = state.detail?.review;
    if (!review || !review.reviewable || review.state === 'completed') return false;
    return CHECKS.some(([key, id]) => Boolean($(id).checked) !== Boolean(review.checklist[key])) ||
      $('reviewerInput').value.trim() !== (review.reviewer || '') || $('reviewComment').value.trim() !== (review.comment || '');
  }
  function editorDirty() { return !!state.editor && JSON.stringify(collectProposal()) !== state.editor.initial; }
  function isDirty() { return commentaryDirty() || reviewDirty() || editorDirty(); }
  function updateEditorState() {
    const value = $('finalText').value;
    $('charCount').textContent = String(value.trim().length);
    $('dirtyNotice').hidden = !commentaryDirty();
    updateCompleteButton();
  }

  // ---------- list / progress ----------
  function stateLabel(c) {
    if (c.review_state === 'original_reviewed') return '검수 완료';
    if (c.review_state === 'completed') return '앱 검수 완료';
    return c.review_state === 'in_progress' ? '검수 중' : '미검수';
  }
  function renderList() {
    const search = $('searchInput').value.trim().toUpperCase();
    const filter = $('reviewFilter').value;
    const visible = state.clips.filter(c => c.clip_id.includes(search) &&
      (filter === 'all' || (filter === 'reviewed' ? c.effective_reviewed : !c.effective_reviewed)));
    const buttons = visible.map(c => {
      const button = node('button', undefined, 'clip-item');
      button.type = 'button'; button.dataset.clipId = c.clip_id;
      button.setAttribute('aria-current', String(state.detail?.clip_id === c.clip_id));
      button.setAttribute('aria-label', `${c.clip_id}, ${c.review_label}, ${c.finish_type || '종료 확인 필요'}${c.has_edit ? ', 해설 수정됨' : ''}`);
      const extra = [c.has_edit ? '해설 수정' : '', c.open_issue_count ? `불일치 ${c.open_issue_count}` : ''].filter(Boolean).join(' · ');
      button.append(node('span', stateLabel(c), 'clip-state' + (c.effective_reviewed ? '' : ' draft')),
        node('span', c.clip_id, 'clip-id'),
        node('span', `${c.finish_type || '종료 확인 필요'} · ${c.point_winner || '미상'} 득점${extra ? ' · ' + extra : ''}`, 'clip-meta'));
      button.addEventListener('click', () => loadPoint(c.clip_id));
      return button;
    });
    $('clipList').replaceChildren(...buttons); $('listEmpty').hidden = visible.length !== 0;
    $('countAll').textContent = String(visible.length);
  }
  function renderProgress(p) {
    $('datasetCounts').textContent = `검수 완료 ${p.effective_reviewed} · 미검수 ${p.effective_draft}`;
    $('reviewProgressText').textContent = `${p.review_completed} / ${p.review_targets}`;
    $('reviewProgressBar').max = p.review_targets; $('reviewProgressBar').value = p.review_completed;
    $('reviewProgressBar').textContent = `${p.review_completed} / ${p.review_targets}`;
    $('progressDetail').textContent = `원본 검수 ${p.original_reviewed}개 · 앱 검수 ${p.review_completed}개 · 남은 초안 ${p.review_remaining}개 · 수정 해설 ${p.edited_commentaries}개` +
      (p.open_issues ? ` · 미해결 불일치 ${p.open_issues}건` : '');
  }
  async function refreshOverview() {
    const [summary, clips] = await Promise.all([getJSON('/api/summary'), getJSON('/api/clips')]);
    state.clips = clips; renderProgress(summary.review_progress); renderList();
    const extra = summary.additional_progress; const link = $('additionalLink');  // 추가 영상 기능이 있는 서버에서만 표시
    link.hidden = !extra; if (extra) link.textContent = `추가 영상 ${extra.total}개 검수 (완료 ${extra.completed}) →`;
    const mp = summary.match_progress; const mlink = $('matchLink');  // 원본 경기 포인트 검수 기능이 있는 서버에서만 표시
    if (mlink) { mlink.hidden = !mp; if (mp) mlink.textContent = `경기 포인트 ${mp.total}개 검수 (완료 ${mp.completed}) →`; }
    return clips;
  }

  // ---------- commentary editor ----------
  function renderTemplate(detail) {
    const template = detail.template; const current = detail.current_commentary;
    const edited = current.source === 'user_edit';
    $('finalText').value = current.text;
    $('finalHeading').textContent = (detail.effective_reviewed ? '최종 해설' : '초안 해설') + (edited ? ' · 사용자 수정본' : ' · 규칙 템플릿');
    $('templateUseBadge').textContent = template.status === 'blocked' || template.status === 'needs_confirmation' ? '확인 필요' : (detail.effective_reviewed ? '최종 사용' : '미검수 초안');
    $('templateUseBadge').className = 'pill ' + (detail.effective_reviewed && !template.validation.errors.length && !template.validation.warnings.length ? 'template-tag' : 'draft');
    $('commentarySourceBadge').textContent = edited ? '사용자 수정본 (저장됨)' : '자동 생성 템플릿';
    $('commentarySourceBadge').className = 'pill ' + (edited ? 'edited-tag' : 'template-tag');
    $('commentarySavedAt').textContent = edited ? `저장 ${when(current.saved_at)}` + (current.template_changed_since_edit ? ' · 저장 이후 템플릿이 바뀌었습니다' : '') : '';
    $('editBadge').hidden = !edited;
    const terms = current.conflict_terms || [];
    $('reconfirmNotice').hidden = !current.needs_reconfirm;
    $('reconfirmNotice').textContent = current.needs_reconfirm
      ? '이벤트가 수정되었습니다. 저장된 수정 해설이 새 이벤트와 맞는지 확인한 뒤 다시 ‘수정 내용 저장’을 누르거나 템플릿으로 되돌리세요.' + (terms.length ? ` 이벤트와 맞지 않을 수 있는 표현: ${terms.join(', ')}` : '') : '';
    $('resetEditButton').disabled = !edited;
    $('templateDetails').hidden = !edited; $('templateText').textContent = template.text;
    $('copyPrefixNote').textContent = current.copy_prefix ? `복사할 때 앞에 ${current.copy_prefix.trim()} 표시가 붙습니다` : '복사할 때 상태 표시 없음';
    const issues = [...template.validation.errors, ...template.validation.warnings];
    $('validationPanel').hidden = issues.length === 0;
    $('validationPanel').textContent = issues.join('\n');
    $('templateProvenance').textContent = detail.effective_reviewed
      ? '검수 완료 이벤트 기반 문장 · 해설 수정·저장은 검수 상태를 바꾸지 않습니다. Qwen 출력은 자동 반영하지 않습니다.'
      : '미검수 데이터 기반 초안 · 복사할 때도 초안 표시가 유지됩니다. 확정 정답으로 사용하지 않습니다.';
    $('copyStatus').textContent = '';
    updateEditorState();
  }
  async function saveEdit() {
    if (!state.detail || state.busy) return;
    const text = $('finalText').value.trim();
    if (!text) { $('copyStatus').textContent = '해설을 입력해 주세요. 공백만 저장할 수 없습니다.'; return; }
    if (text.length > MAX_COMMENTARY) { $('copyStatus').textContent = `해설이 너무 깁니다. 최대 ${MAX_COMMENTARY}자입니다.`; return; }
    await mutate('/api/clips/' + encodeURIComponent(state.detail.clip_id) + '/commentary', { text }, 'copyStatus',
      d => d.current_commentary.source === 'user_edit' ? '수정 내용을 저장했습니다.' : '템플릿과 같은 문장이므로 자동 생성 템플릿을 사용합니다.', { reviewForm: true });
  }
  async function resetEdit() {
    if (!state.detail || state.busy) return;
    if (state.detail.current_commentary.source !== 'user_edit') { renderTemplate(state.detail); return; }
    if (!ask('저장된 수정본을 지우고 자동 생성 템플릿으로 되돌릴까요?')) return;
    await mutate('/api/clips/' + encodeURIComponent(state.detail.clip_id) + '/commentary/reset', {}, 'copyStatus', () => '자동 생성 템플릿으로 되돌렸습니다.', { reviewForm: true });
  }
  async function copyFinal() {
    if (!state.detail) return;
    const cid = state.detail.clip_id; const text = state.detail.current_commentary.copy_prefix + $('finalText').value.trim();
    try {
      if (window.navigator.clipboard?.writeText) await window.navigator.clipboard.writeText(text);
      else { $('finalText').focus(); $('finalText').select(); if (!document.execCommand('copy')) throw new Error('복사 실패'); }
      if (state.detail?.clip_id === cid) $('copyStatus').textContent = '해설을 복사했습니다.' + (commentaryDirty() ? ' (저장하지 않은 수정 내용 포함)' : '');
    } catch (_) {
      if (state.detail?.clip_id === cid) {
        $('finalText').focus(); $('finalText').select();
        $('copyStatus').textContent = '자동 복사가 제한되어 있습니다. 선택된 문장을 Ctrl+C로 복사하세요.';
      }
    }
  }
  async function regenerate() {
    if (!state.detail) return;
    if (commentaryDirty() && !ask('저장하지 않은 수정 내용이 사라집니다. 계속할까요?')) return;
    const cid = state.detail.clip_id; $('generateButton').disabled = true;
    try {
      const detail = await getJSON('/api/clips/' + encodeURIComponent(cid));
      if (state.detail?.clip_id !== cid) return;
      state.detail = detail; renderTemplate(detail); renderReview(detail);
      $('copyStatus').textContent = detail.current_commentary.source === 'user_edit'
        ? '저장된 수정본을 표시합니다. 자동 생성 문장은 ‘템플릿으로 되돌리기’로 복원할 수 있습니다.'
        : '규칙 기반 템플릿 해설을 생성했습니다.';
    } catch (error) { $('copyStatus').textContent = error.message; }
    finally { $('generateButton').disabled = false; }
  }

  // ---------- review ----------
  function clientBlockers() {
    const review = state.detail?.review; const out = [];
    if (!review || !review.reviewable || review.state === 'completed') return out;
    if (!CHECKS.every(([, id]) => $(id).checked)) out.push('체크리스트 5개 항목을 모두 확인하세요.');
    if (!$('reviewerInput').value.trim()) out.push('검수자 이름을 입력하세요.');
    if (review.open_issue_count) out.push(`미해결 경기 정보 불일치 ${review.open_issue_count}건을 먼저 해결하세요.`);
    if (state.detail.template.validation.errors.length) out.push('입력 이벤트 검증 오류가 있습니다.');
    if (commentaryDirty()) out.push('해설 수정 내용을 먼저 저장하거나 되돌리세요.');
    if (state.detail.current_commentary.needs_reconfirm) out.push('이벤트 수정 후 사용자 수정 해설을 다시 확인·저장하세요.');
    return out;
  }
  function updateCompleteButton() {
    const blockers = clientBlockers();
    const review = state.detail?.review;
    $('completeReviewButton').disabled = !review || review.state === 'completed' || blockers.length > 0 || state.busy;
    $('reviewBlockers').textContent = review?.state === 'completed' ? '' : blockers.join(' ');
  }
  function renderReview(detail) {
    const review = detail.review; const completed = review.state === 'completed';
    $('reviewStateBadge').textContent = review.label;
    $('reviewStateBadge').className = 'pill ' + (review.effective_reviewed ? 'reviewed' : 'draft');
    $('reviewOriginalNote').hidden = review.reviewable;
    $('reviewPanel').hidden = !review.reviewable;
    if (review.reviewable) {
      $('reviewCommentary').textContent = detail.current_commentary.text;
      $('reviewCommentarySource').textContent = detail.current_commentary.source === 'user_edit' ? '(사용자 수정본)' : '(자동 생성 템플릿)';
      $('reviewCommentaryWarning').hidden = !review.commentary_changed_after_review;
      $('reviewCommentaryWarning').textContent = review.commentary_changed_after_review
        ? '검수 완료 이후 해설이 변경되었습니다. 내보내기에는 검수 당시 문장이 데이터셋 해설로 남습니다. 다시 확인하려면 검수 완료를 취소하세요.' : '';
      $('originalCommentary').textContent = detail.original_commentary || '(원본 초안 해설 없음)';
      for (const [key, id] of CHECKS) { $(id).checked = Boolean(review.checklist[key]); $(id).disabled = completed; }
      $('reviewerInput').value = review.reviewer || ''; $('reviewerInput').disabled = completed;
      $('reviewComment').value = review.comment || ''; $('reviewComment').disabled = completed;
      $('saveReviewButton').hidden = completed; $('completeReviewButton').hidden = completed; $('reopenReviewButton').hidden = !completed;
      $('reviewStatus').textContent = completed ? `${review.reviewer} · ${when(review.completed_at)} 검수 완료` : '';
    }
    renderIssues(detail);
    updateCompleteButton();
  }
  function reviewPayload(action) {
    const checklist = {}; for (const [key, id] of CHECKS) checklist[key] = Boolean($(id).checked);
    return { action, checklist, reviewer: $('reviewerInput').value, comment: $('reviewComment').value, commentary_seen: state.detail.current_commentary.text };
  }
  async function saveReview() {
    if (!state.detail?.review.reviewable) return;
    await mutate('/api/clips/' + encodeURIComponent(state.detail.clip_id) + '/review', reviewPayload('save'), 'reviewStatus', () => '검수 진행 상황을 저장했습니다. (아직 검수 완료 아님)', { editor: true });
  }
  async function completeReview() {
    if (!state.detail?.review.reviewable) return;
    const blockers = clientBlockers();
    if (blockers.length) { $('reviewBlockers').textContent = blockers.join(' '); return; }
    await mutate('/api/clips/' + encodeURIComponent(state.detail.clip_id) + '/review', reviewPayload('complete'), 'reviewStatus', () => '검수 완료로 처리했습니다.', { editor: true });
  }
  async function reopenReview() {
    if (!state.detail?.review.reviewable) return;
    if (!ask('검수 완료를 취소하고 다시 검수 중 상태로 돌릴까요?')) return;
    await mutate('/api/clips/' + encodeURIComponent(state.detail.clip_id) + '/review', { action: 'reopen' }, 'reviewStatus', () => '검수 완료를 취소했습니다.', { editor: true });
  }

  // ---------- event mismatch reports ----------
  function renderIssues(detail) {
    const items = detail.issues.map(issue => {
      const li = node('li', undefined, 'issue ' + (issue.status === 'open' ? 'open' : 'resolved'));
      const resolvedLabel = issue.status === 'resolved_correction_applied' ? `해결(수정 적용 r${issue.override_revision})` : '해결(원본 확인)';
      li.append(node('strong', `${issue.status === 'open' ? '미해결' : resolvedLabel} · ${issue.field_label}`));
      const parts = [];
      if (issue.proposed_value) parts.push(`제안: ${issue.proposed_value}`);
      if (issue.note) parts.push(`설명: ${issue.note}`);
      parts.push(when(issue.created_at));
      if (issue.resolution_note) parts.push(`해결 메모: ${issue.resolution_note}`);
      li.append(node('span', parts.join(' · '), 'small'));
      if (issue.status === 'open') {
        const button = node('button', '원본이 맞음 · 해결', 'button secondary small-button'); button.type = 'button';
        button.addEventListener('click', () => resolveIssue(issue.id));
        li.append(button);
        if (detail.events_editable === true) {
          const fix = node('button', '수정 적용 · 해결', 'button primary small-button'); fix.type = 'button';
          fix.addEventListener('click', () => openEditor(issue.id));
          li.append(fix);
        }
      }
      return li;
    });
    if (!items.length) items.push(node('li', '기록된 불일치가 없습니다.', 'issue empty'));
    $('issueList').replaceChildren(...items);
  }
  async function addIssue() {
    if (!state.detail) return;
    const payload = { field: $('issueField').value, proposed_value: $('issueProposed').value.trim(), note: $('issueNote').value.trim() };
    if (!payload.proposed_value && !payload.note) { $('issueStatus').textContent = '수정 제안 또는 설명을 입력하세요.'; return; }
    const ok = await mutate('/api/clips/' + encodeURIComponent(state.detail.clip_id) + '/issues', payload, 'issueStatus',
      () => '불일치를 기록했습니다. 해결 전까지 검수 완료할 수 없습니다.', { editor: true, reviewForm: true });
    if (ok) { $('issueProposed').value = ''; $('issueNote').value = ''; }
  }
  async function resolveIssue(issueId, note) {
    if (!state.detail) return;
    if (note === undefined) note = typeof window.prompt === 'function' ? window.prompt('해결 메모를 입력하세요 (예: 영상 재확인 결과 원본 이벤트가 맞음)') : null;
    if (note === null) return;
    if (!String(note).trim()) { $('issueStatus').textContent = '해결 메모를 입력해야 합니다.'; return; }
    await mutate('/api/clips/' + encodeURIComponent(state.detail.clip_id) + '/issues/' + issueId + '/resolve', { note: String(note) }, 'issueStatus', () => '원본이 맞는 것으로 해결 처리했습니다.', { editor: true, reviewForm: true });
  }

  // ---------- shared mutation flow ----------
  async function mutate(path, payload, statusId, message, keep) {
    const cid = state.detail.clip_id; state.busy = true; updateCompleteButton();
    try {
      const detail = await postJSON(path, payload);
      if (state.detail?.clip_id === cid) { applyDetail(detail, keep); $(statusId).textContent = message(detail); }
      await refreshOverview();
      return true;
    } catch (error) {
      if (state.detail?.clip_id === cid) $(statusId).textContent = error.message;
      return false;
    } finally { state.busy = false; updateCompleteButton(); }
  }
  async function exportData() {
    $('exportButton').disabled = true; $('exportStatus').textContent = '내보내는 중입니다.';
    try {
      const result = await postJSON('/api/export', {});
      const p = result.progress;
      $('exportStatus').textContent = `저장 완료: ${result.export_name} (18개 · 원본 검수 ${p.original_reviewed} · 앱 검수 ${p.review_completed} · 초안 ${p.effective_draft})`;
      const labels = { 'review_export.xlsx': 'Excel', 'review_export.csv': 'CSV', 'tennis_commentary_reviewed.jsonl': 'JSONL', 'manifest.json': 'manifest' };
      $('exportLinks').replaceChildren(...Object.entries(result.files).map(([name, href]) => {
        const a = node('a', labels[name] || name); a.href = href; a.setAttribute('download', ''); return a;
      }));
      $('exportLinks').hidden = false;
      return result;
    } catch (error) { $('exportStatus').textContent = error.message; return null; }
    finally { $('exportButton').disabled = false; }
  }

  // ---------- point rendering ----------
  // keep.editor / keep.reviewForm: 다른 영역을 저장할 때 아직 저장하지 않은 입력을 지우지 않는다
  function applyDetail(detail, keep) {
    const same = state.detail?.clip_id === detail.clip_id;
    const editor = keep?.editor && same && commentaryDirty() ? $('finalText').value : null;
    const form = keep?.reviewForm && same && reviewDirty()
      ? { checks: CHECKS.map(([, id]) => Boolean($(id).checked)), reviewer: $('reviewerInput').value, comment: $('reviewComment').value } : null;
    state.detail = detail;
    applyDetailView(detail);
    if (editor !== null) { $('finalText').value = editor; updateEditorState(); }
    if (form && detail.review.reviewable && detail.review.state !== 'completed') {
      CHECKS.forEach(([, id], i) => { $(id).checked = form.checks[i]; });
      $('reviewerInput').value = form.reviewer; $('reviewComment').value = form.comment; updateCompleteButton();
    }
  }
  function applyDetailView(detail) {
    renderEvents(detail);
    $('pointId').textContent = detail.clip_id;
    $('reviewBadge').textContent = detail.review_label;
    $('reviewBadge').className = 'pill ' + (detail.effective_reviewed ? 'reviewed' : 'draft');
    $('longBadge').hidden = !detail.template.long_rally;
    $('draftNotice').hidden = detail.effective_reviewed;
    renderTemplate(detail); renderReview(detail);
  }
  function renderEvents(detail) {
    $('serverValue').textContent = detail.server_position ? `${detail.server_position} 선수` : '확인되지 않음';
    $('winnerValue').textContent = detail.point_winner ? `${detail.point_winner} 선수` : '확인되지 않음';
    $('finishValue').textContent = detail.finish_type || '확인되지 않음';
    $('errorFact').hidden = !['아웃', '네트 실수', '더블폴트'].includes(detail.finish_type);
    $('errorValue').textContent = detail.error_position ? `${detail.error_position} 선수` : '확인되지 않음';
    $('shotCountValue').textContent = detail.finish_type === '더블폴트'
      ? `서브 ${detail.serve_attempts ?? '미상'}회 · 랠리 ${detail.rally_shot_count ?? '미상'}구`
      : `${detail.shot_count ?? '미상'}구`;
    const override = detail.event_override || null;
    const changes = override ? override.changes_vs_original : [];
    const changedShots = new Map(changes.filter(c => c.field === 'shot_sequence').map(c => [c.index, c]));
    const rows = detail.shot_sequence.map((s, i) => {
      const tr = node('tr', undefined, changedShots.has(i + 1) ? 'changed' : '');
      const change = changedShots.get(i + 1);
      tr.append(node('td', s.attempt ? `${s.attempt}차 서브` : `${s.order ?? i + 1}구`),
        node('td', s.player_position ? `${s.player_position} 선수` : '확인되지 않음'),
        node('td', `${s.shot || '확인되지 않음'}${s.result ? ` · ${s.result}` : ''}${change ? ` (원본: ${change.before || '없음'})` : ''}`));
      return tr;
    });
    $('shotRows').replaceChildren(...rows);
    const active = !!override && changes.length > 0;
    $('overrideBadge').hidden = !active; $('overrideBadge').textContent = active ? `이벤트 수정 적용 r${override.revision}` : '';
    $('overrideDiff').hidden = !active;
    $('overrideDiffList').replaceChildren(...changes.map(diffItem));
    const last = override?.history?.[override.history.length - 1];
    $('overrideMeta').textContent = last ? `r${last.revision} · ${last.approver} 승인 · ${when(last.applied_at)} · 근거: ${last.note}` : '';
  }
  function fmt(value) { return value === null || value === undefined ? '(없음)' : (typeof value === 'object' ? JSON.stringify(value) : String(value)); }
  function diffItem(change) {
    const li = node('li'); li.append(node('span', `${change.label}: `), node('del', fmt(change.before)), node('span', ' → '), node('ins', fmt(change.after)));
    return li;
  }

  // ---------- approved event correction ----------
  function shotRow(shot, double) {
    const tr = node('tr'); const label = node('td');
    const player = node('select'); POSITIONS.forEach(p => { const o = node('option', p); o.value = p; player.append(o); });
    player.value = shot.player_position || '';
    const shotCell = node('td'); let input = null;
    if (double) shotCell.textContent = '서브 · 폴트';
    else { input = node('input'); input.type = 'text'; input.maxLength = 40; input.value = shot.shot || ''; input.addEventListener('input', onEditorChange); shotCell.append(input); }
    player.addEventListener('change', onEditorChange);
    const playerCell = node('td'); playerCell.append(player);
    tr.append(label, playerCell, shotCell);
    return { tr, label, player, input };
  }
  function renderEditorRows() {
    const ed = state.editor;
    ed.rows.forEach((r, i) => { r.label.textContent = ed.double ? `${i + 1}차 서브` : `${i + 1}구`; });
    $('editShotRows').replaceChildren(...ed.rows.map(r => r.tr));
    $('addShotButton').hidden = ed.double; $('removeShotButton').hidden = ed.double;
    $('removeShotButton').disabled = ed.rows.length <= 1;
  }
  function collectProposal() {
    const ed = state.editor; if (!ed) return null;
    return { server_position: $('editServer').value, point_winner: $('editWinner').value, finish_type: $('editFinish').value,
      shot_sequence: ed.rows.map(r => (ed.double ? { player_position: r.player.value } : { player_position: r.player.value, shot: r.input.value.trim() })) };
  }
  function openEditor(issueId) {
    const detail = state.detail; if (!detail || detail.events_editable !== true) return;
    const issue = detail.issues.find(i => i.id === issueId); if (!issue || issue.status !== 'open') return;
    const double = detail.finish_type === '더블폴트';
    state.editor = { issueId, double, rows: detail.shot_sequence.map(s => shotRow(s, double)), previewed: null, previewValid: false, initial: '' };
    $('editServer').value = detail.server_position || ''; $('editWinner').value = detail.point_winner || ''; $('editFinish').value = detail.finish_type || '';
    $('editFinish').disabled = double;
    renderEditorRows();
    $('editorIssueLabel').textContent = `· 불일치 기록: ${issue.field_label}${issue.note ? ' — ' + issue.note : ''}${issue.proposed_value ? ' (제안: ' + issue.proposed_value + ')' : ''}`;
    $('approverInput').value = $('reviewerInput').value.trim() || detail.review.reviewer || '';
    $('approvalNote').value = issue.note || ''; $('approvalCheck').checked = false;
    $('eventPreview').hidden = true; $('eventEditorStatus').textContent = '값을 고친 뒤 ‘변경 확인’을 누르세요.';
    state.editor.initial = JSON.stringify(collectProposal());
    $('eventEditor').hidden = false;
    if (typeof $('eventEditor').scrollIntoView === 'function') $('eventEditor').scrollIntoView({ block: 'nearest' });
    updateApplyButton();
  }
  function closeEditor() {
    state.editor = null; $('eventEditor').hidden = true; $('editShotRows').replaceChildren(); $('eventPreview').hidden = true;
  }
  function onEditorChange() {
    if (!state.editor) return;
    if (state.editor.previewed !== null && state.editor.previewed !== JSON.stringify(collectProposal())) {
      $('eventEditorStatus').textContent = '수정 내용이 바뀌었습니다. 다시 ‘변경 확인’을 누르세요.';
    }
    updateApplyButton();
  }
  function addShot() {
    const ed = state.editor; if (!ed || ed.double) return;
    const last = ed.rows[ed.rows.length - 1];
    ed.rows.push(shotRow({ player_position: last.player.value === '위쪽' ? '아래쪽' : '위쪽', shot: '' }, false));
    renderEditorRows(); onEditorChange();
  }
  function removeShot() {
    const ed = state.editor; if (!ed || ed.double || ed.rows.length <= 1) return;
    ed.rows.pop(); renderEditorRows(); onEditorChange();
  }
  function updateApplyButton() {
    const ed = state.editor;
    const ready = !!ed && ed.previewValid && ed.previewed === JSON.stringify(collectProposal()) &&
      $('approverInput').value.trim() !== '' && $('approvalNote').value.trim() !== '' && Boolean($('approvalCheck').checked) && !state.busy;
    $('applyEventsButton').disabled = !ready;
  }
  async function previewEvents() {
    const ed = state.editor; if (!ed) return null;
    const proposal = collectProposal(); const cid = state.detail.clip_id;
    try {
      const result = await postJSON('/api/clips/' + encodeURIComponent(cid) + '/events/preview', proposal);
      if (state.editor !== ed) return null;
      ed.previewed = JSON.stringify(proposal); ed.previewValid = result.valid;
      $('eventProblems').hidden = result.problems.length === 0; $('eventProblems').textContent = result.problems.join('\n');
      $('eventDiffList').replaceChildren(...(result.changes.length ? result.changes.map(diffItem) : [node('li', '현재 이벤트와 달라진 내용이 없습니다.')]));
      $('templateBeforeText').textContent = result.template_before;
      $('templateAfterText').textContent = result.template_after || '모순이 있어 템플릿을 만들 수 없습니다.';
      const c = result.commentary;
      $('commentaryImpact').textContent = c.note + (c.conflict_terms.length ? ` 저장된 수정 해설에서 확인할 표현: ${c.conflict_terms.join(', ')}` : '') +
        (result.review_reset ? ' 적용하면 검수 체크리스트가 초기화되어 다시 검수해야 합니다.' : '');
      $('eventPreview').hidden = false;
      $('eventEditorStatus').textContent = result.valid ? '변경 확인 완료. 승인자·근거를 입력하고 승인 체크 후 적용하세요.'
        : (result.changed ? '모순이 있어 적용할 수 없습니다. 값을 고친 뒤 다시 확인하세요.' : '달라진 내용이 없습니다. 원본이 맞다면 ‘원본이 맞음 · 해결’을 사용하세요.');
      return result;
    } catch (error) { $('eventEditorStatus').textContent = error.message; ed.previewValid = false; return null; }
    finally { updateApplyButton(); }
  }
  async function applyEvents() {
    const ed = state.editor; if (!ed) return false;
    updateApplyButton(); if ($('applyEventsButton').disabled) return false;
    if (!ask('영상을 재확인한 이벤트 수정을 적용하고 이 불일치 기록을 해결 처리할까요? 원본 JSONL은 바뀌지 않습니다.')) return false;
    const payload = { proposal: collectProposal(), issue_ids: [ed.issueId], approver: $('approverInput').value.trim(), note: $('approvalNote').value.trim(), approved: true, base_revision: state.detail.event_revision ?? 0 };
    const ok = await mutate('/api/clips/' + encodeURIComponent(state.detail.clip_id) + '/events/apply', payload, 'issueStatus',
      d => '이벤트 수정을 적용하고 불일치를 해결했습니다.' + (d.current_commentary.source === 'user_edit' ? ' 저장된 수정 해설은 그대로 두었으니 다시 확인해 주세요.' : ' 템플릿 해설을 새 이벤트로 다시 생성했습니다.'), { editor: true });
    if (ok) closeEditor(); else $('eventEditorStatus').textContent = $('issueStatus').textContent;
    return ok;
  }

  function renderPoint(detail) {
    state.detail = detail;
    closeEditor();
    $('matchVideo').src = detail.video_url; $('matchVideo').load();
    $('videoLink').href = detail.video_url;
    $('originalVideoLink').href = detail.original_video_url;
    $('videoStatus').textContent = '재생 버튼으로 영상을 확인하세요. 원본은 별도로 보존됩니다.';
    applyDetail(detail);
    $('issueStatus').textContent = '';
    $('qwenSelect').replaceChildren(...detail.qwen.map(q => {
      const option = node('option', q.label); option.value = q.condition; return option;
    }));
    $('qwenSelect').hidden = detail.qwen.length === 0;
    $('qwenSelect').value = detail.qwen[0]?.condition || '';
    renderQwen(); renderList();
    $('pointPanel').hidden = false;
    const url = new URL(window.location.href); url.searchParams.set('clip', detail.clip_id);
    window.history.replaceState(null, '', url.pathname + url.search);
  }
  function renderQwen() {
    const available = state.detail?.qwen || [];
    const item = available.find(q => q.condition === $('qwenSelect').value);
    $('qwenEmpty').hidden = !!item;
    $('qwenText').hidden = !item;
    $('qwenWarning').hidden = !item;
    $('qwenNote').hidden = !item;
    if (!item) { $('qwenText').textContent = ''; $('qwenNote').textContent = ''; return; }
    $('qwenText').textContent = item.output;
    $('qwenWarning').textContent = item.known_reference_conflict
      ? '기존 실험 분석상 사실 불일치 · 최종 해설로 자동 반영하지 않습니다.'
      : '문장 검증 미완료 · 참고용 원문이며 최종 해설로 자동 반영하지 않습니다.';
    const stats = item.generation_stats;
    $('qwenNote').textContent = `${stats.generated_tokens ?? '—'}토큰 · ${stats.finish_reason || '종료 정보 없음'}` +
      (item.existing_analysis_note ? ` / 기존 AI 참고 분석: ${item.existing_analysis_note}` : '');
  }
  async function loadPoint(cid) {
    if (state.detail && state.detail.clip_id !== cid && isDirty() &&
        !ask('저장하지 않은 수정 내용이 있습니다. 저장하지 않고 다른 포인트로 이동할까요?')) return false;
    const version = ++state.selectionVersion;
    $('errorPanel').hidden = true; $('pointPanel').hidden = true; $('loadingPanel').hidden = false;
    $('matchVideo').pause();
    try {
      const detail = await getJSON('/api/clips/' + encodeURIComponent(cid));
      if (version !== state.selectionVersion) return false;
      renderPoint(detail); return true;
    } catch (error) {
      if (version === state.selectionVersion) {
        $('errorPanel').textContent = error.message; $('errorPanel').hidden = false;
      }
      return false;
    } finally { if (version === state.selectionVersion) $('loadingPanel').hidden = true; }
  }
  async function start() {
    $('searchInput').addEventListener('input', renderList);
    $('reviewFilter').addEventListener('change', renderList);
    $('qwenSelect').addEventListener('change', renderQwen);
    $('copyButton').addEventListener('click', copyFinal);
    $('generateButton').addEventListener('click', regenerate);
    $('saveEditButton').addEventListener('click', saveEdit);
    $('resetEditButton').addEventListener('click', resetEdit);
    $('finalText').addEventListener('input', updateEditorState);
    for (const [, id] of CHECKS) $(id).addEventListener('change', updateCompleteButton);
    $('reviewerInput').addEventListener('input', updateCompleteButton);
    $('saveReviewButton').addEventListener('click', saveReview);
    $('completeReviewButton').addEventListener('click', completeReview);
    $('reopenReviewButton').addEventListener('click', reopenReview);
    $('addIssueButton').addEventListener('click', addIssue);
    $('exportButton').addEventListener('click', exportData);
    $('addShotButton').addEventListener('click', addShot);
    $('removeShotButton').addEventListener('click', removeShot);
    $('previewEventsButton').addEventListener('click', previewEvents);
    $('applyEventsButton').addEventListener('click', applyEvents);
    $('cancelEditorButton').addEventListener('click', () => { if (!editorDirty() || ask('이벤트 수정 내용을 버리고 닫을까요?')) closeEditor(); });
    for (const id of ['editServer', 'editWinner', 'editFinish']) $(id).addEventListener('change', onEditorChange);
    for (const id of ['approverInput', 'approvalNote']) $(id).addEventListener('input', updateApplyButton);
    $('approvalCheck').addEventListener('change', updateApplyButton);
    if (typeof window.addEventListener === 'function') {
      window.addEventListener('beforeunload', event => { if (isDirty()) { event.preventDefault(); event.returnValue = ''; } });
    }
    $('matchVideo').addEventListener('error', () => { $('videoStatus').textContent = '영상 재생에 문제가 있습니다. 새 창에서 열어 확인하세요.'; });
    $('matchVideo').addEventListener('loadedmetadata', () => {
      const duration = $('matchVideo').duration;
      $('videoStatus').textContent = Number.isFinite(duration) ? `영상 길이 ${duration.toFixed(1)}초 · 재생 또는 탐색해 동작을 확인하세요.` : '영상 미리보기가 준비되었습니다.';
    });
    try {
      const clips = await refreshOverview();
      const requested = new URL(window.location.href).searchParams.get('clip');
      const initial = clips.some(c => c.clip_id === requested) ? requested : (clips.some(c => c.clip_id === 'M03_P04') ? 'M03_P04' : clips[0]?.clip_id);
      if (!initial) throw new Error('등록된 포인트가 없습니다.');
      await loadPoint(initial); return true;
    } catch (error) { $('errorPanel').textContent = error.message; $('errorPanel').hidden = false; $('loadingPanel').hidden = true; return false; }
  }
  const app = { start, loadPoint, copyFinal, regenerate, saveEdit, resetEdit, saveReview, completeReview, reopenReview, addIssue, resolveIssue, exportData, isDirty,
    openEditor, closeEditor, addShot, removeShot, previewEvents, applyEvents, editorRows: () => state.editor?.rows || [],
    snapshot: () => ({ selected: state.detail?.clip_id, total: state.clips.length, finalSource: state.detail?.final_source, reviewState: state.detail?.review.state, dirty: isDirty() }) };
  window.TennisCommentaryApp = app;
  app.ready = start();
})();
