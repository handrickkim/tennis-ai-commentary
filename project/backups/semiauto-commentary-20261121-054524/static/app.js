(function () {
  'use strict';
  const $ = id => document.getElementById(id);
  const state = { clips: [], detail: null, selectionVersion: 0 };
  async function getJSON(path) {
    const response = await fetch(path, { cache: 'no-store' });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || `불러오기 오류 (${response.status})`);
    return body;
  }
  function node(tag, text, className) {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    if (className) el.className = className;
    return el;
  }
  function renderList() {
    const search = $('searchInput').value.trim().toUpperCase();
    const filter = $('reviewFilter').value;
    const visible = state.clips.filter(c => c.clip_id.includes(search) &&
      (filter === 'all' || (filter === 'reviewed' ? c.commentary_reviewed : !c.commentary_reviewed)));
    const buttons = visible.map(c => {
      const button = node('button', undefined, 'clip-item');
      button.type = 'button'; button.dataset.clipId = c.clip_id;
      button.setAttribute('aria-current', String(state.detail?.clip_id === c.clip_id));
      button.setAttribute('aria-label', `${c.clip_id}, ${c.review_label}, ${c.finish_type || '종료 확인 필요'}`);
      button.append(node('span', c.commentary_reviewed ? '검수 완료' : '미검수', 'clip-state' + (c.commentary_reviewed ? '' : ' draft')),
        node('span', c.clip_id, 'clip-id'),
        node('span', `${c.finish_type || '종료 확인 필요'} · ${c.point_winner || '미상'} 득점`, 'clip-meta'));
      button.addEventListener('click', () => loadPoint(c.clip_id));
      return button;
    });
    $('clipList').replaceChildren(...buttons); $('listEmpty').hidden = visible.length !== 0;
    $('countAll').textContent = String(visible.length);
  }
  function renderTemplate(detail) {
    const template = detail.template;
    $('finalText').value = template.copy_text;
    $('finalHeading').textContent = !detail.commentary_reviewed ? '초안 해설 · 규칙 템플릿' : '최종 해설 · 규칙 템플릿';
    $('templateUseBadge').textContent = template.status === 'blocked' || template.status === 'needs_confirmation' ? '확인 필요' : (detail.commentary_reviewed ? '최종 사용' : '미검수 초안');
    $('templateUseBadge').className = 'pill ' + (detail.commentary_reviewed && !template.validation.errors.length && !template.validation.warnings.length ? 'template-tag' : 'draft');
    const issues = [...template.validation.errors, ...template.validation.warnings];
    $('validationPanel').hidden = issues.length === 0;
    $('validationPanel').textContent = issues.join('\n');
    $('templateProvenance').textContent = detail.commentary_reviewed
      ? '검수 완료 이벤트 기반 자동 문장 · 새 문장에 대한 사람 검수는 별도입니다. Qwen 출력은 자동 반영하지 않습니다.'
      : '미검수 데이터 기반 초안 · 복사할 때도 초안 표시가 유지됩니다. 확정 정답으로 사용하지 않습니다.';
    $('copyStatus').textContent = '';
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
  function renderPoint(detail) {
    state.detail = detail;
    $('pointId').textContent = detail.clip_id;
    $('reviewBadge').textContent = detail.review_label;
    $('reviewBadge').className = 'pill ' + (detail.commentary_reviewed ? 'reviewed' : 'draft');
    $('longBadge').hidden = !detail.template.long_rally;
    $('draftNotice').hidden = detail.commentary_reviewed;
    $('serverValue').textContent = detail.server_position ? `${detail.server_position} 선수` : '확인되지 않음';
    $('winnerValue').textContent = detail.point_winner ? `${detail.point_winner} 선수` : '확인되지 않음';
    $('finishValue').textContent = detail.finish_type || '확인되지 않음';
    $('errorFact').hidden = !['아웃', '네트 실수', '더블폴트'].includes(detail.finish_type);
    $('errorValue').textContent = detail.error_position ? `${detail.error_position} 선수` : '확인되지 않음';
    $('shotCountValue').textContent = detail.finish_type === '더블폴트'
      ? `서브 ${detail.serve_attempts ?? '미상'}회 · 랠리 ${detail.rally_shot_count ?? '미상'}구`
      : `${detail.shot_count ?? '미상'}구`;
    const rows = detail.shot_sequence.map((s, i) => {
      const tr = node('tr');
      tr.append(node('td', s.attempt ? `${s.attempt}차 서브` : `${s.order ?? i + 1}구`),
        node('td', s.player_position ? `${s.player_position} 선수` : '확인되지 않음'),
        node('td', `${s.shot || '확인되지 않음'}${s.result ? ` · ${s.result}` : ''}`));
      return tr;
    });
    $('shotRows').replaceChildren(...rows);
    $('matchVideo').src = detail.video_url; $('matchVideo').load();
    $('videoLink').href = detail.video_url;
    $('originalVideoLink').href = detail.original_video_url;
    $('videoStatus').textContent = '재생 버튼으로 영상을 확인하세요. 원본은 별도로 보존됩니다.';
    renderTemplate(detail);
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
  async function loadPoint(cid) {
    const version = ++state.selectionVersion;
    $('errorPanel').hidden = true; $('pointPanel').hidden = true; $('loadingPanel').hidden = false;
    $('matchVideo').pause();
    try {
      const detail = await getJSON('/api/clips/' + encodeURIComponent(cid));
      if (version !== state.selectionVersion) return;
      renderPoint(detail);
    } catch (error) {
      if (version === state.selectionVersion) {
        $('errorPanel').textContent = error.message; $('errorPanel').hidden = false;
      }
    } finally { if (version === state.selectionVersion) $('loadingPanel').hidden = true; }
  }
  async function copyFinal() {
    if (!state.detail) return;
    const cid = state.detail.clip_id; const text = state.detail.template.copy_text;
    try {
      if (window.navigator.clipboard?.writeText) await window.navigator.clipboard.writeText(text);
      else { $('finalText').focus(); $('finalText').select(); if (!document.execCommand('copy')) throw new Error('복사 실패'); }
      if (state.detail?.clip_id === cid) $('copyStatus').textContent = '해설을 복사했습니다.';
    } catch (_) {
      if (state.detail?.clip_id === cid) {
        $('finalText').focus(); $('finalText').select();
        $('copyStatus').textContent = '자동 복사가 제한되어 있습니다. 선택된 문장을 Ctrl+C로 복사하세요.';
      }
    }
  }
  async function regenerate() {
    if (!state.detail) return;
    const cid = state.detail.clip_id; $('generateButton').disabled = true;
    try {
      const detail = await getJSON('/api/clips/' + encodeURIComponent(cid));
      if (state.detail?.clip_id !== cid) return;
      state.detail = detail; renderTemplate(detail);
      $('copyStatus').textContent = '규칙 기반 템플릿 해설을 생성했습니다.';
    } catch (error) { $('copyStatus').textContent = error.message; }
    finally { $('generateButton').disabled = false; }
  }
  async function start() {
    $('searchInput').addEventListener('input', renderList);
    $('reviewFilter').addEventListener('change', renderList);
    $('qwenSelect').addEventListener('change', renderQwen);
    $('copyButton').addEventListener('click', copyFinal);
    $('generateButton').addEventListener('click', regenerate);
    $('matchVideo').addEventListener('error', () => { $('videoStatus').textContent = '영상 재생에 문제가 있습니다. 새 창에서 열어 확인하세요.'; });
    $('matchVideo').addEventListener('loadedmetadata', () => {
      const duration = $('matchVideo').duration;
      $('videoStatus').textContent = Number.isFinite(duration) ? `영상 길이 ${duration.toFixed(1)}초 · 재생 또는 탐색해 동작을 확인하세요.` : '영상 미리보기가 준비되었습니다.';
    });
    try {
      const [summary, clips] = await Promise.all([getJSON('/api/summary'), getJSON('/api/clips')]);
      state.clips = clips; $('datasetCounts').textContent = `검수 완료 ${summary.reviewed} · 미검수 ${summary.draft}`;
      renderList();
      const requested = new URL(window.location.href).searchParams.get('clip');
      const initial = clips.some(c => c.clip_id === requested) ? requested : (clips.some(c => c.clip_id === 'M03_P04') ? 'M03_P04' : clips[0]?.clip_id);
      if (!initial) throw new Error('등록된 포인트가 없습니다.');
      await loadPoint(initial); return true;
    } catch (error) { $('errorPanel').textContent = error.message; $('errorPanel').hidden = false; $('loadingPanel').hidden = true; return false; }
  }
  const app = { start, loadPoint, copyFinal, regenerate, snapshot: () => ({ selected: state.detail?.clip_id, total: state.clips.length, finalSource: state.detail?.final_source }) };
  window.TennisCommentaryApp = app;
  app.ready = start();
})();
