(function () {
  'use strict';
  // 마지막 타구 사람 검수 화면. /api/lastshot/* 만 사용한다. 자동 탐지값은 서버가 보내지 않으며 이 화면도 다루지 않는다.
  const $ = id => document.getElementById(id);
  const STATE_LABEL = { not_started: '미검수', 확실: '확실', 불확실: '불확실', 판단불가: '판단불가' };
  const HITTERS = [['위쪽', '위쪽'], ['아래쪽', '아래쪽'], ['', '선택 안 함']];
  const CERTAINTY = [['확실', '확실'], ['불확실', '불확실'], ['판단불가', '판단불가']];
  const state = { points: [], progress: null, detail: null, hitter: '', certainty: '', baseline: '', version: 0, k: 0, busy: false, toggles: {} };
  const ask = message => (typeof window.confirm === 'function' ? window.confirm(message) : true);
  const store = (() => { try { return window.localStorage || null; } catch (e) { return null; } })();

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
  const short = pid => pid.replace(/^ZA_/, '');

  // ---------- 프레임 ↔ 시간 (영상 프레임 k = 원본 프레임 first_frame + k, 30fps 고정) ----------
  const fps = () => state.detail?.fps || 30;
  const total = () => state.detail?.frame_count || 0;
  const clampK = k => Math.max(0, Math.min(total() - 1, Math.round(k)));
  const toOriginal = k => state.detail.first_frame + k;
  const fromOriginal = n => n - state.detail.first_frame;
  function frameFromTime(t) { return clampK(Math.floor(t * fps() + 1e-3)); }
  function showFrame(k) {
    if (!state.detail) return;
    state.k = clampK(k);
    $('frameNo').textContent = `#${toOriginal(state.k)}`;
    $('frameIndex').textContent = `영상 ${state.k + 1} / ${total()} 프레임 · 원본 ${state.detail.first_frame}–${state.detail.last_frame}`;
    $('frameSlider').value = String(state.k);
  }
  function seekFrame(k) {
    const v = $('lsVideo'); if (!state.detail) return;
    if (!v.paused) v.pause();
    const target = clampK(k);
    try { v.currentTime = (target + 0.5) / fps(); } catch (e) { /* 메타데이터 전 */ }
    showFrame(target); setPlayLabel();
  }
  const stepFrames = d => seekFrame(state.k + d);
  function syncFromVideo() { const v = $('lsVideo'); if (state.detail) showFrame(frameFromTime(v.currentTime)); }
  function setPlayLabel() { $('playButton').textContent = $('lsVideo').paused ? '재생' : '일시정지'; }
  function togglePlay() {
    const v = $('lsVideo');
    if (v.paused) { v.playbackRate = Number($('speedSelect').value) || 0.25; const p = v.play && v.play(); if (p && p.catch) p.catch(() => {}); }
    else { v.pause(); seekFrame(frameFromTime(v.currentTime)); }
    setPlayLabel();
  }
  function trackPlayback() {   // 재생 중 표시 갱신(가능하면 실제 표시 프레임 기준)
    const v = $('lsVideo');
    if (typeof v.requestVideoFrameCallback === 'function') {
      const cb = (_now, meta) => { if (state.detail) showFrame(frameFromTime(meta.mediaTime)); if (!v.paused) v.requestVideoFrameCallback(cb); };
      v.requestVideoFrameCallback(cb);
    }
  }

  // ---------- 입력 ----------
  function buildToggles(groupId, options, key) {
    state.toggles[key] = options.map(([value, label]) => {
      const b = node('button', label, 'button secondary ls-toggle'); b.type = 'button'; b.dataset.value = value; b.setAttribute('aria-pressed', 'false');
      b.addEventListener('click', () => { state[key] = value; renderToggles(); onChange(); });
      return b;
    });
    $(groupId).replaceChildren(...state.toggles[key]);
  }
  function renderToggles() {
    for (const key of ['hitter', 'certainty']) for (const b of state.toggles[key]) {
      const on = b.dataset.value === state[key];
      b.setAttribute('aria-pressed', String(on)); b.className = 'button ls-toggle ' + (on ? 'primary' : 'secondary');
    }
  }
  function collect() {
    const s = id => $(id).value.trim();
    const a = s('candStart'); const b = s('candEnd');
    return { last_shot_frame: s('lastShotFrame'), hitter_side: state.hitter, certainty: state.certainty,
      candidate_frames: a || b ? `${a}-${b}` : '', end_event_frame: s('endEventFrame'), visible: $('visibleSelect').value,
      reviewer: s('reviewerInput'), note: s('noteInput') };
  }
  const isDirty = () => !!state.detail && JSON.stringify(collect()) !== state.baseline;
  function problems(f) {   // 서버 검증과 같은 규칙(서버가 최종 판단)
    const out = []; const d = state.detail; const lo = d.first_frame; const hi = d.last_frame;
    const inRange = (v, name) => { if (v === '') return; if (!/^\d+$/.test(v)) out.push(`${name}은(는) 정수여야 합니다.`); else if (+v < lo || +v > hi) out.push(`${name} ${v} 이(가) 범위 ${lo}–${hi} 밖입니다.`); };
    if (!f.certainty) out.push('확실성(확실 / 불확실 / 판단불가)을 선택하세요.');
    inRange(f.last_shot_frame, '마지막 타구 프레임'); inRange(f.end_event_frame, '착지·네트 프레임');
    if (f.candidate_frames) {
      const m = /^(\d+)-(\d+)$/.exec(f.candidate_frames);
      if (!m) out.push('후보 범위는 시작과 끝을 모두 적으세요.');
      else if (+m[1] > +m[2] || +m[1] < lo || +m[2] > hi) out.push(`후보 범위 ${f.candidate_frames} 가 올바르지 않습니다(시작 ≤ 끝, 범위 ${lo}–${hi}).`);
    }
    if (f.certainty === '확실') {
      if (!f.last_shot_frame) out.push('확실로 저장하려면 마지막 타구 프레임을 지정하세요.');
      if (!f.hitter_side) out.push('확실로 저장하려면 타구 선수를 선택하세요.');
      if (f.visible === 'outside_window') out.push('영상 밖(outside_window)이면 확실로 저장할 수 없습니다.');
      if (f.candidate_frames) out.push('확실인 경우 후보 범위는 비워 두세요.');
    } else if (f.certainty && f.last_shot_frame) out.push(`${f.certainty}인 경우 마지막 타구 프레임은 비워 두고 후보 범위에 적으세요.`);
    if (f.certainty === '판단불가' && f.candidate_frames) out.push('판단불가인 경우 후보 범위는 비워 두세요(후보가 있으면 불확실).');
    if (f.end_event_frame && f.last_shot_frame && +f.end_event_frame < +f.last_shot_frame) out.push('착지·네트 프레임은 마지막 타구 프레임보다 앞설 수 없습니다.');
    return out;
  }
  function onChange() {
    if (!state.detail) return;
    const dirty = isDirty();
    $('dirtyBadge').textContent = dirty ? '저장 안 됨' : '저장됨'; $('dirtyBadge').className = 'pill ' + (dirty ? 'draft' : 'neutral');
    const f = collect(); const p = f.certainty || dirty ? problems(f) : [];
    $('formProblems').hidden = p.length === 0; $('formProblems').textContent = p.join('\n');
  }
  function markCurrent(id) { $(id).value = String(toOriginal(state.k)); onChange(); }

  // ---------- 목록·진행률 ----------
  function renderList() {
    $('pointList').replaceChildren(...state.points.map(p => {
      const b = node('button', undefined, 'clip-item'); b.type = 'button'; b.dataset.pointId = p.point_id;
      b.setAttribute('aria-current', String(state.detail?.point_id === p.point_id));
      const label = STATE_LABEL[p.state] || p.state; b.setAttribute('aria-label', `${p.point_id}, ${label}`);
      b.append(node('span', label, 'clip-state' + (p.state === 'not_started' ? ' draft' : '')), node('span', `${p.index}. ${short(p.point_id)}`, 'clip-id'), node('span', `${p.set_id === 'set_01' ? '1세트' : '2세트'} · ${p.frame_count}프레임`, 'clip-meta'));
      b.addEventListener('click', () => loadPoint(p.point_id));
      return b;
    }));
    $('countAll').textContent = String(state.points.length);
  }
  function renderProgress(p) {
    state.progress = p;
    $('progressText').textContent = `${p.reviewed} / ${p.total}`;
    $('progressBar').max = p.total; $('progressBar').value = p.reviewed; $('progressBar').textContent = `${p.reviewed} / ${p.total}`;
    $('progressDetail').textContent = `확실 ${p['확실']} · 불확실 ${p['불확실']} · 판단불가 ${p['판단불가']} · 미검수 ${p.not_started}`;
    $('labelsFile').textContent = p.labels_file;
  }
  async function refreshOverview() {
    const body = await getJSON('/api/lastshot/points');
    state.points = body.points; renderProgress(body.progress); renderList();
    return body.points;
  }

  // ---------- 포인트 표시 ----------
  function renderDetail(d) {
    state.detail = d; const l = d.labels;
    $('pointId').textContent = `${d.index} / ${d.total} · ${short(d.point_id)}`;
    $('pointMeta').textContent = `${d.set_id === 'set_01' ? '1세트' : '2세트'} · 원본 프레임 ${d.first_frame}–${d.last_frame} (${d.frame_count}프레임, ${d.fps}fps)`;
    $('stateBadge').textContent = STATE_LABEL[d.state] || d.state; $('stateBadge').className = 'pill ' + (d.state === 'not_started' ? 'draft' : 'reviewed');
    $('lastShotFrame').value = l.last_shot_frame; $('endEventFrame').value = l.end_event_frame; $('visibleSelect').value = l.visible;
    const [a, b] = l.candidate_frames ? l.candidate_frames.split('-') : ['', ''];
    $('candStart').value = a || ''; $('candEnd').value = b || '';
    let reviewer = l.reviewer || state.lastReviewer || '';
    if (!reviewer && store) { try { reviewer = store.getItem('lastshot-reviewer') || ''; } catch (e) { reviewer = ''; } }
    $('reviewerInput').value = reviewer || ''; $('noteInput').value = l.note;
    state.hitter = l.hitter_side; state.certainty = l.certainty; renderToggles();
    for (const id of ['lastShotFrame', 'endEventFrame', 'candStart', 'candEnd']) { $(id).min = String(d.first_frame); $(id).max = String(d.last_frame); }
    $('frameSlider').max = String(d.frame_count - 1);
    $('prevButton').disabled = !d.prev; $('nextButton').disabled = !d.next;
    $('saveStatus').textContent = d.saved_at ? `저장됨 · ${d.saved_at}` : '아직 저장하지 않았습니다.';
    state.baseline = JSON.stringify(collect());
    onChange();
  }
  function renderPoint(d) {
    const v = $('lsVideo');
    renderDetail(d);
    v.src = d.video_url; if (v.load) v.load();
    $('videoStatus').textContent = '영상을 불러오는 중입니다. 첫 요청 때는 MP4 변환으로 몇 초 걸릴 수 있습니다.';
    showFrame(0);
    $('pointPanel').hidden = false; renderList();
    const url = new URL(window.location.href); url.searchParams.set('point', d.point_id);
    window.history.replaceState(null, '', url.pathname + url.search);
  }
  async function loadPoint(pid) {
    if (state.detail && state.detail.point_id !== pid && isDirty() && !ask('저장하지 않은 입력이 있습니다. 저장하지 않고 이동할까요?')) return false;
    const version = ++state.version;
    $('errorPanel').hidden = true; $('loadingPanel').hidden = false; $('lsVideo').pause();
    try {
      const d = await getJSON('/api/lastshot/points/' + encodeURIComponent(pid));
      if (version !== state.version) return false;
      renderPoint(d); return true;
    } catch (error) {
      if (version === state.version) { $('errorPanel').textContent = error.message; $('errorPanel').hidden = false; }
      return false;
    } finally { if (version === state.version) $('loadingPanel').hidden = true; }
  }

  // ---------- 저장 ----------
  async function save(goNext) {
    if (!state.detail || state.busy) return false;
    const f = collect(); const p = problems(f);
    if (p.length) { $('formProblems').hidden = false; $('formProblems').textContent = p.join('\n'); $('saveStatus').textContent = '저장하지 않았습니다. 위 항목을 확인하세요.'; return false; }
    state.busy = true; $('saveButton').disabled = true; $('saveNextButton').disabled = true;
    try {
      const d = await postJSON(`/api/lastshot/points/${encodeURIComponent(state.detail.point_id)}/save`, { base_revision: state.detail.revision, ...f });
      if (f.reviewer) state.lastReviewer = f.reviewer;
      if (store && f.reviewer) { try { store.setItem('lastshot-reviewer', f.reviewer); } catch (e) { /* 무시 */ } }
      await refreshOverview(); renderDetail(d);
      $('saveStatus').textContent = `저장했습니다 · ${d.saved_at}`;
      if (goNext) {
        if (d.next) return await loadPoint(d.next);
        $('saveStatus').textContent = `저장했습니다 · 마지막 포인트입니다 (검수 ${state.progress.reviewed} / ${state.progress.total}).`;
      }
      return true;
    } catch (error) {
      $('saveStatus').textContent = error.message; $('formProblems').hidden = false; $('formProblems').textContent = error.message; return false;
    } finally { state.busy = false; $('saveButton').disabled = false; $('saveNextButton').disabled = false; }
  }
  const step = delta => { const t = delta < 0 ? state.detail?.prev : state.detail?.next; return t ? loadPoint(t) : Promise.resolve(false); };

  function onKey(event) {
    const tag = (event.target && event.target.tagName || '').toUpperCase();
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(tag) && event.target.type !== 'range') return;
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') { event.preventDefault(); stepFrames((event.key === 'ArrowLeft' ? -1 : 1) * (event.shiftKey ? 10 : 1)); }
    else if (event.key === ' ') { event.preventDefault(); togglePlay(); }
    else if (event.key === 'm' || event.key === 'M') { markCurrent('lastShotFrame'); }
  }

  async function start() {
    buildToggles('hitterGroup', HITTERS, 'hitter'); buildToggles('certaintyGroup', CERTAINTY, 'certainty');
    $('back10Button').addEventListener('click', () => stepFrames(-10)); $('back1Button').addEventListener('click', () => stepFrames(-1));
    $('fwd1Button').addEventListener('click', () => stepFrames(1)); $('fwd10Button').addEventListener('click', () => stepFrames(10));
    $('playButton').addEventListener('click', togglePlay);
    $('frameSlider').addEventListener('input', () => seekFrame(Number($('frameSlider').value)));
    $('speedSelect').addEventListener('change', () => { $('lsVideo').playbackRate = Number($('speedSelect').value) || 0.25; });
    $('markLastButton').addEventListener('click', () => markCurrent('lastShotFrame'));
    $('clearLastButton').addEventListener('click', () => { $('lastShotFrame').value = ''; onChange(); });
    $('gotoLastButton').addEventListener('click', () => { const n = Number($('lastShotFrame').value); if (Number.isInteger(n) && $('lastShotFrame').value !== '') seekFrame(fromOriginal(n)); });
    $('candStartButton').addEventListener('click', () => markCurrent('candStart')); $('candEndButton').addEventListener('click', () => markCurrent('candEnd'));
    $('markEndButton').addEventListener('click', () => markCurrent('endEventFrame'));
    for (const id of ['lastShotFrame', 'endEventFrame', 'candStart', 'candEnd', 'reviewerInput', 'noteInput']) $(id).addEventListener('input', onChange);
    $('visibleSelect').addEventListener('change', onChange);
    $('saveButton').addEventListener('click', () => save(false)); $('saveNextButton').addEventListener('click', () => save(true));
    $('prevButton').addEventListener('click', () => step(-1)); $('nextButton').addEventListener('click', () => step(1));
    const v = $('lsVideo');
    v.addEventListener('seeked', syncFromVideo); v.addEventListener('pause', () => { syncFromVideo(); setPlayLabel(); });
    v.addEventListener('play', () => { setPlayLabel(); trackPlayback(); }); v.addEventListener('timeupdate', () => { if (!v.paused) syncFromVideo(); });
    v.addEventListener('ended', () => { setPlayLabel(); seekFrame(total() - 1); });
    v.addEventListener('loadedmetadata', () => { seekFrame(0); $('videoStatus').textContent = `${total()}프레임 영상을 불러왔습니다. ◀/▶ 버튼이나 키보드 ←/→ 로 한 프레임씩 넘기세요.`; });
    v.addEventListener('error', () => { $('videoStatus').textContent = '영상을 재생할 수 없습니다. 새로고침하거나 서버 로그를 확인하세요.'; });
    if (typeof document.addEventListener === 'function') document.addEventListener('keydown', onKey);
    if (typeof window.addEventListener === 'function') window.addEventListener('beforeunload', event => { if (isDirty()) { event.preventDefault(); event.returnValue = ''; } });
    try {
      const points = await refreshOverview();
      const requested = new URL(window.location.href).searchParams.get('point');
      const initial = points.some(p => p.point_id === requested) ? requested : (points.find(p => p.state === 'not_started') || points[0])?.point_id;
      if (!initial) throw new Error('검수 대상이 없습니다.');
      await loadPoint(initial); return true;
    } catch (error) { $('errorPanel').textContent = error.message; $('errorPanel').hidden = false; $('loadingPanel').hidden = true; return false; }
  }
  const app = { start, loadPoint, save, step, seekFrame, stepFrames, markCurrent, collect, isDirty, problems,
    setHitter: v => { state.hitter = v; renderToggles(); onChange(); }, setCertainty: v => { state.certainty = v; renderToggles(); onChange(); },
    snapshot: () => ({ selected: state.detail?.point_id, k: state.k, original: state.detail ? toOriginal(state.k) : null, hitter: state.hitter,
      certainty: state.certainty, dirty: isDirty(), progress: state.progress, revision: state.detail?.revision }) };
  window.TennisLastShotApp = app;
  app.ready = start();
})();
