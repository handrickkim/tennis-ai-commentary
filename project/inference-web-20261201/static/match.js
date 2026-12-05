(function () {
  'use strict';
  // 전체 경기: 서버 영상 선택 + 청크 업로드(진행률·속도·취소·청크 재전송·재개) + 분석 진행 + 타임라인(구간 수정·추가·삭제·선택 분석)
  const $ = id => document.getElementById(id); const node = (t, x, c) => { const e = document.createElement(t); if (x !== undefined) e.textContent = x; if (c) e.className = c; return e; };
  const store = (() => { try { return window.localStorage; } catch (e) { return null; } })();
  const STAGE = { queued: '대기(다른 분석 진행 중)', validating: '영상 검증', segmenting: '자동 포인트 분할', analyzing: '포인트 분석', done: '완료', error: '오류' };
  const ORIGIN = { auto: '자동', auto_adjusted: '자동·시간 수정', user_added: '사용자 추가' };
  let playing = null, lastT = null; const spoken = new Set();   // 재생 동기화: 현재 포인트, 직전 재생 시각, 이번 재생에서 이미 읽은 포인트
  let abort = null, cancelled = false, sid = null, timer = null, job = null, tl = null, sel = null, mark = [null, null], handed = null;
  async function J(u, o) { const r = await fetch(u, Object.assign({ cache: 'no-store' }, o || {})); const b = await r.json().catch(() => ({})); if (!r.ok) { const e = new Error(b.error || r.status); e.status = r.status; throw e; } return b; }
  const post = (u, b) => J(u, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b || {}) });
  const clock = t => (t == null ? '-' : `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, '0')}`);
  const opts = () => ({ method: $('segMethod').value, analyze: !$('segOnly').checked });
  function err(m) { $('matchError').hidden = !m; $('matchError').textContent = m || ''; }
  async function loadLib() {
    try {
      const r = await J('/api/library'); const head = node('tr'); head.append(...['파일', '용량', '길이', ''].map(x => node('th', x))); const rows = [head];
      for (const it of r.items) {
        const tr = node('tr'); const pv = node('button', '미리보기'); const an = node('button', '분석', 'primary');
        pv.addEventListener('click', () => { $('libPreview').hidden = false; $('libPreview').src = `/api/library/${it.id}/video`; });
        an.addEventListener('click', async () => { err(''); try { const j = await post(`/api/library/${it.id}/analyze`, opts()); watch(j.job); } catch (e) { err(e.message); } });
        const td = node('td'); td.append(pv, an); tr.append(node('td', it.name), node('td', `${it.size_mb} MB`), node('td', clock(it.duration)), td); rows.push(tr);
      }
      if (r.items.length === 0) rows.push(node('tr', '승인된 폴더에 영상이 없습니다.'));
      $('libTable').replaceChildren(...rows);
    } catch (e) { err('서버 영상 목록 오류: ' + e.message); }
  }
  async function sha256(buf) { const h = await crypto.subtle.digest('SHA-256', buf); return [...new Uint8Array(h)].map(b => b.toString(16).padStart(2, '0')).join(''); }
  async function upload() {
    err(''); const f = handed || ($('bigFile').files && $('bigFile').files[0]); if (!f) return err('파일을 고르세요.');
    if (f.size > 10 * 1073741824) return err('전체 경기 영상은 10GB 이하만 받습니다.');
    const key = `upl:${f.name}:${f.size}:${f.lastModified}`; cancelled = false; $('bigStart').disabled = true; $('bigCancel').disabled = false;
    try {
      let s = null; sid = store && store.getItem(key);
      if (sid) { try { s = await J(`/api/uploads/${sid}`); if (s.state !== 'uploading') s = null; } catch (e) { s = null; } }
      if (!s) { s = await post('/api/uploads', { name: f.name, size: f.size }); sid = s.id; if (store) store.setItem(key, sid); }
      const todo = s.missing; let done = s.n_chunks - todo.length, bytes = 0; const t0 = performance.now();
      $('bigStatus').textContent = done ? `이전 업로드 재개: ${done}/${s.n_chunks} 청크 완료` : '';
      for (const i of todo) {
        if (cancelled) return;
        const buf = await f.slice(i * s.chunk, Math.min(f.size, (i + 1) * s.chunk)).arrayBuffer(); const h = await sha256(buf);
        for (let a = 0; ; a++) {   // 실패한 청크만 최대 5회 다시 보냄
          try { abort = new AbortController(); await J(`/api/uploads/${sid}/chunks/${i}`, { method: 'PUT', headers: { 'Content-Type': 'application/octet-stream', 'X-Chunk-SHA256': h }, body: buf, signal: abort.signal }); break; }
          catch (e) { if (cancelled) return; if (a >= 4 || e.status === 404 || e.status === 409) throw e; await new Promise(r => setTimeout(r, 1000 * (a + 1))); }
        }
        done++; bytes += buf.byteLength; const sec = (performance.now() - t0) / 1000;
        $('bigProg').value = done / s.n_chunks; $('bigStatus').textContent = `${done}/${s.n_chunks} 청크 · ${(done / s.n_chunks * 100).toFixed(1)}% · ${(bytes / 1048576 / sec).toFixed(1)} MB/s`;
      }
      $('bigStatus').textContent = '서버에서 파일 복원·무결성 검사 중…';
      const r = await post(`/api/uploads/${sid}/complete`, opts()); if (store) store.removeItem(key);
      $('bigStatus').textContent = `업로드 완료(SHA-256 ${r.sha256.slice(0, 12)}…) → 분석 시작`; watch(r.job);
    } catch (e) { err('업로드 실패: ' + e.message + ' (같은 파일을 다시 고르면 이어서 올립니다)'); }
    finally { $('bigStart').disabled = false; $('bigCancel').disabled = true; }
  }
  async function cancel() {
    cancelled = true; if (abort) abort.abort();
    if (sid) { try { await fetch(`/api/uploads/${sid}`, { method: 'DELETE' }); } catch (e) { /* 무시 */ } }
    const f = handed || ($('bigFile').files && $('bigFile').files[0]); if (f && store) store.removeItem(`upl:${f.name}:${f.size}:${f.lastModified}`);
    $('bigStatus').textContent = '업로드를 취소했습니다(서버 임시 파일 삭제).'; $('bigProg').value = 0;
  }
  function watch(id) {
    clearTimeout(timer); job = id;
    J('/api/jobs/' + id).then(j => {
      const p = j.progress || {}; $('matchProg').hidden = !(j.step !== 'done' && j.step !== 'error'); $('matchProg').value = p.frac || 0;
      $('matchStatus').textContent = `작업 ${id}: ${STAGE[j.step] || j.step}` + (p.stage && j.step !== 'done' ? ` · ${p.stage === 'probe' ? '영상 훑기' : p.stage === 'segment' ? '분할' : '포인트 분석'} ${((p.frac || 0) * 100).toFixed(0)}%` + (p.total ? ` (${p.done}/${p.total})` : '') : '');
      if (j.step === 'error') { err(j.error); if (j.result) show(j.result); return; }
      if (j.step === 'done') { show(j.result); return; }
      timer = setTimeout(() => watch(id), 1500);
    }).catch(e => err(e.message));
  }
  function show(t) {
    tl = t; const c = t.counts; $('matchMock').hidden = !t.mock; $('editBar').hidden = false;
    if (!$('matchVideo').src.endsWith(`/api/jobs/${job}/video`)) $('matchVideo').src = `/api/jobs/${job}/video`;
    $('dlTimeline').hidden = false; $('dlTimeline').href = `/api/jobs/${job}/timeline.json`;
    for (const b of ['analyzeSel', 'analyzeAll', 'speakAll', 'copyAll']) $(b).disabled = false;
    $('matchStatus').textContent = `분할 규칙 ${t.segmenter.toUpperCase()}(${t.segmenter_method === 'auto' ? '자동 선택' : '사용자 선택'}) · 분석 대상 ${c.active} · 분석 완료 ${c.analyzed} · 실패 ${c.failed} · 다시 분석 필요 ${c.stale} · 자동 ${c.auto}/수정 ${c.auto_adjusted}/추가 ${c.user_added}/삭제 ${c.deleted}/규칙 제외 ${c.excluded_by_rule}`;
    $('ruleInfo').textContent = '규칙별 후보: ' + Object.entries(t.rule_summary).map(([k, v]) => `${k.toUpperCase()} ${v.segments}개(3–40초 ${v.plausible_len})`).join(' · ') + ` · 자동 선택 ${t.auto_choice.toUpperCase()}`;
    $('timeline').replaceChildren(...t.points.map(p => {
      const r = p.result; const li = node('li', undefined, (p.point_id === sel ? 'sel ' : '') + (p.point_id === playing ? 'playing ' : '') + p.state); li.dataset.pid = p.point_id;
      const cb = node('input'); cb.type = 'checkbox'; cb.dataset.pid = p.point_id; cb.disabled = p.state !== 'active'; cb.addEventListener('click', e => e.stopPropagation());
      const head = node('div'); head.append(cb, node('span', ` ${p.point_id} `, 't'), node('span', `${clock(p.start_seconds)}–${clock(p.end_seconds)}`, 't'), node('span', ORIGIN[p.origin] || p.origin, 'tag'));
      if (p.state !== 'active') head.append(node('span', p.state === 'deleted' ? '삭제됨' : '규칙 제외', 'tag'));
      if (p.confidence === 'review') head.append(node('span', '구간 검토', 'tag'));
      const body = !r ? node('div', p.state === 'active' ? '아직 분석하지 않음' : '', 'muted') : r.status === 'ok' ? node('div', r.commentary.text) : node('div', '실패: ' + r.error, 'fail');
      if (p.result_stale) body.append(node('span', ' (구간 수정 후 다시 분석 필요)', 'stale'));
      const act = node('div'); const del = node('button', p.state === 'active' ? '삭제' : '복원');
      del.addEventListener('click', e => { e.stopPropagation(); edit({ op: p.state === 'active' ? 'delete' : 'restore', point_id: p.point_id }); });
      act.append(del);
      if (r && r.status === 'ok') { const sp = node('button', '🔊'); sp.addEventListener('click', e => { e.stopPropagation(); window.TC.speak(r.commentary.text); }); act.append(sp); }
      if (r && r.status === 'ok' && r.match_info) {   // 다섯 가지 경기 정보(펼치기). 펼쳐도 영상 위치는 바뀌지 않는다
        const d = node('details'); d.addEventListener('click', e => e.stopPropagation()); d.append(node('summary', '경기 정보 5항목' + (r.mock ? ' (MOCK — 실제 모델 결과 아님)' : '')));
        const tb = node('table'); for (const [k, n] of Object.entries(window.TC.NAMES)) { const tr = node('tr'); tr.append(node('th', n), node('td', r.match_info[k] == null ? '(인식 실패)' : String(r.match_info[k]))); tb.append(tr); }
        d.append(tb); body.append(d);
      }
      li.append(head, body, act);
      li.addEventListener('click', () => select(p)); return li;
    }));
  }
  // 영상 재생 위치 → 타임라인 강조(영상은 건드리지 않음). 자동 읽기는 선택 옵션(기본 꺼짐)이고, 이어서 재생하다 포인트 끝을 지날 때만 한 번 읽는다
  function sync() {
    const v = $('matchVideo'); if (!tl) return; const t = v.currentTime; const act = tl.points.filter(p => p.state === 'active');
    const cur = act.find(p => t >= p.start_seconds && t <= p.end_seconds); const id = cur ? cur.point_id : null;
    if (id !== playing) {
      playing = id; const box = $('timeline');
      for (const li of box.children) { if (li.dataset.pid === id) li.classList.add('playing'); else li.classList.remove('playing'); }
      const li = [...box.children].find(x => x.dataset.pid === id);   // 목록 상자 안에서만 스크롤(페이지·영상 위치는 그대로)
      if (li && (li.offsetTop < box.scrollTop || li.offsetTop + li.offsetHeight > box.scrollTop + box.clientHeight)) box.scrollTop = Math.max(0, li.offsetTop - box.clientHeight / 3);
    }
    if ($('autoSpeak').checked && lastT != null && !v.paused && !v.seeking && t >= lastT && t - lastT < 1.5) {
      const ended = act.find(p => lastT < p.end_seconds && t >= p.end_seconds && p.result && p.result.status === 'ok' && !p.result_stale);
      if (ended && !spoken.has(ended.point_id)) { spoken.add(ended.point_id); window.TC.speak(ended.result.commentary.text); }
    }
    lastT = t;
  }
  function seeked() {   // 사용자가 위치를 옮기면: 읽던 자동 해설을 멈추고, 이동한 위치 이후 포인트만 다시 읽을 수 있게 한다
    lastT = null; if ($('autoSpeak').checked && 'speechSynthesis' in window) speechSynthesis.cancel();
    const t = $('matchVideo').currentTime; for (const pid of [...spoken]) { const p = tl && tl.points.find(x => x.point_id === pid); if (!p || p.end_seconds > t) spoken.delete(pid); }
  }
  function select(p) {
    sel = p.point_id; mark = [p.start_seconds, p.end_seconds]; $('selId').textContent = p.point_id; $('selRange').textContent = `${clock(mark[0])}–${clock(mark[1])}`;
    const v = $('matchVideo'); v.currentTime = p.start_seconds; if (v.play) v.play().catch(() => {}); show(tl);
  }
  async function edit(body) {
    err(''); try { const r = await post(`/api/jobs/${job}/segments`, { ...body, revision: tl.segment_revision }); if (r.point_id) sel = r.point_id; show(r.timeline); }
    catch (e) { err('구간 수정 실패: ' + e.message); }
  }
  async function analyze(ids) {
    err(''); try { await post(`/api/jobs/${job}/analyze`, { point_ids: ids }); watch(job); } catch (e) { err('분석 요청 실패: ' + e.message); }
  }
  const lines = () => (tl ? tl.points.filter(p => p.result && p.result.status === 'ok' && p.state === 'active').map(p => `[${clock(p.start_seconds)}] ${p.result.commentary.text}`) : []);
  window.TC.toMatch = (f, why) => {   // 포인트 화면에서 넘겨받은 파일(정책 초과): 파일을 유지하고 전환 이유를 보여 준 뒤, 사용자가 '업로드'를 눌러야 시작
    handed = f; try { $('bigFile').value = ''; } catch (e) { /* 무시 */ } window.TC.tab('match'); $('dropMatch').querySelector('strong').textContent = '선택됨: ' + f.name; err('');
    window.TC.notice('matchNotice', `${why || ''} 선택한 파일을 그대로 유지했습니다. 확인 후 '업로드'를 누르면 10MB 청크 업로드(최대 10GB·4시간, 재개 가능)로 올립니다.`);
  };
  async function picked(f) {   // 전체 경기 화면에서 고른 파일이 포인트 정책 안이면 포인트 분석을 권한다(강제 전환은 하지 않음)
    handed = f; window.TC.notice('matchNotice', ''); const c = window.TC.cfg; if (!c || f.size > c.max_upload_mb * 1048576) return;
    const dur = await window.TC.duration(f); if (handed !== f || dur == null || dur > c.max_seconds) return;
    window.TC.notice('matchNotice', `이 영상(${window.TC.fmt(f, dur)})은 포인트 하나 길이(${c.max_upload_mb}MB·${c.max_seconds}초 이하)입니다. 포인트 분석을 권합니다.`, '포인트 분석으로 전환', () => window.TC.toPoint(f, '포인트 길이 영상이라 포인트 분석으로 전환했습니다.'));
  };
  function init() {
    loadLib(); window.TC.dropzone($('dropMatch'), $('bigFile'), picked);
    $('bigStart').addEventListener('click', upload); $('bigCancel').addEventListener('click', cancel);
    const v = $('matchVideo'); v.addEventListener('timeupdate', () => { $('curTime').textContent = clock(v.currentTime); sync(); });
    v.addEventListener('seeking', seeked); v.addEventListener('emptied', () => { spoken.clear(); lastT = null; playing = null; });
    $('autoSpeak').addEventListener('change', () => { lastT = null; if (!$('autoSpeak').checked && 'speechSynthesis' in window) speechSynthesis.cancel(); });
    $('markStart').addEventListener('click', () => { mark[0] = Math.round(v.currentTime * 10) / 10; $('selRange').textContent = `${clock(mark[0])}–${clock(mark[1])}`; });
    $('markEnd').addEventListener('click', () => { mark[1] = Math.round(v.currentTime * 10) / 10; $('selRange').textContent = `${clock(mark[0])}–${clock(mark[1])}`; });
    $('applyEdit').addEventListener('click', () => { if (!sel) return err('타임라인에서 포인트를 먼저 고르세요.'); edit({ op: 'adjust', point_id: sel, start_seconds: mark[0], end_seconds: mark[1] }); });
    $('addPoint').addEventListener('click', () => { if (mark[0] == null || mark[1] == null) return err('시작·종료 위치를 먼저 표시하세요.'); edit({ op: 'add', start_seconds: mark[0], end_seconds: mark[1] }); });
    $('analyzeSel').addEventListener('click', () => { const ids = [...document.querySelectorAll('#timeline input[type=checkbox]:checked')].map(c => c.dataset.pid); if (!ids.length) return err('분석할 포인트를 체크하세요.'); analyze(ids); });
    $('analyzeAll').addEventListener('click', () => analyze('all'));
    $('speakAll').addEventListener('click', () => window.TC.speak(lines().map(x => x.replace(/^\[[^\]]+\] /, '')).join(' ')));
    $('copyAll').addEventListener('click', () => window.TC.copy(lines().join('\n'), $('copyAll')));
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
