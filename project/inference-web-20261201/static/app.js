(function () {
  'use strict';
  // 공통 도구(브라우저 내장 기능만): 끌어다 놓기, 한국어 음성(speechSynthesis), 클립보드 복사
  window.TC = {
    dropzone(zone, input, onFile) {   // onFile(file): 끌어다 놓기·파일 선택 모두에서 호출
      ['dragenter', 'dragover'].forEach(e => zone.addEventListener(e, ev => { ev.preventDefault(); zone.classList.add('over'); }));
      ['dragleave', 'drop'].forEach(e => zone.addEventListener(e, ev => { ev.preventDefault(); zone.classList.remove('over'); }));
      zone.addEventListener('drop', ev => { if (ev.dataTransfer && ev.dataTransfer.files.length) { const f = ev.dataTransfer.files[0]; try { input.files = ev.dataTransfer.files; } catch (e) { /* 일부 브라우저는 files 대입 불가 → onFile 로 파일 유지 */ } zone.querySelector('strong').textContent = '선택됨: ' + f.name; if (onFile) onFile(f); } });
      input.addEventListener('change', () => { if (input.files[0]) { zone.querySelector('strong').textContent = '선택됨: ' + input.files[0].name; if (onFile) onFile(input.files[0]); } });
    },
    speak(text) {
      if (!('speechSynthesis' in window)) { alert('이 브라우저는 음성 합성을 지원하지 않습니다.'); return; }
      speechSynthesis.cancel(); if (!text) return;
      const u = new SpeechSynthesisUtterance(text); u.lang = 'ko-KR'; u.rate = 1.0;
      const v = speechSynthesis.getVoices().find(x => /ko/i.test(x.lang)); if (v) u.voice = v; speechSynthesis.speak(u);
    },
    duration(file) {   // 브라우저에서 영상 길이만 읽기(메타데이터, 파일 전체를 읽지 않음). 못 읽으면 null(서버에서 다시 검사)
      return new Promise(res => {
        try {
          const v = document.createElement('video'); const u = URL.createObjectURL(file); let done = false;
          const fin = x => { if (done) return; done = true; try { URL.revokeObjectURL(u); } catch (e) { /* 무시 */ } res(x); };
          v.preload = 'metadata'; v.onloadedmetadata = () => fin(Number.isFinite(v.duration) ? v.duration : null); v.onerror = () => fin(null);
          setTimeout(() => fin(null), 4000); v.src = u;
        } catch (e) { res(null); }
      });
    },
    notice(id, msg, btnText, onClick) {   // 모드 전환 안내(오류가 아닌 안내)
      const n = document.getElementById(id); n.replaceChildren(); n.textContent = msg || ''; n.hidden = !msg;
      if (msg && btnText) { const b = document.createElement('button'); b.type = 'button'; b.textContent = btnText; b.addEventListener('click', onClick); n.append(b); }
    },
    fmt(f, dur) { return `${(f.size / 1048576).toFixed(0)}MB` + (dur != null ? ` · ${dur.toFixed(0)}초` : ''); },
    async copy(text, btn) {
      try { await navigator.clipboard.writeText(text); if (btn) { const t = btn.textContent; btn.textContent = '복사됨'; setTimeout(() => { btn.textContent = t; }, 1200); } }
      catch (e) { alert('복사하지 못했습니다(브라우저 권한).'); }
    },
  };
  const $ = id => document.getElementById(id);
  const STEP = { uploaded: '업로드 완료', validating: '영상 검증', extracting: '프레임 추출(variable16)', inferring: '모델 추론', commentary: '해설 생성(v2)', done: '완료', error: '오류' };
  const NAMES = window.TC.NAMES = { server: '서브 선수', point_winner: '득점 선수', shot_count: '타구 수', last_shot: '마지막 타구', end_phase: '종료 국면' };
  let cfg = null, timer = null, picked = null;   // picked: 포인트 분석에 쓸 파일(선택·끌어다 놓기·전체 경기에서 되돌린 파일)
  const node = (t, x, c) => { const e = document.createElement(t); if (x !== undefined) e.textContent = x; if (c) e.className = c; return e; };
  function err(m) { $('error').hidden = !m; $('error').textContent = m || ''; }
  async function getJSON(u) { const r = await fetch(u, { cache: 'no-store' }); const b = await r.json(); if (!r.ok) throw new Error(b.error || r.status); return b; }
  async function init() {
    try {
      cfg = window.TC.cfg = await getJSON('/api/config');
      $('backendBadge').textContent = cfg.mock ? '백엔드: MOCK(실제 추론 아님)' : `백엔드: 실제 모델 (${cfg.adapter})`; $('backendBadge').className = 'badge ' + (cfg.mock ? 'warn' : 'ok');
      $('limits').textContent = `mp4·webm·mov, ${cfg.max_upload_mb}MB 이하, 길이 ${cfg.min_seconds}–${cfg.max_seconds}초(포인트 하나)`;
    } catch (e) { err('설정을 불러오지 못했습니다: ' + e.message); }
    $('uploadButton').addEventListener('click', upload);
    // 탭(포인트 / 전체 경기)
    const tab = window.TC.tab = m => { $('panePoint').hidden = m !== 'point'; $('paneMatch').hidden = m !== 'match'; $('tabPoint').setAttribute('aria-selected', String(m === 'point')); $('tabMatch').setAttribute('aria-selected', String(m === 'match')); };
    $('tabPoint').addEventListener('click', () => tab('point')); $('tabMatch').addEventListener('click', () => tab('match'));
    window.TC.dropzone($('dropPoint'), $('fileInput'), f => { picked = f; route(f); });
    window.TC.toPoint = (f, why) => {   // 전체 경기 화면에서 되돌린 파일을 그대로 포인트 분석에 쓴다
      picked = f; try { $('fileInput').value = ''; } catch (e) { /* 무시 */ } tab('point'); $('dropPoint').querySelector('strong').textContent = '선택됨: ' + f.name; err('');
      window.TC.notice('pointNotice', `${why} 선택한 파일을 그대로 유지했습니다. 확인 후 '분석 시작'을 누르세요.`);
    };
    $('speakPoint').addEventListener('click', () => window.TC.speak($('commentary').textContent));
    $('copyPoint').addEventListener('click', () => window.TC.copy($('commentary').textContent, $('copyPoint')));
  }
  // 정책(포인트 ≤ max_upload_mb·≤ max_seconds)을 넘으면 전체 경기 분석으로 자동 전환(파일 유지, 업로드는 사용자가 확인 후 시작)
  async function route(f) {
    window.TC.notice('pointNotice', ''); err('');
    if (!cfg) return 'point';
    const toMatch = why => { window.TC.toMatch(f, why); return 'match'; };
    if (f.size > cfg.max_upload_mb * 1048576) return toMatch(`포인트 영상은 ${cfg.max_upload_mb}MB 이하만 받습니다(이 파일 ${window.TC.fmt(f)}). 전체 경기 분석으로 전환했습니다.`);
    const dur = await window.TC.duration(f);
    if (picked !== f) return 'stale';   // 그사이 다른 파일을 골랐다
    if (dur != null && dur > cfg.max_seconds) return toMatch(`포인트 영상은 ${cfg.max_seconds}초 이하만 받습니다(이 파일 ${window.TC.fmt(f, dur)}). 전체 경기 분석으로 전환했습니다.`);
    window.TC.notice('pointNotice', `포인트 분석 대상입니다(${window.TC.fmt(f, dur)}${dur == null ? ', 길이는 서버에서 확인' : ''}). '분석 시작'을 누르면 업로드합니다.`);
    return 'point';
  }
  async function upload() {
    err(''); const f = picked || ($('fileInput').files && $('fileInput').files[0]);
    if (!f) return err('영상 파일을 고르세요.');
    picked = f; if (await route(f) !== 'point') return;   // 정책 초과면 전체 경기로 전환(업로드하지 않음)
    $('uploadButton').disabled = true; $('resultCard').hidden = true; $('status').textContent = '업로드 중…';
    try {
      const r = await fetch('/api/jobs', { method: 'POST', headers: { 'Content-Type': 'application/octet-stream', 'X-Filename': encodeURIComponent(f.name).replace(/%/g, '_') }, body: f });
      const b = await r.json(); if (!r.ok) throw new Error(b.error || r.status);
      poll(b.id);
    } catch (e) { err('업로드 실패: ' + e.message); $('uploadButton').disabled = false; $('status').textContent = ''; }
  }
  function poll(id) {
    clearTimeout(timer);
    getJSON('/api/jobs/' + id).then(j => {
      $('steps').replaceChildren(...j.history.map(h => node('li', `${STEP[h.step] || h.step} (${h.at})`)));
      $('status').textContent = `현재 단계: ${STEP[j.step] || j.step}`;
      if (j.step === 'error') {
        const f = picked; $('uploadButton').disabled = false;
        const cur = /현재 ([\d.]+)초/.exec(j.error || '');   // 서버 길이 검사에서 '너무 긴' 경우만 전환(너무 짧으면 오류 표시)
        if (f && cfg && cur && Number(cur[1]) > cfg.max_seconds) { window.TC.toMatch(f, `서버 검사: ${j.error} 전체 경기 분석으로 전환했습니다.`); return; }
        err(j.error || '처리 오류'); return;
      }
      if (j.step === 'done') { show(id, j.result); $('uploadButton').disabled = false; return; }
      timer = setTimeout(() => poll(id), 800);
    }).catch(e => { err('상태 확인 실패: ' + e.message); $('uploadButton').disabled = false; });
  }
  function show(id, r) {
    $('resultCard').hidden = false; $('mockBanner').hidden = !r.mock; $('video').src = `/api/jobs/${id}/video`;
    $('infoTable').replaceChildren(...Object.keys(NAMES).map(k => { const tr = node('tr'); tr.append(node('th', NAMES[k]), node('td', r.match_info[k] == null ? '(인식 실패)' : String(r.match_info[k]))); return tr; }));
    $('commentary').textContent = r.commentary.text; $('route').textContent = `경로: ${r.commentary.route}` + (r.parsed ? '' : ' · 모델 출력 파싱 실패');
    $('dlJson').href = `/api/jobs/${id}/result.json`; $('dlText').href = `/api/jobs/${id}/commentary.txt`;
    $('raw').textContent = JSON.stringify({ backend: r.backend, mock: r.mock, adapter: r.adapter, raw_output: r.raw_output, frames: r.frames, inference_seconds: r.inference_seconds, video: r.video }, null, 1);
    if (r.video && !r.video.browser_playable) err(`이 영상 코덱(${r.video.fourcc})은 브라우저에서 재생되지 않을 수 있습니다. 분석 결과는 정상입니다.`);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
