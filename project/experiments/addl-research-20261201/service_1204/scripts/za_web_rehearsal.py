"""ZA 1세트 웹 리허설(12-04 사용자 일괄 승인). 실제 모델 서버(8783, config_final_test.json)에 서버 영상 선택 경로로 전체 경기 분석을 요청한다.
- 영상: full-match-videos/zverev-alcaraz/즈베알카1SET.mp4(읽기만). 분할 규칙 auto(서비스 기본값).
- 기록: 진행률 응답(5초 간격, 화면의 진행률 표시가 읽는 값), 단계별 시각, timeline.json·영상 Range 응답·결과 다운로드 확인.
- mock 응답이면 즉시 실패(mock 대체 금지). usage: za_web_rehearsal.py <base_url> <out_dir>"""
import json, sys, time, urllib.request
from pathlib import Path
BASE, OUT = sys.argv[1], Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
NAME = '즈베알카1SET.mp4'


def get(u, raw=False, headers=None):
    r = urllib.request.urlopen(urllib.request.Request(BASE + u, headers=headers or {}), timeout=60)
    return (r.status, dict(r.headers), r.read()) if raw else json.load(r)


def post(u, body):
    rq = urllib.request.Request(BASE + u, data=json.dumps(body).encode(), method='POST', headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(rq, timeout=60))


cfg = get('/api/config'); assert cfg['mock'] is False and cfg['backend'] == 'qwen', f'mock 또는 다른 백엔드: {cfg}'
lib = get('/api/library')['items']; it = [x for x in lib if x.get('name', '').endswith(NAME)]
assert len(it) == 1, f'라이브러리에서 {NAME} 를 하나로 찾지 못함: {[x.get("name") for x in lib]}'
t0 = time.time(); jid = post(f"/api/library/{it[0]['id']}/analyze", {'method': 'auto', 'analyze': True})['job']
print('job', jid, flush=True); prog = []
while True:
    j = get(f'/api/jobs/{jid}'); prog.append({'t': round(time.time() - t0, 1), 'step': j['step'], 'progress': j.get('progress')})
    if j['step'] in ('done', 'error'): break
    if time.time() - t0 > 3600: j['step'] = 'timeout'; break
    time.sleep(5)
wall = round(time.time() - t0, 1)
(OUT / 'progress.jsonl').write_text('\n'.join(json.dumps(p, ensure_ascii=False) for p in prog) + '\n')
(OUT / 'job.json').write_text(json.dumps(j, ensure_ascii=False, indent=1))
res = {'job': jid, 'library_item': it[0], 'step': j['step'], 'error': j.get('error'), 'wall_seconds': wall, 'history': j.get('history'), 'summary': j.get('summary'), 'mock': j.get('mock'),
       'progress_samples': len(prog), 'progress_stages_seen': sorted({(p['progress'] or {}).get('stage') for p in prog if p['progress']} - {None})}
if j['step'] == 'done':
    tl = get(f'/api/jobs/{jid}/timeline.json'); (OUT / 'timeline.json').write_text(json.dumps(tl, ensure_ascii=False, indent=1))
    st, h, b = get(f'/api/jobs/{jid}/video', raw=True, headers={'Range': 'bytes=0-1023'})
    res['video_range'] = {'status': st, 'content_range': h.get('Content-Range'), 'content_type': h.get('Content-Type'), 'bytes': len(b)}
    res['timeline'] = {'points': len(tl['points']), 'counts': tl['counts'], 'mock': tl['mock'], 'segmenter': tl['segmenter'], 'auto_choice': tl['auto_choice']}
    st2, h2, b2 = get('/', raw=True); res['index_html'] = {'status': st2, 'bytes': len(b2)}
(OUT / 'rehearsal_result.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
ok = j['step'] == 'done' and res.get('timeline', {}).get('mock') is False and res['video_range']['status'] == 206
print(json.dumps({k: res[k] for k in ('step', 'wall_seconds', 'summary')}, ensure_ascii=False)); print('REHEARSAL_OK' if ok else 'REHEARSAL_FAIL'); sys.exit(0 if ok else 1)
