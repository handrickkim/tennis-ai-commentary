"""8783 스모크 1클립(12-04 통합 시험과 같은 학습 경기 클립). 업로드 → 단계 → 결과·다운로드 2종 확인 → results/smoke_1205.json(있으면 거부)."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import json, time, urllib.request
from pathlib import Path
S = Path(__file__).resolve().parents[1]; OUT = S / 'results/smoke_1205.json'
if OUT.exists(): raise SystemExit('이미 있음')
C = '20230127-M-Australian_Open-SF-Stefanos_Tsitsipas-Karen_Khachanov_207340_207507'
f = Path((_WS + '/tennis-commentary/experiments/tennisvl-qlora-20261128/data/clips')) / f'{C}.mp4'
B = 'http://127.0.0.1:8783'; t0 = time.time()
r = urllib.request.Request(B + '/api/jobs', data=f.read_bytes(), method='POST', headers={'Content-Type': 'application/octet-stream', 'X-Filename': 'smoke.mp4'})
jid = json.load(urllib.request.urlopen(r, timeout=60))['id']
while True:
    j = json.load(urllib.request.urlopen(f'{B}/api/jobs/{jid}', timeout=10))
    if j['step'] in ('done', 'error') or time.time() - t0 > 300: break
    time.sleep(1)
dl = {}
for w in ('result.json', 'commentary.txt'):
    x = urllib.request.urlopen(f'{B}/api/jobs/{jid}/{w}', timeout=10); dl[w] = {'status': x.status, 'bytes': len(x.read()), 'disposition': x.headers.get('Content-Disposition')}
v = urllib.request.urlopen(urllib.request.Request(f'{B}/api/jobs/{jid}/video', headers={'Range': 'bytes=0-99'}), timeout=10)
res = {'job': jid, 'clip': C, 'step': j['step'], 'error': j.get('error'), 'wall_s': round(time.time() - t0, 1), 'history': [h['step'] for h in j['history']],
       'mock': j.get('mock'), 'result': j.get('result'), 'downloads': dl, 'video_range_status': v.status, 'at': time.strftime('%F %T')}
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False)[:1500])
