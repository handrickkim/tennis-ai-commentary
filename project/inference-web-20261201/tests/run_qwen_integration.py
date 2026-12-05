"""실제 추론 웹 통합 시험(승인 후에만 실행, GPU). 8782 qwen 서버에 r1 학습 클립 3개를 /api/jobs 로 올리고 결과를 기록한다.
학습 클립이므로 정답 일치는 성능 근거가 아니다(통합 동작 확인용). test-B·val-B 클립은 쓰지 않는다.
usage: run_qwen_integration.py [base_url=http://127.0.0.1:8782] [out_json]"""
import json, sys, time, urllib.parse, urllib.request
from pathlib import Path
BASE = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8782'
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / 'logs/qwen_integration_result.json')
D = Path(__file__).resolve().parents[2] / 'experiments/tennisvl-qlora-20261128/data'
CLIPS = ['20230127-M-Australian_Open-SF-Stefanos_Tsitsipas-Karen_Khachanov_207340_207507',   # 포핸드, 6.7s
         '20230905-M-US_Open-QF-Novak_Djokovic-Taylor_Fritz_83902_84021',                     # 서브, 4.0s
         '20250605-W-Roland_Garros-SF-Iga_Swiatek-Aryna_Sabalenka_131687_131834']             # 백핸드, 5.9s
gold = {r['clip_id']: r['target'] for r in map(json.loads, open(D / 'train.jsonl')) if r['clip_id'] in CLIPS}
assert set(gold) == set(CLIPS), '학습 데이터에 없는 클립'
get = lambda u: json.load(urllib.request.urlopen(BASE + u, timeout=30))
import os
cfg = get('/api/config'); assert os.environ.get('ALLOW_MOCK') == '1' or not cfg['mock'], 'mock 서버다(8782 qwen 서버가 아님)'
res = []
for cid in CLIPS:
    body = (D / 'clips' / f'{cid}.mp4').read_bytes(); t0 = time.time()
    rq = urllib.request.Request(BASE + '/api/jobs', data=body, method='POST', headers={'Content-Type': 'application/octet-stream', 'X-Filename': urllib.parse.quote(cid + '.mp4').replace('%', '_')})
    jid = json.load(urllib.request.urlopen(rq, timeout=120))['id']
    while (j := get(f'/api/jobs/{jid}'))['step'] not in ('done', 'error'):
        if time.time() - t0 > 300: j = {**j, 'step': 'timeout', 'error': '300초 안에 끝나지 않음'}; break
        time.sleep(2)
    r = j.get('result') or {}; p = r.get('match_info') or {}
    res.append({'clip_id': cid, 'job': jid, 'step': j['step'], 'error': j.get('error'), 'raw_output': r.get('raw_output'), 'history_steps': [h['step'] for h in j['history']], 'wall_s': round(time.time() - t0, 1), 'mock': r.get('mock'),
                'inference_seconds': r.get('inference_seconds'), 'parsed': r.get('parsed'), 'pred': p, 'gold': gold[cid],
                'field_match': {k: p.get(k) == v for k, v in gold[cid].items()}, 'commentary': (r.get('commentary') or {}).get('text'), 'history': j['history']})
    print(cid[-40:], j['step'], res[-1]['wall_s'], 's', res[-1]['field_match'], flush=True)
OUT.write_text(json.dumps({'base': BASE, 'adapter': cfg.get('adapter'), 'results': res}, ensure_ascii=False, indent=1)); print('saved', OUT)
ok = all(x['step'] == 'done' and (x['mock'] is False or os.environ.get('ALLOW_MOCK') == '1') and x['parsed'] for x in res); print('INTEGRATION_OK' if ok else 'INTEGRATION_FAIL'); sys.exit(0 if ok else 1)
