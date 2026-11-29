"""데모 서비스 작동 검증(표준 라이브러리 HTTP 클라이언트) → verify_result.json. 서버(8770)가 떠 있어야 함."""
import json, urllib.request
B = 'http://127.0.0.1:8770'; R = {}


def get(p, h=None):
    with urllib.request.urlopen(urllib.request.Request(B + p, headers=h or {}), timeout=10) as r:
        return r.status, dict(r.headers), r.read()


def post(body):
    req = urllib.request.Request(B + '/api/live', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=10) as r: return json.loads(r.read())


s, h, b = get('/'); R['index'] = [s, len(b), '테니스 AI' in b.decode()]
for f in ('/app.js', '/style.css'): R[f] = get(f)[0]
pts = json.loads(get('/api/points')[2]); R['points'] = [len(pts), sum(p['dataset'] == 'AF' for p in pts), sum(p['dataset'] == 'ZA' for p in pts)]
cases = json.loads(get('/api/cases')[2]); R['cases'] = {k: v['id'] for k, v in cases.items() if k != 'note'}
bad = []; mism = []
for p in pts:
    d = json.loads(get('/api/points/' + p['id'])[2])
    if not all(d['commentary'].get(k) for k in 'ABCD') or d['input'] is None: bad.append(p['id']); continue
    players = [x.split('.')[-1] for x in d['name_mapping'].values()] if d['name_mapping'] else ['위쪽 선수', '아래쪽 선수']
    lv = post({**d['input'], 'text': d['commentary']['C'], 'players': players})
    if d['D_source'] != 'hold_inconsistent_input' and lv.get('D') != d['commentary']['D']: mism.append(p['id'])
R['detail_complete'] = [len(pts) - len(bad), bad[:5]]
R['live_recomputed_D_equals_saved_D'] = [len(pts) - len(mism), mism[:10]]
for v in ('AF_S1', 'AF_S2', 'AF_S3', 'ZA_set_02'):
    s, h, b = get('/video/' + v, {'Range': 'bytes=0-1023'}); R['video_' + v] = [s, h.get('Content-Type'), h.get('Content-Range'), len(b), b[4:8] == b'ftyp']
lv = post({'server': '즈베레프', 'point_winner': '즈베레프', 'finish_type': '서브 에이스', 'text': '상대가 손쓸 수 없는 서브, 드베레프의 에이스입니다.', 'players': ['즈베레프', '알카라스']})
R['live_example'] = {'A': lv['A'], 'verdict': lv['check']['verdict'], 'errors': lv['check']['errors'], 'D': lv['D'], 'D_source': lv['D_source']}
json.dump(R, open('verify_result.json', 'w'), ensure_ascii=False, indent=1); print(json.dumps(R, ensure_ascii=False, indent=1))
