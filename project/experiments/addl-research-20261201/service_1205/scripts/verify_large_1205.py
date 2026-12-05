"""ImportError 수정 후 실제 검증(8783, 실제 모델). 결과 results/verify_large_1205.json(있으면 거부).
순서는 오류 재현 조건과 같다: ① 소용량 포인트 추론을 먼저 해 모델을 적재(경로 순서 오염 조건)
② 검증 규칙 확인(2 GB 세션 생성·취소, 상한 초과·형식 오류 거부) ③ 200 MB 이상 전체 경기 청크 업로드(즈베알카 2세트 343 MB) → 자동 분할 → 순차 추론 → timeline.json
④ 오류가 났던 서버 영상(조코비치.mp4) 재분석 ⑤ 소용량 포인트 재확인. 서버 RSS·GPU 메모리를 2초마다 기록."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import hashlib, json, subprocess, sys, threading, time, urllib.error, urllib.request
from pathlib import Path
S = Path(__file__).resolve().parents[1]; OUT = S / 'results/verify_large_1205.json'
if OUT.exists(): sys.exit('이미 있음')
B = 'http://127.0.0.1:8783'; PID = int((S / 'logs/server_8783.pid').read_text()); P = Path((_WS + '/tennis-commentary'))
POINT = P / 'experiments/tennisvl-qlora-20261128/data/clips/20230127-M-Australian_Open-SF-Stefanos_Tsitsipas-Karen_Khachanov_207340_207507.mp4'
BIG = P / 'full-match-videos/zverev-alcaraz/즈베알카2SET.mp4'
res = {'started': time.strftime('%F %T')}; mon = {'rss_mib': [], 'gpu_mib': []}; stop = False


def monitor():
    while not stop:
        try:
            st = Path(f'/proc/{PID}/status').read_text(); mon['rss_mib'].append(int([l for l in st.splitlines() if l.startswith('VmRSS')][0].split()[1]) // 1024)
            g = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip(); mon['gpu_mib'].append(int(g))
        except Exception: pass
        time.sleep(2)


def call(path, data=None, method=None, headers=None, raw=False, timeout=600):
    r = urllib.request.Request(B + path, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as x: b = x.read(); return x.status, (b if raw else json.loads(b)), dict(x.headers)
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read() or b'{}'), dict(e.headers)


def j(path, obj): return call(path, json.dumps(obj).encode(), 'POST', {'Content-Type': 'application/json'})


def wait(jid, limit=3600):
    t0 = time.time()
    while True:
        c, d, _ = call(f'/api/jobs/{jid}')
        if d['step'] in ('done', 'error') or time.time() - t0 > limit: return d, round(time.time() - t0, 1)
        time.sleep(3)


def point(tag):
    t0 = time.time(); c, d, _ = call('/api/jobs', POINT.read_bytes(), 'POST', {'Content-Type': 'application/octet-stream', 'X-Filename': f'{tag}.mp4'})
    r, _ = wait(d['id'], 300); x = r.get('result') or {}
    return {'job': d['id'], 'step': r['step'], 'error': r.get('error'), 'wall_s': round(time.time() - t0, 1), 'raw_output': x.get('raw_output'), 'commentary': (x.get('commentary') or {}).get('text')}


threading.Thread(target=monitor, daemon=True).start()
res['1_point_first'] = point('verify_first')
# ② 검증 규칙
cfg = call('/api/config')[1]; v = {}
c, d, _ = j('/api/uploads', {'name': 'two_gb.mp4', 'size': 2 * 2 ** 30, 'chunk': 10485760}); v['create_2GB'] = {'status': c, 'n_chunks': d.get('n_chunks')}
if c == 201: v['cancel_2GB'] = call(f"/api/uploads/{d['id']}", method='DELETE')[0]
for name, size, key in (('too_big.mp4', 11 * 2 ** 30, 'reject_11GB'), ('doc.txt', 1000, 'reject_txt'), ('zero.mp4', 0, 'reject_zero')):
    c, d, _ = j('/api/uploads', {'name': name, 'size': size, 'chunk': 10485760}); v[key] = {'status': c, 'error': d.get('error')}
res['2_validation'] = v
# ③ 대용량 청크 업로드 → 분할 → 추론
size = BIG.stat().st_size; t0 = time.time(); c, s, _ = j('/api/uploads', {'name': BIG.name, 'size': size, 'chunk': 10485760}); sid = s['id']; h = hashlib.sha256()
with open(BIG, 'rb') as f:
    for i in range(s['n_chunks']):
        b = f.read(10485760); h.update(b)
        c, _, _ = call(f'/api/uploads/{sid}/chunks/{i}', b, 'PUT', {'Content-Type': 'application/octet-stream', 'X-Chunk-SHA256': hashlib.sha256(b).hexdigest()})
        assert c == 200, (i, c)
c, d, _ = j(f'/api/uploads/{sid}/complete', {'method': 'auto', 'analyze': True}); up_s = round(time.time() - t0, 1)
r, dur = wait(d['job']); tl = (r.get('result') or {})
c2, tj, _ = call(f"/api/jobs/{d['job']}/timeline.json", raw=True)
res['3_large_upload'] = {'file': BIG.name, 'bytes': size, 'upload_status': c, 'upload_seconds': up_s, 'sha_match': d.get('sha256') == h.hexdigest(), 'job': d['job'],
                         'step': r['step'], 'error': r.get('error'), 'analysis_seconds': dur, 'summary': r.get('summary'), 'timeline_download': {'status': c2, 'bytes': len(tj) if c2 == 200 else None},
                         'session_dir_left': (S / 'demo_jobs/upload_sessions' / sid).exists() and any((S / 'demo_jobs/upload_sessions' / sid).glob('data.part'))}
if c2 == 200:
    T = json.loads(tj); pts = T.get('points') or []
    res['3_large_upload']['timeline'] = {'n_points': len(pts), 'counts': T.get('counts'), 'mock': T.get('mock'), 'duration_seconds': T.get('duration_seconds'), 'segmenter': T.get('segmenter'),
                                         'with_commentary': sum(bool((p.get('result') or {}).get('commentary')) for p in pts),
                                         'example': next(({'point_id': p['point_id'], 'segment': p['result'].get('segment'), 'match_info': p['result'].get('match_info'), 'commentary': p['result'].get('commentary')}
                                                          for p in pts if (p.get('result') or {}).get('status') == 'ok'), None)}
# ④ 오류가 났던 서버 영상
lib = call('/api/library')[1]['items']; it = [x for x in lib if x['name'].endswith('조코비치.mp4')][0]
c, d, _ = j(f"/api/library/{it['id']}/analyze", {'method': 'auto', 'analyze': True}); r, dur = wait(d['job'])
res['4_library_joko'] = {'job': d['job'], 'step': r['step'], 'error': r.get('error'), 'seconds': dur, 'summary': r.get('summary'), 'counts': (r.get('result') or {}).get('counts')}
res['5_point_after'] = point('verify_after')
stop = True; time.sleep(2)
res['resources'] = {'server_rss_mib_max': max(mon['rss_mib'] or [0]), 'server_rss_mib_first': (mon['rss_mib'] or [0])[0], 'server_rss_mib_last': (mon['rss_mib'] or [0])[-1],
                    'gpu_used_mib_max': max(mon['gpu_mib'] or [0]), 'samples': len(mon['rss_mib'])}
res['finished'] = time.strftime('%F %T'); OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False, indent=1)[:5000])
