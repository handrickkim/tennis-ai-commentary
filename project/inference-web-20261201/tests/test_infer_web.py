"""추론 웹 흐름 시험(mock 백엔드, CPU, scratch jobs 폴더, 기존 영상은 읽기만). usage: test_infer_web.py <scratch>"""
import json, sys, threading, time, urllib.request, urllib.error
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; P = HERE.parent; sys.dont_write_bytecode = True; sys.path.insert(0, str(HERE))
import infer_server as I  # noqa: E402
work = Path(sys.argv[1]).resolve(); work.mkdir(parents=True, exist_ok=True); res = []
def check(n, c, info=''): res.append((n, bool(c))); print(('PASS ' if c else 'FAIL ') + n + ('' if c else f' — {info}'), flush=True)
I.CFG.update({'backend': 'mock', 'port': 0, 'jobs_dir': str(work / 'jobs'), 'max_upload_mb': 20, 'min_seconds': 1.0, 'max_seconds': 90.0}); (work / 'jobs').mkdir(exist_ok=True)
I.BACKEND = I.MockBackend(); srv = I.Server(('127.0.0.1', 0), I.H); I.H.log_message = lambda *a: None
threading.Thread(target=srv.serve_forever, daemon=True).start(); base = f'http://127.0.0.1:{srv.server_port}'
def req(path, data=None, headers=None):
    r = urllib.request.Request(base + path, data=data, headers=headers or {}, method='POST' if data is not None else 'GET')
    try:
        with urllib.request.urlopen(r, timeout=60) as x: return x.status, x.read(), dict(x.headers)
    except urllib.error.HTTPError as e: return e.code, e.read(), dict(e.headers)
    except urllib.error.URLError: return 'closed', b'', {}   # 서버가 본문을 읽지 않고 거부 후 연결 종료
st, b, _ = req('/'); check('화면 200', st == 200 and b'app.js' in b)
cfg = json.loads(req('/api/config')[1]); check('설정 API: mock 표시', cfg['mock'] is True and cfg['binding'] == '127.0.0.1')
clip = sorted((P / 'semiauto-commentary/previews').glob('M02_*.webm'))[0]; data = clip.read_bytes()
st, b, _ = req('/api/jobs', data, {'Content-Type': 'application/octet-stream', 'X-Filename': 'point.webm'}); jid = json.loads(b).get('id'); check('업로드 202', st == 202 and jid)
for _ in range(120):
    j = json.loads(req(f'/api/jobs/{jid}')[1])
    if j['step'] in ('done', 'error'): break
    time.sleep(0.5)
check('처리 단계 순서(검증→추출→추론→해설→완료)', [h['step'] for h in j['history']] == ['uploaded', 'validating', 'extracting', 'inferring', 'commentary', 'done'], str(j.get('history')) + str(j.get('error')))
r = j.get('result', {})
check('결과: MOCK 명시', r.get('mock') is True and 'MOCK' in (r.get('notice') or '') and r.get('backend') == 'mock')
check('결과: 5항목 JSON', set(r.get('match_info', {})) == {'server', 'shot_count', 'last_shot', 'end_phase', 'point_winner'})
check('결과: v2 해설 문장', bool(r.get('commentary', {}).get('text')) and r['commentary']['route'] in ('normal', 'hold', 'safe', 'fallback') or bool(r.get('commentary', {}).get('text')))
nf = len(list((work / 'jobs' / jid / 'frames').glob('*.png'))); dur = r['video']['duration']
exp = 8 if dur <= 5 else 12 if dur <= 10 else 16
check(f'프레임 variable16({dur}s → {exp}장)', nf == r['frames'] and abs(nf - exp) <= 1, f'{nf}')
st, b, h = req(f'/api/jobs/{jid}/result.json'); check('JSON 다운로드', st == 200 and 'attachment' in h.get('Content-Disposition', '') and json.loads(b)['job_id'] == jid)
st, b, h = req(f'/api/jobs/{jid}/commentary.txt'); check('해설 텍스트 다운로드', st == 200 and b.decode().strip() == r['commentary']['text'])
st, b, h = req(f'/api/jobs/{jid}/video', headers={'Range': 'bytes=0-99'}); check('영상 Range 206', st == 206 and len(b) == 100)
st, b, _ = req('/api/jobs', b'x' * 10, {'Content-Type': 'application/octet-stream', 'X-Filename': 'a.avi'}); check('지원 안 하는 형식 거부(415 또는 연결 종료)', st in (415, 'closed'))
try: st = req('/api/jobs', b'x' * (21 * 2 ** 20), {'X-Filename': 'big.mp4'})[0]
except urllib.error.URLError: st = 'closed'   # 413 응답 후 서버가 본문을 읽지 않고 연결을 닫음
check('크기 초과 거부(413 또는 연결 종료)', st in (413, 'closed'))
st, b, _ = req('/api/jobs', b'not a video' * 100, {'X-Filename': 'bad.mp4'}); jb = json.loads(b)['id']
for _ in range(40):
    j = json.loads(req(f'/api/jobs/{jb}')[1])
    if j['step'] in ('done', 'error'): break
    time.sleep(0.3)
check('깨진 영상 → 오류 단계·메시지', j['step'] == 'error' and '읽을 수 없습니다' in (j.get('error') or ''), str(j))
st, b, _ = req(f'/api/jobs/{jb}/result.json'); check('오류 작업 결과 다운로드 409', st == 409)
st, b, _ = req('/api/jobs', data, {'X-Filename': 'p.webm', 'Origin': 'http://evil.example'}); check('다른 출처 업로드 거부(403 또는 연결 종료)', st in (403, 'closed'))
try: I.QwenBackend(work / 'no_adapter'); ok = False
except SystemExit as e: ok = '어댑터 없음' in str(e)
check('qwen 백엔드: 어댑터 경로 확인(GPU 로드 없음)', ok)
q = I.QwenBackend(P / 'experiments/tennisvl-qlora-20261128/runs/r1/adapters/epoch2'); check('qwen 백엔드: 설정 경로로 생성, 첫 요청 전 모델 미로드', q.model is None)
srv.shutdown(); nf = sum(not ok for _, ok in res); print(f'\n{len(res) - nf}/{len(res)} passed'); sys.exit(1 if nf else 0)
