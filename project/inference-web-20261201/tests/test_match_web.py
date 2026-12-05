"""대용량 업로드·서버 영상 선택·전체 경기 분석 시험(mock 백엔드, CPU, scratch 만 씀). usage: test_match_web.py <scratch> <test_video.mp4> <gold_json>"""
import hashlib, json, os, shutil, sys, threading, time, urllib.request, urllib.error
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; P = HERE.parent; sys.dont_write_bytecode = True; sys.path.insert(0, str(HERE))
import infer_server as I  # noqa: E402
from chunked_upload import UploadStore, UploadError  # noqa: E402
from library import Library  # noqa: E402
work = Path(sys.argv[1]).resolve(); vid = Path(sys.argv[2]); gold = json.loads(sys.argv[3]); res = []
for d in ('jobs', 'upload_sessions', 'match_uploads', 'fakeproj'): shutil.rmtree(work / d, ignore_errors=True)
def check(n, c, info=''): res.append((n, bool(c))); print(('PASS ' if c else 'FAIL ') + n + ('' if c else f' — {info}'), flush=True)
CH = 1 << 20
cfg = {'backend': 'mock', 'jobs_dir': str(work / 'jobs'), 'max_upload_mb': 20, 'min_seconds': 1.0, 'max_seconds': 90.0, 'chunk_bytes': CH, 'match_max_bytes': 64 * CH,
       'match_min_seconds': 30.0, 'match_max_seconds': 14400.0, 'max_upload_sessions': 2, 'max_pending_bytes': 100 * CH, 'disk_reserve_gb': 1, 'upload_ttl_hours': 24, 'match_include_review': True}
data = vid.read_bytes(); full_sha = hashlib.sha256(data).hexdigest(); n = -(-len(data) // CH)
# ---- 1. 업로드 저장소(직접)
U = UploadStore(work / 'upload_sessions', cfg)
class R:
    def __init__(self, b): self.b, self.i = b, 0
    def read(self, k): x = self.b[self.i:self.i + k]; self.i += k; return x
put = lambda sid, i, b, h=None: U.put_chunk(sid, i, len(b), R(b), h or hashlib.sha256(b).hexdigest())
chunk = lambda i: data[i * CH:(i + 1) * CH]
for args, code in ((('a.avi', 100), 415), (('a.mp4', 65 * CH), 413)):
    try: U.create(*args); ok = False
    except UploadError as e: ok = e.code == code
    check(f'세션 생성 거부 {code}', ok)
U.cfg = {**cfg, 'disk_reserve_gb': 10 ** 6}
try: U.create('a.mp4', 10); ok = False
except UploadError as e: ok = e.code == 507
check('디스크 여유 부족 507', ok); U.cfg = cfg
s = U.create('match.mp4', len(data)); sid = s['id']
check('청크 수 계산', s['n_chunks'] == n and s['missing'] == list(range(n)))
for i in [n - 1, 3, 0]: put(sid, i, chunk(i))   # 순서 무관
try: put(sid, 5, chunk(5), '0' * 64); ok = False
except UploadError as e: ok = e.code == 422
check('SHA-256 불일치 청크 거부(전송 오류)', ok and 5 not in U.status(sid)['received'])
try: U.put_chunk(sid, 6, 10, R(b'x' * 10), hashlib.sha256(b'x' * 10).hexdigest()); ok = False
except UploadError: ok = True
check('청크 길이 불일치 거부', ok)
try: U.complete(sid, work / 'match_uploads'); ok = False
except UploadError as e: ok = e.code == 409
check('누락 청크 있으면 복원 거부', ok)
U2 = UploadStore(work / 'upload_sessions', cfg); st = U2.status(sid)   # 서버 재시작 후 재개
check('재시작 후 재개 상태(받은 청크 3개)', sorted(st['received']) == sorted([0, 3, n - 1]))
for i in st['missing']: put(sid, i, chunk(i))
r = U.complete(sid, work / 'match_uploads')
check('원본 복원·전체 SHA-256 일치', r['sha256'] == full_sha and Path(r['final_path']).read_bytes() == data)
s2 = U.create('x.mp4', 3 * CH); s3 = U.create('y.mp4', 3 * CH)
try: U.create('z.mp4', CH); ok = False
except UploadError as e: ok = e.code == 429
check('동시 세션 상한 429', ok)
U.cancel(s2['id']); check('취소 → 임시 폴더 삭제', not (work / 'upload_sessions' / s2['id']).exists())
j = json.loads((work / 'upload_sessions' / s3['id'] / 'session.json').read_text()); j['touched'] -= 25 * 3600
(work / 'upload_sessions' / s3['id'] / 'session.json').write_text(json.dumps(j)); gone = U.cleanup()
check('만료 세션 정리(24시간)', s3['id'] in gone and (work / 'upload_sessions' / sid).exists())
# ---- 2. 서버 영상 선택(가짜 프로젝트에서 심볼릭 링크·제외 경로 시험 + 실제 설정 목록)
fp = work / 'fakeproj'; (fp / 'full-match-videos/a').mkdir(parents=True); (fp / 'match-videos/alcaraz-fritz').mkdir(parents=True); (fp / 'outside').mkdir()
shutil.copy(vid, fp / 'full-match-videos/a/ok.mp4'); (fp / 'outside/secret.mp4').write_bytes(b'x' * 100); (fp / 'match-videos/alcaraz-fritz/af.mp4').write_bytes(b'x' * 100)
os.symlink(fp / 'outside/secret.mp4', fp / 'full-match-videos/a/link.mp4'); os.symlink(fp / 'outside', fp / 'full-match-videos/linkdir')
(fp / 'full-match-videos/a/notes.txt').write_text('x'); (fp / 'match-videos/clips').mkdir(); (fp / 'match-videos/clips/c.mp4').write_bytes(b'x')
L = Library(fp, ['full-match-videos', 'match-videos'], ['match-videos/alcaraz-fritz']); names = [x['name'] for x in L.listing()]
check('승인 폴더의 일반 영상만 목록', names == ['full-match-videos/a/ok.mp4'], str(names))
check('심볼릭 링크 파일·폴더, 제외 경로(AF), 학습·평가 폴더명(clips), 비영상 제외', not any(k in ' '.join(names) for k in ('link', 'secret', 'alcaraz-fritz', 'clips', 'notes')))
try: L.get('../../etc/passwd'); ok = False
except KeyError: ok = True
check('ID 가 아닌 경로 입력 거부', ok)
try: Library(fp, ['experiments/x']); ok = False
except ValueError: ok = True
check('학습·평가 폴더를 루트로 지정 불가', ok)
RL = Library(P, ['full-match-videos', 'match-videos'], ['match-videos/alcaraz-fritz']); rn = [x['name'] for x in RL.listing()]
check('실제 설정: ZA 세트 영상 포함, AF 제외', any('즈베알카1SET' in x for x in rn) and not any('alcaraz-fritz' in x for x in rn), str(rn))
# ---- 3·4. HTTP 전체 흐름(mock): 청크 업로드 → 복원 → 전체 경기 분석 → 타임라인 / 서버 영상 선택 → 분석
I.CFG.clear(); I.CFG.update(cfg); I.BACKEND = I.MockBackend(); (work / 'jobs').mkdir(exist_ok=True); I.init_stores(); I.LIB = L
srv = I.Server(('127.0.0.1', 0), I.H); I.H.log_message = lambda *a: None; threading.Thread(target=srv.serve_forever, daemon=True).start(); base = f'http://127.0.0.1:{srv.server_port}'
def req(path, data=None, headers=None, method=None):
    rq = urllib.request.Request(base + path, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(rq, timeout=120) as x: return x.status, json.loads(x.read() or b'{}')
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read() or b'{}')
jh = {'Content-Type': 'application/json'}
st, s = req('/api/uploads', json.dumps({'name': 'm.mp4', 'size': len(data)}).encode(), jh); sid = s['id']
for i in range(n):
    st, _ = req(f'/api/uploads/{sid}/chunks/{i}', chunk(i), {'Content-Type': 'application/octet-stream', 'X-Chunk-SHA256': hashlib.sha256(chunk(i)).hexdigest()}, 'PUT')
st, b = req(f'/api/uploads/{sid}/complete', b'{}', jh); jid = b.get('job')
check('HTTP 청크 업로드 → 복원 → 분석 작업 생성', st == 202 and b.get('sha256') == full_sha, str(b))
t0 = time.time()
while time.time() - t0 < 900:
    st, j = req(f'/api/jobs/{jid}')
    if j['step'] in ('done', 'error'): break
    time.sleep(2)
tl = j.get('result') or {}
check('전체 경기 분석 완료(mock, 단계 기록)', j['step'] == 'done' and tl.get('mock') is True, str(j.get('error')))
act = [p for p in tl.get('points', []) if p['state'] == 'active']
segs = [(p['start_seconds'], p['end_seconds']) for p in act]
hit = sum(any(a - 1.0 <= (gs + ge) / 2 <= b + 1.0 for a, b in segs) for gs, ge in gold)
print(f"  규칙 {tl.get('segmenter')}({tl.get('segmenter_method')}), 후보 {tl.get('rule_summary')}, 분석 {tl['counts']['analyzed']}, 정답 {len(gold)} 중 포함 {hit}", flush=True)
check('타임라인: 포인트별 5항목·해설·시각·origin=auto', tl['counts']['analyzed'] == len(act) > 0 and all(p['result']['status'] == 'ok' and p['result']['commentary']['text'] and p['origin'] == 'auto' for p in act))
st, _ = req(f'/api/jobs/{jid}/timeline.json'); check('타임라인 다운로드', st == 200)
jd = work / 'jobs' / jid; seg_sha = hashlib.sha256((jd / 'segments.json').read_bytes()).hexdigest(); rev = tl['segment_revision']; p0, p1 = act[0], act[1]
E = lambda body: req(f'/api/jobs/{jid}/segments', json.dumps(body).encode(), jh)
st, b = E({'op': 'adjust', 'point_id': p0['point_id'], 'start_seconds': p0['start_seconds'] + 0.5, 'end_seconds': p0['end_seconds'], 'revision': rev}); rev = b.get('revision', rev)
q0 = next(p for p in b['timeline']['points'] if p['point_id'] == p0['point_id'])
check('시간 수정 → origin auto_adjusted·결과 stale 표시', st == 200 and q0['origin'] == 'auto_adjusted' and q0['result_stale'] is True and q0['auto_seconds'] == [p0['start_seconds'], p0['end_seconds']])
st, b = E({'op': 'adjust', 'point_id': p0['point_id'], 'start_seconds': p0['start_seconds'], 'end_seconds': p1['start_seconds'] + 1, 'revision': rev}); check('겹치는 구간 거부 409', st == 409)
st, b = E({'op': 'delete', 'point_id': p1['point_id'], 'revision': rev - 1}); check('오래된 revision 거부 409', st == 409)
st, b = E({'op': 'delete', 'point_id': p1['point_id'], 'revision': rev}); rev = b.get('revision', rev); check('삭제 → state deleted', st == 200 and next(p for p in b['timeline']['points'] if p['point_id'] == p1['point_id'])['state'] == 'deleted')
gap = (p1['start_seconds'] + 0.2, p1['end_seconds'] - 0.2)
st, b = E({'op': 'add', 'start_seconds': gap[0], 'end_seconds': gap[1], 'revision': rev}); rev = b.get('revision', rev); uid = b.get('point_id')
check('수동 추가 → U001·origin user_added', st == 200 and uid == 'U001' and next(p for p in b['timeline']['points'] if p['point_id'] == uid)['origin'] == 'user_added')
check('자동 분할 원본(segments.json) 불변·수정 이력 기록', hashlib.sha256((jd / 'segments.json').read_bytes()).hexdigest() == seg_sha and len(json.loads((jd / 'segments_user.json').read_text())['history']) == 3)
before = {p.name: p.stat().st_mtime for p in (jd / 'point_results').iterdir()}
st, b = req(f'/api/jobs/{jid}/analyze', json.dumps({'point_ids': [p0['point_id'], uid]}).encode(), jh); check('선택 포인트만 분석 요청 202', st == 202 and b['points'] == [p0['point_id'], uid])
while True:
    st, j = req(f'/api/jobs/{jid}')
    if j['step'] in ('done', 'error'): break
    time.sleep(1)
after = {p.name: p.stat().st_mtime for p in (jd / 'point_results').iterdir()}
changed = {k for k in after if before.get(k) != after[k]}
t2 = j['result']; q0 = next(p for p in t2['points'] if p['point_id'] == p0['point_id']); qu = next(p for p in t2['points'] if p['point_id'] == uid)
check('선택한 2개만 다시 분석(나머지 결과 보존)·stale 해제', changed == {f'{p0["point_id"]}.json', f'{uid}.json'} and q0['result_stale'] is False and qu['result']['status'] == 'ok', str(changed))
st, b = req(f'/api/jobs/{jid}/analyze', json.dumps({'point_ids': [p1['point_id']]}).encode(), jh); check('삭제된 포인트 분석 거부', st == 400)
lid = L.listing()[0]['id']; st, b = req(f'/api/library/{lid}/analyze', json.dumps({'method': 'af', 'analyze': False}).encode(), jh)
check('서버 영상 선택 → 분석 작업(복사 없음)', st == 202 and not any((work / 'jobs' / b['job']).glob('*.mp4')))
while True:
    st, j = req(f'/api/jobs/{b["job"]}')
    if j['step'] in ('done', 'error'): break
    time.sleep(1)
check('수동 규칙 선택(AF)·분할만(분석 안 함)', j['result']['segmenter'] == 'af' and j['result']['segmenter_method'] == 'af' and j['result']['counts']['analyzed'] == 0, str(j.get('error')))
st, b = req(f'/api/library/{lid}/analyze', json.dumps({'method': 'xx'}).encode(), jh); check('잘못된 규칙 값 거부', st == 400)
st, b = req('/api/library/0123456789abcdef/analyze', b'{}', jh); check('목록에 없는 ID 404', st == 404)
srv.shutdown(); nf = sum(not ok for _, ok in res); print(f'\n{len(res) - nf}/{len(res)} passed'); sys.exit(1 if nf else 0)
