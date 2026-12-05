"""TennisCast AI 실제 추론 웹(개발판, 127.0.0.1 전용). 포인트 영상 업로드 → 입력 검증 → variable16 프레임 추출 → 모델 추론 → 5항목 JSON → v2 한국어 해설.

usage: $TENNIS_WORKSPACE/tennis-vlm-env/bin/python -I -B infer_server.py [--config config.json]
- 설정(config.json): backend = "mock" | "qwen", adapter = 최종 체크포인트 경로(선정 후 이 값만 바꿈), port, 업로드 제한.
- mock: GPU·모델을 쓰지 않는 흐름 시험용. 결과에 "MOCK — 실제 모델 추론 아님"을 표시하고 JSON 에 "mock": true 를 넣는다.
- qwen: r1 evaluate.py 와 같은 경로(ft.load_base + PeftModel, c3.encode, PROMPT5, greedy 64 토큰, c3.parse, evaluate.norm_pred). 첫 요청 때 1회 로드.
         GPU 에 다른 작업이 있으면 시작하지 않는다(train.gpu_free_or_exit 와 같은 검사). 학습 중에는 쓰지 않는다.
재사용: 기존 semiauto-commentary/server.py Handler(로컬 Host·Origin 검사, 보안 헤더, 영상 Range), fullmatch extract_frames_var(var_indices·save,
        r1 extract_frames.work 와 같은 variable16 규칙), bridge_v2(규칙 기반 해설·사실 점검). 기존 서버·파일은 수정하지 않는다.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, re, shutil, sys, threading, time, uuid
from pathlib import Path
from urllib.parse import urlsplit
HERE = Path(__file__).resolve().parent; P = HERE.parent; X = P / 'experiments'
SEMI = P / 'semiauto-commentary'; R1 = X / 'tennisvl-qlora-20261128'
sys.dont_write_bytecode = True
for p in (SEMI, X / 'fullmatch-zverev-alcaraz-20261123', X / 'tennisvl-commentary-bridge-v2-20261128', R1 / 'scripts', X / 'multimodal-core3-20261122'):
    sys.path.insert(0, str(p))
_spec = importlib.util.spec_from_file_location('semiauto_server', SEMI / 'server.py'); S = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(S)
from http.server import ThreadingHTTPServer  # noqa: E402
import bridge_v2 as V2  # noqa: E402
sys.path.insert(0, str(HERE))
from chunked_upload import UploadStore, UploadError  # noqa: E402
from library import Library  # noqa: E402
import match_analysis as MA  # noqa: E402
UPLOADS = LIB = None
MATCH_SEM = threading.Semaphore(1)   # 전체 경기 분석은 한 번에 하나(GPU 중복 실행 방지). qwen 백엔드는 추가로 자체 lock

FIELDS = ('server', 'shot_count', 'last_shot', 'end_phase', 'point_winner')
BROWSER = {'avc1', 'h264', 'vp80', 'vp90', 'vp08', 'vp09', 'av01'}
STEPS = ('uploaded', 'validating', 'extracting', 'inferring', 'commentary', 'done')
CFG = {}


def var_count16(T):   # r1 extract_frames.var_count16 와 같음
    return min(8 if T <= 5 else 12 if T <= 10 else 16 if T <= 20 else 24 if T <= 25 else 32, 16)


# ---------------------------------------------------------------- 추론 백엔드
class MockBackend:
    name = 'mock'
    def predict(self, clip, job_id):
        """실제 모델이 아니다. 영상 해시로 정해지는 고정 값(흐름 시험용)."""
        h = int(hashlib.sha256(job_id.encode()).hexdigest(), 16)
        side = ('위쪽', '아래쪽')[h % 2]; n = 1 + h % 9
        p = {'server': side, 'shot_count': n, 'last_shot': '서브' if n == 1 else ('포핸드', '백핸드')[h // 7 % 2],
             'end_phase': '서브 종료' if n <= 2 else '랠리 종료', 'point_winner': ('위쪽', '아래쪽')[h // 3 % 2]}
        return {'raw_output': 'MOCK ' + json.dumps(p, ensure_ascii=False), 'parsed': True, 'pred': p, 'mock': True, 'seconds': 0.0}


class QwenBackend:
    name = 'qwen'
    def __init__(self, adapter):
        self.adapter = Path(adapter); self.lock = threading.Lock(); self.model = None
        if not (self.adapter / 'adapter_model.safetensors').exists(): raise SystemExit(f'어댑터 없음: {self.adapter}')

    def _load(self):
        import train as T
        import evaluate as E
        from peft import PeftModel
        try: T.gpu_free_or_exit()   # 다른 GPU 작업이 있으면 중단
        except SystemExit as e:
            why = ' '.join(str(e.code if e.code is not None else e).split())[:160]
            raise ValueError('실제 모델을 올릴 수 없습니다(GPU 사용 중 또는 환경 설정): ' + why) from None   # 작업 스레드가 조용히 죽지 않게 오류로 표시(mock 대체 없음)
        import torch
        t0 = time.time(); self.T, self.E, self.c3, self.ft = T, E, T.c3, T.c3.ft
        self.processor = self.ft.load_processor(); base = self.ft.load_base(training=False)
        self.model = PeftModel.from_pretrained(base, self.adapter, adapter_name='final'); self.model.eval(); self.c3.PROMPT = T.PROMPT5
        torch.cuda.reset_peak_memory_stats(0); self.load_seconds = round(time.time() - t0, 2)
        print(json.dumps({'qwen_stats': 'model_loaded', 'load_seconds': self.load_seconds, 'reserved_gib': round(torch.cuda.memory_reserved(0) / 2 ** 30, 2)}), flush=True)

    def predict(self, clip, job_id):
        with self.lock:
            if self.model is None: self._load()
            t0 = time.time(); b, info = self.c3.encode(self.processor, clip)
            text, _ = self.ft.generate(self.model, self.processor, {k: v.to(0) for k, v in b.items()}, max_new_tokens=64)
            strict, p = self.c3.parse(text); sec = round(time.time() - t0, 2)
            import torch
            print(json.dumps({'qwen_stats': 'predict', 'job': job_id[:12], 'seconds': sec, 'peak_reserved_gib': round(torch.cuda.max_memory_reserved(0) / 2 ** 30, 2)}), flush=True)
            return {'raw_output': text, 'parsed': p is not None, 'strict': strict, 'pred': self.E.norm_pred('final', p), 'mock': False,
                    'seconds': sec, 'adapter': str(self.adapter), 'video_tokens': info.get('video_tokens')}


# ---------------------------------------------------------------- 작업 처리
JOBS, LOCK = {}, threading.Lock()


def jdir(jid): return Path(CFG['jobs_dir']) / jid


def save_job(job):
    (jdir(job['id']) / 'job.json').write_text(json.dumps(job, ensure_ascii=False, indent=1))


def set_step(job, step, **kw):
    with LOCK:
        job.update(step=step, **kw); job['history'].append({'step': step, 'at': time.strftime('%H:%M:%S')}); save_job(job)


def validate_video(path, mode='point'):
    import cv2
    c = cv2.VideoCapture(str(path)); n = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); fps = c.get(cv2.CAP_PROP_FPS)
    w, h = int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)); cc = int(c.get(cv2.CAP_PROP_FOURCC)); ok, _ = c.read(); c.release()
    fourcc = ''.join(chr((cc >> 8 * i) & 0xFF) for i in range(4)).strip('\x00 ')
    if not ok or not fps or n < 8: raise ValueError(f'영상을 읽을 수 없습니다(프레임 {n}, fps {fps:.2f}).')
    dur = n / fps
    lo, hi = (CFG['min_seconds'], CFG['max_seconds']) if mode == 'point' else (CFG['match_min_seconds'], CFG['match_max_seconds'])
    if not (lo <= dur <= hi): raise ValueError(f'{"포인트" if mode == "point" else "전체 경기"} 영상 길이는 {lo}–{hi}초여야 합니다(현재 {dur:.1f}초).')
    return {'frames': n, 'fps': round(fps, 3), 'duration': round(dur, 2), 'width': w, 'height': h, 'fourcc': fourcc, 'browser_playable': fourcc.lower() in BROWSER}


def extract(path, out):
    import cv2
    import extract_frames_var as xf
    xf.var_count = var_count16
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx, info = xf.var_indices(0, n, fps); out.mkdir(parents=True, exist_ok=True)
    frames = [xf.save(cap, i, out / f'f{k:02d}_{i:05d}.png', fps)[0] for k, i in enumerate(idx)]; cap.release()
    return {'frames': frames, 'source_frames': n, 'source_fps': fps, 'rule': {k: (round(v, 2) if isinstance(v, float) else v) for k, v in info.items()}}


def commentary(pred, jid):
    inp = {'server': pred.get('server'), 'point_winner': pred.get('point_winner'), 'rally_count': pred.get('shot_count'), 'last_shot': pred.get('last_shot'),
           'serve_or_rally': pred.get('end_phase'), 'players': {}}
    if pred.get('last_shot') in ('포핸드', '백핸드'): inp['uncertain'] = ['last_shot']   # compare_models·평가와 같은 입력 규칙
    o = V2.bridge_v2(inp, seed_key=jid)
    return {'route': o['route'], 'text': o['text'], 'version': o.get('version', 'v2'), 'notes': o.get('notes')}


def run_job(job):
    jid = job['id']; d = jdir(jid); video = d / job['video_file']
    try:
        set_step(job, 'validating'); job['video'] = validate_video(video)
        set_step(job, 'extracting'); clip = extract(video, d / 'frames'); job['frames_n'] = len(clip['frames']); job['frame_rule'] = clip['rule']
        set_step(job, 'inferring'); r = BACKEND.predict(clip, job['sha256'])
        set_step(job, 'commentary'); c = commentary(r['pred'] or {}, jid)
        result = {'job_id': jid, 'mock': r['mock'], 'backend': BACKEND.name, 'notice': 'MOCK — 실제 모델 추론 아님(흐름 시험용 고정 값)' if r['mock'] else None,
                  'adapter': r.get('adapter'), 'video': {'filename': job['original_name'], 'sha256': job['sha256'], **job['video']}, 'frames': job['frames_n'],
                  'match_info': {k: (r['pred'] or {}).get(k) for k in FIELDS}, 'parsed': r['parsed'], 'raw_output': r['raw_output'], 'inference_seconds': r['seconds'],
                  'commentary': c, 'created_at': time.strftime('%Y-%m-%d %H:%M:%S')}
        (d / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=1)); (d / 'commentary.txt').write_text(c['text'] + '\n')
        set_step(job, 'done', mock=r['mock'])
    except Exception as e:   # 처리 오류를 화면에 표시(내부 경로·스택은 job.json 에만)
        set_step(job, 'error', error=str(e)[:300] if isinstance(e, ValueError) else f'처리 중 오류: {type(e).__name__}')
        (d / 'error.txt').write_text(repr(e))


def run_match(job, path, method='auto', analyze_now=True, reanalyze=None):
    jid = job['id']; d = jdir(jid)
    def prog(stage, frac, **kw):
        with LOCK: job['progress'] = {'stage': stage, 'frac': round(frac, 3), **kw}; save_job(job)
    try:
        set_step(job, 'queued')
        with MATCH_SEM:
            if reanalyze is None:
                set_step(job, 'validating'); v = validate_video(path, mode='match'); job['video'] = v
                set_step(job, 'segmenting'); tl = MA.analyze(Path(path), d, BACKEND, commentary, prog, method, analyze_now)
            else:
                set_step(job, 'analyzing'); from segment_edit import MatchSegments
                M = MatchSegments(d); MA.analyze_points(Path(path), d, reanalyze, BACKEND, commentary, M.user['revision'], prog)
                tl = MA.build_timeline(d, Path(path).name, BACKEND.name)
            set_step(job, 'done', mock=tl['mock'], summary=tl['counts'])
    except Exception as e:
        set_step(job, 'error', error=str(e)[:300] if isinstance(e, ValueError) else f'처리 중 오류: {type(e).__name__}'); (d / 'error.txt').write_text(repr(e))


def new_match_job(name, path, source, method='auto', analyze_now=True):
    if method not in ('auto', 'za', 'af'): raise UploadError('분할 규칙은 auto·za·af 중 하나입니다.')
    jid = uuid.uuid4().hex[:12]; jdir(jid).mkdir(parents=True)
    job = {'id': jid, 'type': 'match', 'step': 'uploaded', 'original_name': name[:200], 'source': source, 'video_abs': str(path), 'history': [{'step': 'created', 'at': time.strftime('%H:%M:%S')}]}
    save_job(job); threading.Thread(target=run_match, args=(job, Path(path), method, analyze_now), daemon=True).start(); return job


def body_json(h):
    try: n = int(h.headers.get('Content-Length', '0'))
    except ValueError: n = -1
    if n < 0 or n > S.MAX_BODY: raise UploadError('요청 본문 크기 오류', 413)
    try: return json.loads(h.rfile.read(n).decode() or '{}')
    except ValueError: raise UploadError('JSON 형식 오류')


# ---------------------------------------------------------------- HTTP
class Server(ThreadingHTTPServer):
    daemon_threads = True


class H(S.Handler):
    server_version = 'TennisCastInfer/0.1'

    def serve(self, head):
        path = self.local_path(head)
        if path is None: return
        try:
            if path in ('/', '/index.html'): return self.blob((HERE / 'static/index.html').read_bytes(), 'text/html; charset=utf-8', head=head)
            if path in ('/assets/app.js', '/assets/app.css', '/assets/match.js'):
                return self.blob((HERE / 'static' / path.split('/')[-1]).read_bytes(), 'text/javascript; charset=utf-8' if path.endswith('.js') else 'text/css; charset=utf-8', head=head)
            if path == '/api/config': return self.json({'backend': BACKEND.name, 'mock': BACKEND.name == 'mock', 'adapter': CFG.get('adapter') if BACKEND.name == 'qwen' else None,
                                                        'max_upload_mb': CFG['max_upload_mb'], 'min_seconds': CFG['min_seconds'], 'max_seconds': CFG['max_seconds'], 'binding': '127.0.0.1'}, head=head)
            if path == '/api/library': return self.json({'items': LIB.listing()}, head=head)
            m = re.fullmatch(r'/api/library/([0-9a-f]{16})/video', path)
            if m:
                try: it = LIB.get(m[1])
                except KeyError: return self.json({'error': '목록에 없는 영상입니다.'}, 404, head)
                return self.video(it['path'], m[1], head)
            m = re.fullmatch(r'/api/uploads/([0-9a-f]{16})', path)
            if m:
                try: return self.json(UPLOADS.status(m[1]), head=head)
                except UploadError as e: return self.json({'error': str(e)}, e.code, head)
            m = re.fullmatch(r'/api/jobs/([0-9a-f]{12})(?:/(result\.json|commentary\.txt|timeline\.json|video))?', path)
            if m:
                jid, what = m[1], m[2]; d = jdir(jid)
                if not (d / 'job.json').exists(): return self.json({'error': '없는 작업입니다.'}, 404, head)
                job = json.loads((d / 'job.json').read_text())
                if what is None:
                    out = {k: job.get(k) for k in ('id', 'type', 'step', 'error', 'original_name', 'history', 'video', 'frames_n', 'mock', 'progress', 'summary', 'source')}
                    if job.get('type') == 'match' and (d / 'segments.json').exists() and job.get('step') in ('done', 'error'):
                        out['result'] = MA.build_timeline(d, Path(job['video_abs']).name, BACKEND.name)
                    elif job.get('step') == 'done': out['result'] = json.loads((d / 'result.json').read_text())
                    return self.json(out, head=head)
                if what == 'video': return self.video(Path(job['video_abs']) if job.get('type') == 'match' else d / job['video_file'], jid, head)
                if job.get('step') != 'done': return self.json({'error': '아직 결과가 없습니다.'}, 409, head)
                body = (d / what).read_bytes(); self.send_response(200)
                self.send_header('Content-Type', 'application/json; charset=utf-8' if what.endswith('json') else 'text/plain; charset=utf-8')
                self.send_header('Content-Disposition', f'attachment; filename="tenniscast_{jid}_{what}"'); self.send_header('Content-Length', str(len(body))); self.send_header('Cache-Control', 'no-store'); self.end_headers()
                if not head: self.wfile.write(body)
                return
            self.json({'error': '없는 주소입니다.'}, 404, head)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        path = self.local_path()
        if path is None: return
        origin = self.headers.get('Origin')
        if origin is not None and origin != 'http://' + self.headers.get('Host', ''):
            self.close_connection = True; return self.json({'error': '다른 사이트에서 보낸 요청은 거부합니다.'}, 403)
        if path != '/api/jobs':
            try:
                if path == '/api/uploads':
                    b = body_json(self); return self.json(UPLOADS.create(b.get('name'), b.get('size'), b.get('chunk')), 201)
                m = re.fullmatch(r'/api/uploads/([0-9a-f]{16})/complete', path)
                if m:
                    bj = body_json(self); r = UPLOADS.complete(m[1], Path(CFG['jobs_dir']).parent / 'match_uploads')
                    try: validate_video(r['final_path'], mode='match')
                    except ValueError as e: return self.json({'error': str(e), 'upload': {k: r[k] for k in ('id', 'sha256', 'size')}}, 422)
                    job = new_match_job(r['name'], r['final_path'], 'upload', bj.get('method', 'auto'), bj.get('analyze', True)); return self.json({'job': job['id'], 'sha256': r['sha256'], 'size': r['size']}, 202)
                m = re.fullmatch(r'/api/library/([0-9a-f]{16})/analyze', path)
                if m:
                    bj = body_json(self); it = LIB.get(m[1]); job = new_match_job(it['name'], it['path'], 'server_library', bj.get('method', 'auto'), bj.get('analyze', True)); return self.json({'job': job['id']}, 202)
                m = re.fullmatch(r'/api/jobs/([0-9a-f]{12})/(segments|analyze)', path)
                if m:
                    from segment_edit import MatchSegments, EditError
                    d = jdir(m[1]); job = json.loads((d / 'job.json').read_text()) if (d / 'job.json').exists() else None
                    if not job or job.get('type') != 'match': return self.json({'error': '전체 경기 작업이 아닙니다.'}, 404)
                    if job['step'] not in ('done', 'error') or not (d / 'segments.json').exists(): return self.json({'error': '분할·분석이 끝난 뒤에 할 수 있습니다.'}, 409)
                    bj = body_json(self)
                    try:
                        M = MatchSegments(d)
                        if m[2] == 'segments':
                            r = M.edit(bj); tl = MA.build_timeline(d, Path(job['video_abs']).name, BACKEND.name); return self.json({**r, 'timeline': tl})
                        pts = M.targets(bj.get('point_ids', 'all'))
                    except EditError as e: return self.json({'error': str(e)}, e.code)
                    threading.Thread(target=run_match, args=(job, Path(job['video_abs'])), kwargs={'reanalyze': pts}, daemon=True).start()
                    return self.json({'job': m[1], 'points': [p['point_id'] for p in pts]}, 202)
            except UploadError as e: return self.json({'error': str(e)}, e.code)
            except KeyError: return self.json({'error': '목록에 없는 영상입니다.'}, 404)
            return self.json({'error': '허용되지 않는 요청입니다.'}, 405)
        name = Path(self.headers.get('X-Filename', 'upload.mp4')).name; ext = Path(name).suffix.lower()
        if ext not in ('.mp4', '.webm', '.mov', '.m4v'):
            self.close_connection = True; return self.json({'error': f'지원하지 않는 파일 형식입니다({ext}). mp4·webm·mov 만 받습니다.'}, 415)
        try: length = int(self.headers.get('Content-Length', ''))
        except ValueError: return self.json({'error': 'Content-Length가 필요합니다.'}, 411)
        if length <= 0 or length > CFG['max_upload_mb'] * 2 ** 20:
            self.close_connection = True; return self.json({'error': f'파일 크기는 {CFG["max_upload_mb"]}MB 이하여야 합니다.'}, 413)
        jid = uuid.uuid4().hex[:12]; d = jdir(jid); d.mkdir(parents=True); h = hashlib.sha256(); left = length
        with open(d / f'input{ext}', 'wb') as f:
            while left > 0:
                b = self.rfile.read(min(1 << 20, left))
                if not b: break
                f.write(b); h.update(b); left -= len(b)
        if left: shutil.rmtree(d); return self.json({'error': '업로드가 중간에 끊겼습니다.'}, 400)
        job = {'id': jid, 'step': 'uploaded', 'original_name': name[:120], 'video_file': f'input{ext}', 'sha256': h.hexdigest(), 'bytes': length, 'history': [{'step': 'uploaded', 'at': time.strftime('%H:%M:%S')}]}
        save_job(job); JOBS[jid] = job; threading.Thread(target=run_job, args=(job,), daemon=True).start()
        self.json({'id': jid, 'step': 'uploaded'}, 202)


def _put(self):
    path = self.local_path()
    if path is None: return
    origin = self.headers.get('Origin')
    if origin is not None and origin != 'http://' + self.headers.get('Host', ''): self.close_connection = True; return self.json({'error': '다른 사이트 요청 거부'}, 403)
    m = re.fullmatch(r'/api/uploads/([0-9a-f]{16})/chunks/(\d{1,7})', path)
    if not m: self.close_connection = True; return self.json({'error': '허용되지 않는 요청입니다.'}, 405)
    try:
        n = int(self.headers.get('Content-Length', ''))
        return self.json(UPLOADS.put_chunk(m[1], int(m[2]), n, self.rfile, self.headers.get('X-Chunk-SHA256', '').lower()))
    except ValueError as e:
        self.close_connection = True; return self.json({'error': str(e)}, getattr(e, 'code', 400))


def _delete(self):
    path = self.local_path()
    if path is None: return
    m = re.fullmatch(r'/api/uploads/([0-9a-f]{16})', path)
    if not m: return self.json({'error': '허용되지 않는 요청입니다.'}, 405)
    try: return self.json(UPLOADS.cancel(m[1]))
    except UploadError as e: return self.json({'error': str(e)}, e.code)


H.do_PUT = _put; H.do_DELETE = _delete


def init_stores():
    global UPLOADS, LIB
    UPLOADS = UploadStore(Path(CFG['jobs_dir']).parent / 'upload_sessions', CFG)
    LIB = Library(P, CFG.get('allowed_video_roots', []), CFG.get('excluded_video_paths', []))
    def sweep():
        while True:
            try: UPLOADS.cleanup()
            except Exception: pass
            time.sleep(600)
    threading.Thread(target=sweep, daemon=True).start()


def main():
    global BACKEND
    a = argparse.ArgumentParser(); a.add_argument('--config', type=Path, default=HERE / 'config.json'); x = a.parse_args()
    CFG.update(json.loads(x.config.read_text())); Path(CFG['jobs_dir']).mkdir(parents=True, exist_ok=True)
    BACKEND = MockBackend() if CFG['backend'] == 'mock' else QwenBackend(CFG['adapter'])
    init_stores()
    srv = Server(('127.0.0.1', CFG['port']), H)
    print(f"TennisCast 추론 웹: backend={BACKEND.name}{' (MOCK — 실제 추론 아님)' if BACKEND.name == 'mock' else ''} http://127.0.0.1:{srv.server_port}/", flush=True)
    try: srv.serve_forever()
    except KeyboardInterrupt: pass


BACKEND = None
if __name__ == '__main__':
    main()
