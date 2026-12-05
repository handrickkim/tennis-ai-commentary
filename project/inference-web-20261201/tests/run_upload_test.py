"""대용량 업로드 HTTP 통합 시험: 임시 서버(mock, scratch) + node 로 실제 app.js·match.js 실행. usage: run_upload_test.py <scratch dir with test files> <node>
실제 영상: ZA 1세트 원본 241MB(읽기만)·real_199(199.3MiB)·real_583(585MiB). 인공 파일(전송 시험): art_201(201MiB)·art_500(500MiB, 0 바이트 내용)."""
import hashlib, json, shutil, subprocess, sys, threading
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; P = HERE.parent; sys.dont_write_bytecode = True; sys.path.insert(0, str(HERE))
import infer_server as I  # noqa: E402
d = Path(sys.argv[1]).resolve(); node = sys.argv[2]; work = d / 'srv'; shutil.rmtree(work, ignore_errors=True); (work / 'jobs').mkdir(parents=True)
cfg = json.loads((HERE / 'config.json').read_text()); cfg.update(jobs_dir=str(work / 'jobs'), port=0)
I.CFG.update(cfg); I.BACKEND = I.MockBackend(); I.init_stores(); I.H.log_message = lambda *a: None
srv = I.Server(('127.0.0.1', 0), I.H); threading.Thread(target=srv.serve_forever, daemon=True).start()
za1 = P / 'full-match-videos/zverev-alcaraz/즈베알카1SET.mp4'
r = subprocess.run([node, str(HERE / 'tests/ui_upload_test.cjs'), f'http://127.0.0.1:{srv.server_port}', str(d), str(za1)], capture_output=True, text=True, timeout=3600)
print(r.stdout); print(r.stderr[-2000:])
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
ups = sorted((work / 'match_uploads').glob('*'), key=lambda p: p.stat().st_mtime); src = {sha(p): p.name for p in (za1, d / 'real_583.mp4', d / 'art_201.bin', d / 'art_500.bin')}
got = [src.get(sha(p), '불일치') for p in ups]
print('서버 복원 파일 ↔ 원본 SHA-256:', got)
left = [p.name for p in (work / 'upload_sessions').iterdir()]
sess = [json.loads((work / 'upload_sessions' / n / 'session.json').read_text())['state'] for n in left]
print('남은 세션 상태:', sess, '| 취소된 세션은 폴더 삭제됨')
ok = r.returncode == 0 and '불일치' not in got and {'즈베알카1SET.mp4', 'real_583.mp4'} <= set(got)
srv.shutdown(); print('INTEGRITY', 'OK' if ok else 'FAIL'); sys.exit(0 if ok else 1)
