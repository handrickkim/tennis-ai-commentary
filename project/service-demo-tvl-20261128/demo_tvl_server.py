"""OCR + Qwen + 5필드 해설 연결기 데모(별도 경로, 포트 8771, 127.0.0.1 전용). 기존 service-demo-20261128(8770)은 건드리지 않는다.
- 화면의 OCR·Qwen·해설은 모두 **미리 저장한 결과**(build_demo_tvl.py → demo_tvl_data.json). GPU 추론 없음
- 실시간은 POST /api/bridge 하나뿐: 사용자가 바꾼 5필드 입력으로 bridge.py(규칙 문장+점검, CPU) 실행
- 영상: 기존 semiauto server.byte_range 재사용(Range 응답)"""
from __future__ import annotations
import argparse, json, re, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent; PROJ = HERE.parent
sys.path.insert(0, str(PROJ / 'semiauto-commentary')); sys.path.insert(0, str(PROJ / 'experiments/commentary-bridge-tvl-20261128'))
from server import byte_range, RangeError  # noqa: E402
import bridge as BR  # noqa: E402

DATA = json.loads((HERE / 'demo_tvl_data.json').read_text())
ITEMS = {x['id']: x for x in DATA['items']}
STATIC = {'/': ('index.html', 'text/html; charset=utf-8'), '/app.js': ('app.js', 'text/javascript; charset=utf-8'), '/style.css': ('style.css', 'text/css; charset=utf-8')}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype='application/json; charset=utf-8'):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(b)))
        self.send_header('Content-Security-Policy', "default-src 'self'; media-src 'self'; style-src 'self'; script-src 'self'"); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in STATIC:
            f, t = STATIC[path]; return self.send(200, (HERE / 'static' / f).read_bytes(), t)
        if path == '/api/items':
            return self.send(200, {'note': DATA['note'], 'items': [{k: x[k] for k in ('id', 'dataset', 'final_winner_source', 'route', 'ocr_status')} for x in DATA['items']]})
        m = re.fullmatch(r'/api/items/([A-Za-z0-9_\-]+)', path)
        if m and m[1] in ITEMS: return self.send(200, ITEMS[m[1]])
        m = re.fullmatch(r'/video/([A-Za-z0-9_\-]+)', path)
        if m and m[1] in DATA['videos']:
            f = Path(DATA['videos'][m[1]]); size = f.stat().st_size
            try: s, e, partial = byte_range(self.headers.get('Range'), size)
            except RangeError: self.send_response(416); self.send_header('Content-Range', f'bytes */{size}'); self.end_headers(); return
            self.send_response(206 if partial else 200); self.send_header('Content-Type', 'video/mp4'); self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Length', str(e - s + 1))
            if partial: self.send_header('Content-Range', f'bytes {s}-{e}/{size}')
            self.end_headers()
            with open(f, 'rb') as fh:
                fh.seek(s); left = e - s + 1
                while left > 0:
                    chunk = fh.read(min(1 << 20, left))
                    if not chunk: break
                    try: self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError): return
                    left -= len(chunk)
            return
        self.send(404, {'error': 'not found'})

    def do_POST(self):
        if urlsplit(self.path).path != '/api/bridge': return self.send(404, {'error': 'not found'})
        n = int(self.headers.get('Content-Length', 0))
        if n > 4096: return self.send(413, {'error': 'too large'})
        try:
            body = json.loads(self.rfile.read(n) or b'{}')
            keep = {k: body.get(k) for k in ('server', 'point_winner', 'rally_count', 'last_shot', 'serve_or_rally', 'players', 'uncertain', 'finish_type')}
            return self.send(200, BR.bridge(keep))
        except Exception as e: return self.send(400, {'error': str(e)[:200]})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=8771); a = ap.parse_args()
    print(f'http://127.0.0.1:{a.port}/  (저장 결과 데모 + 실시간 CPU 해설 연결기)', flush=True)
    ThreadingHTTPServer(('127.0.0.1', a.port), H).serve_forever()


if __name__ == '__main__':
    main()
