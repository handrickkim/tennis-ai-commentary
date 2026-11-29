"""review/ 를 127.0.0.1 에서만 제공(Range 지원 → 영상 탐색 가능). 사용: python serve_review.py [포트=8772]"""
import http.server, os, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent / 'review'
class H(http.server.SimpleHTTPRequestHandler):
    def __init__(s, *a, **k): super().__init__(*a, directory=str(ROOT), **k)
    def send_head(s):
        rg = s.headers.get('Range'); p = s.translate_path(s.path)
        if not rg or not os.path.isfile(p): return super().send_head()
        size = os.path.getsize(p); m = re.match(r'bytes=(\d*)-(\d*)', rg); a = int(m[1] or 0); b = min(int(m[2]) if m[2] else size - 1, size - 1)
        f = open(p, 'rb'); f.seek(a); s.send_response(206); s.send_header('Content-Type', s.guess_type(p))
        s.send_header('Content-Range', f'bytes {a}-{b}/{size}'); s.send_header('Content-Length', str(b - a + 1)); s.send_header('Accept-Ranges', 'bytes'); s.end_headers()
        s._left = b - a + 1; return f
    def copyfile(s, src, dst):
        n = getattr(s, '_left', None)
        if n is None: return super().copyfile(src, dst)
        while n > 0:
            c = src.read(min(1 << 16, n))
            if not c: break
            dst.write(c); n -= len(c)
    def log_message(s, *a): pass
http.server.ThreadingHTTPServer(('127.0.0.1', int(sys.argv[1]) if len(sys.argv) > 1 else 8772), H).serve_forever()
