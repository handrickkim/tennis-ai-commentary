"""테니스 AI 해설 데모 서버 (로컬 전용, 표준 라이브러리). 실행: python -B demo_server.py --port 8770

표시 구분
  [저장 결과]  Qwen3-VL v3 영상 이벤트 예측, 이름 매핑(E1), 해설 A/B/C/D — 이미 실행해 저장한 결과(demo_data.json). 이 서버는 GPU 모델을 실행하지 않는다
  [실시간 CPU] 규칙 해설(A)과 사실 점검기 — /api/live 에서 요청마다 실제로 실행(phrase_bank.rule_template, factcheck.check/decide 재사용)
영상: 원본 세트 MP4 를 Range 로 제공하고 브라우저가 포인트 구간만 재생(기존 semiauto server.byte_range 재사용). 업로드·임의 영상 추론 기능 없음
"""
from __future__ import annotations
import argparse, json, re, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent; PROJ = HERE.parent; CQ = PROJ / 'experiments/commentary-qlora-v2-prep-20261127'
for p in (PROJ / 'semiauto-commentary', CQ, CQ / 'factcheck'):
    sys.path.insert(0, str(p))
from server import byte_range, RangeError  # noqa: E402  (기존 Range 처리 재사용)
import phrase_bank as PB, factcheck as FC  # noqa: E402  (고정본 그대로)

DATA = json.loads((HERE / 'demo_data.json').read_text())
PTS = {p['id']: p for p in DATA['points']}
CASES = json.loads((HERE / 'cases.json').read_text()) if (HERE / 'cases.json').exists() else {}
STATIC = {'/': ('index.html', 'text/html; charset=utf-8'), '/app.js': ('app.js', 'text/javascript; charset=utf-8'), '/style.css': ('style.css', 'text/css; charset=utf-8')}
FINISH = list(FC.FIN)



def live(body):
    """실시간 CPU: 입력 3항목 + (선택) 해설 문장 → 규칙 해설 A, 점검 결과, D 결정"""
    inp = {k: str(body.get(k, ''))[:40] for k in ('server', 'point_winner', 'finish_type')}
    if inp['finish_type'] not in FINISH: raise ValueError('finish_type')
    players = [str(x)[:40] for x in body.get('players', [])][:2] or [inp['server'], inp['point_winner']]
    if len(set(players)) < 2:
        other = next(p for p in ('알카라스', '프리츠', '즈베레프', '상대 선수') if p not in players); players = [players[0], other]
    text = str(body.get('text', ''))[:400]
    a, a_status = PB.rule_template(inp)
    out = {'mode': '실시간 CPU 실행(규칙·점검기, 모델 추론 아님)', 'input': inp, 'players': players, 'A': a, 'A_status': a_status}
    if text:
        out['check'] = FC.check(text, inp, players); d, src, _ = FC.decide(inp, players, text); out['D'] = d; out['D_source'] = src
    return out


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
        if path == '/api/points':
            return self.send(200, [{'id': p['id'], 'dataset': p['dataset'], 'event_correct': p['event_correct'], 'D_source': p['D_source'],
                                    'finish_pred': p['v3_events'].get('finish_type'), 'finish_gold': p['gold_events']['finish_type']} for p in DATA['points']])
        if path == '/api/cases': return self.send(200, CASES)
        m = re.fullmatch(r'/api/points/([A-Za-z0-9_]+)', path)
        if m and m[1] in PTS: return self.send(200, PTS[m[1]])
        m = re.fullmatch(r'/video/([A-Za-z0-9_]+)', path)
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
        if urlsplit(self.path).path != '/api/live': return self.send(404, {'error': 'not found'})
        n = int(self.headers.get('Content-Length', 0))
        if n > 8192: return self.send(413, {'error': 'too large'})
        try: return self.send(200, live(json.loads(self.rfile.read(n) or b'{}')))
        except Exception as e: return self.send(400, {'error': str(e)[:200]})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=8770); a = ap.parse_args()
    print(f'http://127.0.0.1:{a.port}/  (로컬 전용, 저장 결과 데모 + 실시간 CPU 점검기)', flush=True)
    ThreadingHTTPServer(('127.0.0.1', a.port), H).serve_forever()


if __name__ == '__main__':
    main()
