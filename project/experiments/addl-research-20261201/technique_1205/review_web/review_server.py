"""기술 라벨 검수 화면(표준 라이브러리만, 127.0.0.1 전용). 기존 8790 판정 서버·판정표와 무관한 별도 코드·데이터.
재사용(복사)한 패턴: 경로 화이트리스트, CSV 원자적 저장(fsync+os.replace), 최초 저장 전 백업, 영상 Range 응답, 위치 재개.
판정 순서 강제: '보이는 기술'을 먼저 저장해야 메타 라벨이 공개되고, 그 뒤에만 '라벨 일치' 등을 저장할 수 있다.
usage: python -I -B review_server.py --root <technique_1205> [--port 8791]"""
import argparse, csv, io, json, os, re, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
TECH = ['서브', '그라운드', '슬라이스', '발리', '스매시', '드롭샷', '로브', '판단불가']
YN = ['맞음', '틀림', '판단불가']; AG = ['일치', '불일치', '판단불가']; ID = ['0', '1', '2']
COLS = ['item', 'clip', 'seen_technique', 'label_agree', 'corrected_technique', 'hit_time_ok', 'hitter_ok', 'strip_X', 'strip_Y', 'strip_Z', 'memo', 'saved_at']
KO = {'serve': '서브', 'ground': '그라운드', 'slice': '슬라이스', 'volley': '발리', 'smash': '스매시', 'drop': '드롭샷', 'lob': '로브'}
class App:
    def __init__(self, root):
        self.root = Path(root).resolve(); self.A = self.root.parent; self.lock = threading.Lock()
        self.items = json.loads((self.root / 'audit/audit_items.json').read_text())['items']; self.idx = {it['item']: i for i, it in enumerate(self.items)}
        self.data = self.root / 'review_data'; self.data.mkdir(exist_ok=True); (self.data / 'backups').mkdir(exist_ok=True)
        self.sheet = self.data / 'label_review.csv'; self.state = self.data / 'state.json'
        if not self.sheet.exists(): self.write_rows([{c: (it['item'] if c == 'item' else it['clip'] if c == 'clip' else '') for c in COLS} for it in self.items], first=True)
        rows = self.rows()
        if [r['item'] for r in rows] != [it['item'] for it in self.items]: raise SystemExit('판정표 행과 검수 항목 불일치 — 중단')
    def rows(self):
        return list(csv.DictReader(io.StringIO(self.sheet.read_bytes().decode('utf-8-sig'), newline='')))
    def write_rows(self, rows, first=False):
        if not first:
            bk = self.data / 'backups/label_review.before_first_save.csv'
            if not bk.exists(): bk.write_bytes(self.sheet.read_bytes())
        buf = io.StringIO(newline=''); w = csv.DictWriter(buf, fieldnames=COLS, lineterminator='\r\n'); w.writeheader(); w.writerows(rows)
        b = b'\xef\xbb\xbf' + buf.getvalue().encode(); tmp = self.sheet.with_suffix('.tmp')
        with open(tmp, 'wb') as f: f.write(b); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, self.sheet)
        with open(self.data / 'save_log.jsonl', 'a') as f: f.write(json.dumps({'at': time.strftime('%F %T'), 'bytes': len(b)}) + '\n')
    def progress(self):
        rows = self.rows(); return {'total': len(rows), 'step1': sum(bool(r['seen_technique']) for r in rows), 'done': sum(self.complete(r) for r in rows)}
    @staticmethod
    def complete(r): return bool(all(r[c] for c in ('seen_technique', 'label_agree', 'hit_time_ok', 'hitter_ok', 'strip_X', 'strip_Y', 'strip_Z')) and (r['label_agree'] != '불일치' or r['corrected_technique']))
    def view(self, i):
        it = self.items[i]; r = self.rows()[i]; revealed = bool(r['seen_technique'])
        v = {'pos': i, 'item': it['item'], 'T': it['T'], 'hit': it['hit'], 'hitter_side': it['hitter_side'], 'fps': it['fps'], 'strips': it['strips'], 'row': r,
             'revealed': revealed, 'progress': self.progress()}
        if revealed:   # 메타 라벨은 첫 판정 뒤에만
            v['meta'] = {'technique': KO[it['tech']], 'type': it['type'], 'wing': it['wing'], 'outcome': it['outcome'], 'point_outcome': it['point_outcome'],
                         'approach_net': it['approach_net'], 'hitter_xy': it['hitter_xy'], 'bounce_xy': it['bounce_xy'], 'n_shots': it['n_shots'], 'clip': it['clip']}
        return v
    def save(self, i, vals):
        with self.lock:
            rows = self.rows(); r = rows[i]; new = dict(r)
            chk = {'seen_technique': TECH, 'label_agree': AG, 'corrected_technique': TECH + [''], 'hit_time_ok': YN, 'hitter_ok': YN, 'strip_X': ID, 'strip_Y': ID, 'strip_Z': ID}
            for k, v in vals.items():
                if k == 'memo':
                    v = ' '.join(str(v).split())[:300]
                    if v[:1] in ('=', '+', '-', '@'): raise ValueError('메모는 = + - @ 로 시작할 수 없습니다')
                elif k in chk:
                    if v not in chk[k]: raise ValueError(f'{k} 값 오류: {v!r}')
                else: raise ValueError(f'알 수 없는 항목 {k}')
                new[k] = v
            if r['seen_technique'] and new['seen_technique'] != r['seen_technique']: raise ValueError('보이는 기술(첫 판정)은 라벨 공개 뒤 바꿀 수 없습니다')
            if not r['seen_technique'] and any(vals.get(k) for k in ('label_agree', 'corrected_technique', 'hit_time_ok', 'hitter_ok')):
                raise ValueError('먼저 보이는 기술만 저장해 라벨을 공개하세요')
            if new['label_agree'] != '불일치' and new['corrected_technique']: raise ValueError('수정 기술은 불일치일 때만')
            new['saved_at'] = time.strftime('%F %T'); rows[i] = new; self.write_rows(rows)
            tmp = self.state.with_suffix('.tmp'); tmp.write_text(json.dumps({'pos': i})); os.replace(tmp, self.state)
            return self.view(i)
    def start(self):
        try: i = json.loads(self.state.read_text())['pos']
        except Exception: i = 0
        return self.view(i)
def make(app):
    class Hd(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def send(self, code, body, ctype='application/json; charset=utf-8', hdr=None):
            self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(body)))
            for k, v in (hdr or {}).items(): self.send_header(k, v)
            self.end_headers(); self.wfile.write(body) if self.command != 'HEAD' else None
        def js(self, o, code=200): self.send(code, json.dumps(o, ensure_ascii=False).encode())
        def do_GET(self):
            p = self.path.split('?')[0]; q = dict(x.split('=', 1) for x in self.path.split('?', 1)[1].split('&')) if '?' in self.path else {}
            try:
                if p == '/': return self.send(200, (Path(__file__).parent / 'index.html').read_bytes(), 'text/html; charset=utf-8')
                if p == '/api/start': return self.js(app.start())
                if p == '/api/item':
                    i = int(q.get('pos', '-1'))
                    if not 0 <= i < len(app.items): return self.js({'error': '범위 밖'}, 400)
                    return self.js(app.view(i))
                m = re.fullmatch(r'/strip/(T\d{3}_[XYZ]\.jpg)', p)
                if m and m.group(1) in {s for it in app.items for s in it['strips'].values()}:
                    return self.send(200, (app.root / 'audit/strips' / m.group(1)).read_bytes(), 'image/jpeg')
                m = re.fullmatch(r'/video/(T\d{3})', p)
                if m and m.group(1) in app.idx: return self.video(app.A / app.items[app.idx[m.group(1)]]['video'])
                return self.send(404, b'not found', 'text/plain')
            except Exception as e: return self.js({'error': str(e)}, 500)
        do_HEAD = do_GET
        def video(self, f):
            size = f.stat().st_size; rng = re.fullmatch(r'bytes=(\d*)-(\d*)', self.headers.get('Range', '') or ''); s, e = 0, size - 1
            if rng:
                s = int(rng.group(1)) if rng.group(1) else max(0, size - int(rng.group(2))); e = int(rng.group(2)) if rng.group(1) and rng.group(2) else size - 1; e = min(e, size - 1)
                if s > e or s >= size: return self.send(416, b'', 'text/plain', {'Content-Range': f'bytes */{size}'})
            with open(f, 'rb') as fh: fh.seek(s); b = fh.read(e - s + 1)
            hdr = {'Accept-Ranges': 'bytes'}
            if rng: hdr['Content-Range'] = f'bytes {s}-{e}/{size}'
            self.send(206 if rng else 200, b, 'video/mp4', hdr)
        def do_POST(self):
            if self.path != '/api/save': return self.send(404, b'', 'text/plain')
            try:
                n = int(self.headers.get('Content-Length', '0'))
                if n > 4096: raise ValueError('요청이 너무 큽니다')
                d = json.loads(self.rfile.read(n)); i = int(d['pos'])
                if not 0 <= i < len(app.items) or d.get('item') != app.items[i]['item']: raise ValueError('화면과 항목 불일치')
                return self.js(app.save(i, d['values']))
            except (ValueError, KeyError, json.JSONDecodeError) as e: return self.js({'error': str(e)}, 400)
    return Hd
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--port', type=int, default=8791); a = ap.parse_args()
    app = App(a.root); print(f'http://127.0.0.1:{a.port}/ 항목 {len(app.items)}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', a.port), make(app)).serve_forever()
