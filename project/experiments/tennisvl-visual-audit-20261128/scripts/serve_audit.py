"""Visual Evidence Audit 블라인드 검토 서버(127.0.0.1 전용, 표준 라이브러리 + 기존 semiauto-commentary/server.py 의 byte_range 재사용).
사용: python serve_audit.py [포트=8774]
- 판정 저장 전에는 원본 주석·점수 전이·종료 프레임 띠(/api/reveal, /strip)를 403 으로 막음.
- 저장: results/judgments_log.jsonl(모든 저장 이력, 덮어쓰지 않음) + results/visual_audit.csv(사례별 최신 판정, 원자적 교체).
- 원본 라벨·기존 파일은 읽기만 함."""
import csv, json, os, re, sys, threading, time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; PROJ = ROOT.parent.parent
sys.path.insert(0, str(PROJ / 'semiauto-commentary'))
from server import byte_range, RangeError  # noqa: E402
ANN = {int(k): v for k, v in json.loads((ROOT / 'private/annotations.json').read_text()).items()}
VID = {int(k): v for k, v in json.loads((ROOT / 'private/videos.json').read_text()).items()}
LOG = ROOT / 'results/judgments_log.jsonl'; CSV = ROOT / 'results/visual_audit.csv'; REV = ROOT / 'results/reveal_log.jsonl'
CH = {'winner': ('서버', '리시버', '판단 불가'), 'last_shot_visible': ('보임', '일부만 보임', '안 보임'),
      'landing_or_net_visible': ('착지 보임', '네트 접촉 보임', '둘 다 안 보임', '불확실'), 'point_end_included': ('포함', '미포함', '불확실'),
      'decidable_from_video': ('가능', '불가능', '불확실'), 'technical_result': ('winner', 'error', '불확실', '미기록')}
LOCK = threading.Lock()
def load():
    latest, revealed = {}, set()
    if LOG.exists():
        for l in open(LOG): j = json.loads(l); latest[j['no']] = j
    if REV.exists():
        for l in open(REV): revealed.add(json.loads(l)['no'])
    return latest, revealed
def write_csv(latest):
    cols = ['no', 'clip_id', 'match_id', 'winner', 'winner_side(서버 위치 기준 환산)', 'decidable_from_video', 'last_shot_visible', 'landing_or_net_visible', 'point_end_included',
            'technical_result(선택, 득점자와 별개)', 'reason', 'version', 'saved_after_reveal', 'saved_at']
    tmp = CSV.with_suffix('.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(cols)
        for no in sorted(ANN):
            j = latest.get(no)
            if not j: w.writerow([no, ANN[no]['clip_id'], ANN[no]['match_id']] + [''] * (len(cols) - 3)); continue
            a = ANN[no]; opp = {'위쪽': '아래쪽', '아래쪽': '위쪽'}.get(a['server_side'], '?')
            side = a['server_side'] if j['winner'] == '서버' else opp if j['winner'] == '리시버' else '판단 불가'
            w.writerow([no, a['clip_id'], a['match_id'], j['winner'], side, j['decidable_from_video'], j['last_shot_visible'], j['landing_or_net_visible'],
                        j['point_end_included'], j['technical_result'], j['reason'], j['version'], j['saved_after_reveal'], j['saved_at']])
    os.replace(tmp, CSV)
class H(SimpleHTTPRequestHandler):
    def __init__(s, *a, **k): super().__init__(*a, directory=str(ROOT / 'review'), **k)
    def log_message(s, *a): pass
    def _json(s, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode(); s.send_response(code); s.send_header('Content-Type', 'application/json; charset=utf-8')
        s.send_header('Content-Length', str(len(b))); s.send_header('Cache-Control', 'no-store'); s.end_headers(); s.wfile.write(b)
    def _file(s, path, ctype):
        size = os.path.getsize(path)
        try: a, b, part = byte_range(s.headers.get('Range'), size)
        except RangeError: s.send_response(416); s.send_header('Content-Range', f'bytes */{size}'); s.end_headers(); return
        s.send_response(206 if part else 200); s.send_header('Content-Type', ctype); s.send_header('Accept-Ranges', 'bytes'); s.send_header('Content-Length', str(b - a + 1))
        if part: s.send_header('Content-Range', f'bytes {a}-{b}/{size}')
        s.end_headers()
        with open(path, 'rb') as f:
            f.seek(a); n = b - a + 1
            while n > 0:
                c = f.read(min(1 << 16, n))
                if not c: break
                try: s.wfile.write(c)
                except (BrokenPipeError, ConnectionResetError): return
                n -= len(c)
    def do_GET(s):
        p = s.path.split('?')[0]
        m = re.fullmatch(r'/video/(\d+)', p)
        if m and int(m[1]) in VID: return s._file(VID[int(m[1])], 'video/mp4')
        if p == '/api/state':
            latest, rev = load(); return s._json(200, {'n': len(ANN), 'judgments': {str(k): v for k, v in latest.items()}, 'revealed': sorted(rev)})
        m = re.fullmatch(r'/(api/reveal|strip)/(\d+)', p)
        if m:
            no = int(m[2]); latest, _ = load()
            if no not in ANN: return s._json(404, {'error': 'no such case'})
            if no not in latest: return s._json(403, {'error': '판정을 먼저 저장해야 주석을 볼 수 있습니다'})
            if m[1] == 'strip': return s._file(ROOT / 'private/strips' / f'{no:02d}.jpg', 'image/jpeg')
            with LOCK, open(REV, 'a') as f: f.write(json.dumps({'no': no, 'at': time.strftime('%Y-%m-%d %H:%M:%S')}) + '\n')
            return s._json(200, ANN[no])
        if p.startswith(('/private', '/results')): return s._json(404, {})
        return super().do_GET()
    def do_POST(s):
        if s.path != '/api/save': return s._json(404, {})
        try: j = json.loads(s.rfile.read(int(s.headers.get('Content-Length', 0))) or b'{}')
        except ValueError: return s._json(400, {'error': 'bad json'})
        no = j.get('no')
        if no not in ANN: return s._json(400, {'error': 'no'})
        for k, opts in CH.items():
            if j.get(k) not in opts: return s._json(400, {'error': f'{k} 값이 필요합니다'})
        reason = str(j.get('reason') or '').strip()[:2000]
        if (j['winner'] == '판단 불가' or j['decidable_from_video'] != '가능') and not reason: return s._json(400, {'error': '판단 불가·불확실이면 이유를 입력하세요'})
        with LOCK:
            latest, rev = load()
            rec = {'no': no, 'clip_id': ANN[no]['clip_id'], **{k: j[k] for k in CH}, 'reason': reason, 'version': latest.get(no, {}).get('version', 0) + 1,
                   'saved_after_reveal': no in rev, 'saved_at': time.strftime('%Y-%m-%d %H:%M:%S')}
            with open(LOG, 'a') as f: f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            latest[no] = rec; write_csv(latest)
        return s._json(200, rec)
if __name__ == '__main__':
    with LOCK: write_csv(load()[0])
    srv = ThreadingHTTPServer(('127.0.0.1', int(sys.argv[1]) if len(sys.argv) > 1 else 8774), H); srv.daemon_threads = True; srv.serve_forever()
