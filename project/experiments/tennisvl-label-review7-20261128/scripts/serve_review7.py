"""라벨 의심 사례 블라인드 검수 서버 — 8774 서버(../tennisvl-visual-audit-20261128/scripts/serve_audit.py)를 모듈로 import 해 재사용.
바꾸는 것: 데이터·결과 경로(이 폴더), 입력 항목(CH), 저장(do_POST·write_csv), 이전 클립 영상(/prevvideo/<no>, 판정 저장 후에만).
기존 8774 서버·30개 결과·로그 파일은 읽지도 쓰지도 않음(경로를 모두 이 폴더로 교체). 사용: python serve_review7.py [포트=8775]"""
import csv, json, os, re, sys, time
from http.server import ThreadingHTTPServer
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent; EXP = HERE.parent
sys.path.insert(0, str(EXP / 'tennisvl-visual-audit-20261128/scripts'))
import serve_audit as SA  # noqa: E402  (import 시 8774 쪽 주석 파일을 읽기만 함, 서버는 시작하지 않음)
SA.ROOT = HERE
SA.ANN = {int(k): v for k, v in json.loads((HERE / 'private/annotations.json').read_text()).items()}
SA.VID = {int(k): v for k, v in json.loads((HERE / 'private/videos.json').read_text()).items()}
PREV = {int(k): v for k, v in json.loads((HERE / 'private/prev_videos.json').read_text()).items()}
SA.LOG = HERE / 'results/judgments_log.jsonl'; SA.CSV = HERE / 'results/label_review.csv'; SA.REV = HERE / 'results/reveal_log.jsonl'
SA.CH = {'winner': ('서버', '리시버', '판단 불가'), 'decidable_from_video': ('가능', '불가능', '불확실'),
         'serve_order_visible': ('영상만으로 확인 가능', '영상만으로 확인 불가', '이 포인트 판정과 무관'), 'serve_number_seen': ('첫 서브', '두 번째 서브', '알 수 없음')}
TEXT = ('visual_evidence', 'uncertainty')
def write_csv(latest):
    cols = ['no', 'group', 'clip_id', 'winner', 'winner_side(서버 위치 기준 환산)', 'decidable_from_video', 'serve_order_visible', 'serve_number_seen', 'visual_evidence', 'uncertainty',
            'version', 'saved_after_reveal', 'saved_at']
    tmp = SA.CSV.with_suffix('.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(cols)
        for no in sorted(SA.ANN):
            a = SA.ANN[no]; j = latest.get(no)
            if not j: w.writerow([no, a['group'], a['clip_id']] + [''] * (len(cols) - 3)); continue
            opp = {'위쪽': '아래쪽', '아래쪽': '위쪽'}.get(a['server_side'], '?')
            side = a['server_side'] if j['winner'] == '서버' else opp if j['winner'] == '리시버' else '판단 불가'
            w.writerow([no, a['group'], a['clip_id'], j['winner'], side, j['decidable_from_video'], j['serve_order_visible'], j['serve_number_seen'],
                        j['visual_evidence'], j['uncertainty'], j['version'], j['saved_after_reveal'], j['saved_at']])
    os.replace(tmp, SA.CSV)
SA.write_csv = write_csv
class H(SA.H):
    def do_GET(s):
        m = re.fullmatch(r'/prevvideo/(\d+)', s.path.split('?')[0])
        if m:
            no = int(m[1]); latest, _ = SA.load()
            if no not in latest: return s._json(403, {'error': '판정을 먼저 저장해야 합니다'})
            if no not in PREV: return s._json(404, {'error': '이전 클립 영상이 로컬에 없음'})
            return s._file(PREV[no], 'video/mp4')
        return super().do_GET()
    def do_POST(s):
        if s.path != '/api/save': return s._json(404, {})
        try: j = json.loads(s.rfile.read(int(s.headers.get('Content-Length', 0))) or b'{}')
        except ValueError: return s._json(400, {'error': 'bad json'})
        no = j.get('no')
        if no not in SA.ANN: return s._json(400, {'error': 'no'})
        for k, opts in SA.CH.items():
            if j.get(k) not in opts: return s._json(400, {'error': f'{k} 값이 필요합니다'})
        t = {k: str(j.get(k) or '').strip()[:2000] for k in TEXT}
        if j['winner'] != '판단 불가' and not t['visual_evidence']: return s._json(400, {'error': '득점자를 판단했다면 시각적 근거를 입력하세요'})
        if (j['winner'] == '판단 불가' or j['decidable_from_video'] != '가능') and not t['uncertainty']: return s._json(400, {'error': '판단 불가·불확실이면 불확실성 메모를 입력하세요'})
        with SA.LOCK:
            latest, rev = SA.load()
            rec = {'no': no, 'clip_id': SA.ANN[no]['clip_id'], **{k: j[k] for k in SA.CH}, **t, 'version': latest.get(no, {}).get('version', 0) + 1,
                   'saved_after_reveal': no in rev, 'saved_at': time.strftime('%Y-%m-%d %H:%M:%S')}
            with open(SA.LOG, 'a') as f: f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            latest[no] = rec; write_csv(latest)
        return s._json(200, rec)
if __name__ == '__main__':
    with SA.LOCK: write_csv(SA.load()[0])
    srv = ThreadingHTTPServer(('127.0.0.1', int(sys.argv[1]) if len(sys.argv) > 1 else 8775), H); srv.daemon_threads = True; srv.serve_forever()
