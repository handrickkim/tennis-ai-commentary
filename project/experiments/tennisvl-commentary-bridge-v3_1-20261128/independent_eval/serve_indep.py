"""v2 vs v3.1 독립 블라인드 인간 평가 서버 (127.0.0.1 전용, 표준 라이브러리, CPU). 8774 서버(serve_audit)를 모듈로 재사용(8776 serve_nat.py 와 같은 방식).
기존 서버(8770–8776)·결과는 읽지도 쓰지도 않음(serve_audit import 시 그 폴더의 비공개 주석 파일을 읽기만 함). 사용: python serve_indep.py [포트=8777]

고정: manifest.json 의 sha256 이 FROZEN.json 과 다르면 시작 거부. 문장·A/B 배치·순서는 manifest 그대로(평가 중 변경 불가).
평가자: URL ?rater=R1 … R6 (manifest 에 미리 생성된 순서·A/B 배치 사용). 평가자끼리 결과를 볼 수 없음. 버전 정체는 화면·응답 어디에도 없음(분석은 오프라인).
절차(항목마다): 0) 시작 전 'AI 도구·추천 없이 평가' 확인(1회)  1) 문장만 보고 자연스러움·중계 적합성(각 1–5, A/B 각각)·선호(A/B/동률)
                 2) 1단계 저장 후에만 영상 열림 → 사실 정확성(득점자·서버·타구 수: 맞음/틀림/영상으로 확인 불가) + 오해 소지 표현(있음/없음)
저장: results/<rater>_log.jsonl (모든 저장 이력, 덮어쓰지 않음, 단계·버전·시각·영상 열람 후 1단계 수정 여부 기록), results/consent.jsonl"""
import hashlib, json, re, sys, time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
HERE = Path(__file__).resolve().parent; EXP = HERE.parent.parent
sys.path.insert(0, str(EXP / 'tennisvl-visual-audit-20261128/scripts'))
import serve_audit as SA  # noqa: E402
SA.ROOT = HERE   # 정적 파일 = 이 폴더 review/
MAN = HERE / 'manifest.json'; FZ = json.loads((HERE / 'FROZEN.json').read_text())
if hashlib.sha256(MAN.read_bytes()).hexdigest() != FZ['manifest_sha256']: sys.exit('manifest 해시가 고정값과 다름 — 시작 거부')
M = json.loads(MAN.read_text()); ITEMS = {e['item_id']: e for e in M['items']}; RATERS = set(M['raters'])
CLIPS = EXP / 'tennisvl-qlora-20261128/data/clips'
RES = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / 'results'; RES.mkdir(exist_ok=True); CONSENT = RES / 'consent.jsonl'
SC = ('1', '2', '3', '4', '5'); F3 = ('맞음', '틀림', '확인 불가'); YN = ('있음', '없음')
S1 = {'A_natural': SC, 'B_natural': SC, 'A_broadcast': SC, 'B_broadcast': SC, 'preference': ('A', 'B', '동률')}
S2 = {f'{s}_{k}': F3 for s in 'AB' for k in ('winner', 'server', 'count')}; S2.update({'A_misleading': YN, 'B_misleading': YN})


def log(rid): return RES / f'{rid}_log.jsonl'


def latest(rid):
    d = {}
    if log(rid).exists():
        for l in open(log(rid)): j = json.loads(l); d[(j['item_id'], j['stage'])] = j
    return d


def consented(rid):
    return CONSENT.exists() and any(json.loads(l)['rater'] == rid for l in open(CONSENT))


class H(SA.H):
    def _rater(s):
        m = re.search(r'[?&]rater=(R\d)', s.path); return m[1] if m and m[1] in RATERS else None

    def do_GET(s):
        p = s.path.split('?')[0]; rid = s._rater()
        m = re.fullmatch(r'/video/(E\d{3})', p)
        if m:
            if not rid or m[1] not in ITEMS: return s._json(404, {})
            if (m[1], 1) not in latest(rid): return s._json(403, {'error': '1단계(문장 평가)를 저장한 뒤 영상이 열립니다'})
            f = CLIPS / f"{ITEMS[m[1]]['clip_id']}.mp4"; return s._file(f, 'video/mp4') if f.exists() else s._json(404, {})
        if p == '/api/state':
            if not rid: return s._json(400, {'error': 'URL 에 ?rater=R1 … R6 을 붙이세요'})
            a = M['assignment'][rid]; L = latest(rid)
            items = [{'id': i, 'A': ITEMS[i]['texts'][a['A_is'][i]], 'B': ITEMS[i]['texts']['v3_1' if a['A_is'][i] == 'v2' else 'v2']} for i in a['order']]
            return s._json(200, {'rater': rid, 'consented': consented(rid), 'items': items, 'frozen': FZ['frozen_at'],
                                 'saved': {f'{k[0]}|{k[1]}': v for k, v in L.items()}})
        if p.startswith(('/api', '/results', '/manifest', '/FROZEN', '/build', '/serve', '/analy')) or p.endswith(('.py', '.json', '.jsonl')): return s._json(404, {})
        return SimpleHTTPRequestHandler.do_GET(s)

    def do_POST(s):
        rid = s._rater()
        if not rid: return s._json(400, {'error': 'rater'})
        try: j = json.loads(s.rfile.read(int(s.headers.get('Content-Length', 0))) or b'{}')
        except ValueError: return s._json(400, {'error': 'bad json'})
        now = time.strftime('%Y-%m-%d %H:%M:%S')
        if s.path.split('?')[0] == '/api/consent':
            if j.get('no_ai') is not True: return s._json(400, {'error': '확인란을 선택하세요'})
            with SA.LOCK, open(CONSENT, 'a') as f: f.write(json.dumps({'rater': rid, 'no_ai': True, 'at': now}) + '\n')
            return s._json(200, {'ok': True})
        if s.path.split('?')[0] != '/api/save': return s._json(404, {})
        if not consented(rid): return s._json(403, {'error': '평가 시작 전 확인이 필요합니다'})
        iid, stage = j.get('id'), j.get('stage')
        if iid not in ITEMS or stage not in (1, 2): return s._json(400, {'error': 'id/stage'})
        F = S1 if stage == 1 else S2
        for k, opts in F.items():
            if str(j.get(k)) not in opts: return s._json(400, {'error': f'{k} 값을 선택하세요'})
        with SA.LOCK:
            L = latest(rid)
            if stage == 2 and (iid, 1) not in L: return s._json(403, {'error': '1단계를 먼저 저장하세요'})
            old = L.get((iid, stage), {})
            rec = {'rater': rid, 'item_id': iid, 'stage': stage, **{k: str(j[k]) for k in F}, 'memo': str(j.get('memo') or '').strip()[:2000],
                   'A_is_hidden': None, 'version': old.get('version', 0) + 1, 'saved_at': now,
                   'after_video': stage == 1 and (iid, 2) in L, 'manifest_sha256': FZ['manifest_sha256']}
            rec.pop('A_is_hidden')
            with open(log(rid), 'a') as f: f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        return s._json(200, {'saved': rec})


if __name__ == '__main__':
    srv = ThreadingHTTPServer(('127.0.0.1', int(sys.argv[1]) if len(sys.argv) > 1 else 8777), H); srv.daemon_threads = True; srv.serve_forever()
