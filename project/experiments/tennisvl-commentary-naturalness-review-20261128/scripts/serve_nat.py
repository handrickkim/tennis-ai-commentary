"""해설 v1/v2 자연스러움 블라인드 평가 서버(127.0.0.1 전용, 표준 라이브러리만, CPU).
8774 서버(../tennisvl-visual-audit-20261128/scripts/serve_audit.py)를 모듈로 import 해 JSON 응답·영상 Range 전송·정적 파일 처리·잠금을 재사용
(8775 serve_review7.py 와 같은 방식). 8774/8775 서버·결과 파일은 읽지도 쓰지도 않음. 사용: python serve_nat.py [포트=8776]

입력(읽기 전용, 수정 안 함):
  ../tennisvl-commentary-bridge-v2-20261128/review/human_review_pairs.csv       (40쌍, 해설 A/B 문장)
  ../tennisvl-commentary-bridge-v2-20261128/review/human_review_templates_v2.csv (v2 36문형)
  ../tennisvl-commentary-bridge-v2-20261128/private/blind_key.json              (A/B ↔ v1/v2 — 서버 메모리에만, 공개 조건 전까지 응답에 넣지 않음)
블라인드 규칙:
  - 40쌍을 모두 저장하기 전에는 /api/reveal 이 403. 공개 후 수정은 saved_after_reveal=True 로 기록.
  - v2 문형 페이지는 v2 문장을 그대로 보여 주므로 40쌍을 모두 저장한 뒤에만 열림(먼저 보면 쌍 비교에서 v2 를 알아볼 수 있음).
저장: results/pairs_log.jsonl · results/templates_log.jsonl(모든 저장 이력, 덮어쓰지 않음) + results/pair_ratings.csv · results/template_ratings.csv(항목별 최신, 원자적 교체)
      results/reveal_log.jsonl(공개 시각). 버전 정체 열은 공개 후에만 CSV 에 채움."""
import csv, json, os, re, sys, time
from collections import Counter
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent; EXP = HERE.parent; SRC = EXP / 'tennisvl-commentary-bridge-v2-20261128'
sys.path.insert(0, str(EXP / 'tennisvl-visual-audit-20261128/scripts'))
import serve_audit as SA  # noqa: E402  (import 시 8774 주석 파일을 읽기만 함, 서버는 시작하지 않음)
SA.ROOT = HERE   # 정적 파일 = 이 폴더 review/
CLIPS = EXP / 'tennisvl-qlora-20261128/data/clips'
rows = lambda p: list(csv.DictReader(open(p, encoding='utf-8-sig')))
PAIRS = [{'id': r['review_id'], 'clip_id': r['clip_id(영상 확인용)'], 'A': r['해설_A'], 'B': r['해설_B']} for r in rows(SRC / 'review/human_review_pairs.csv')]
KEY = json.loads((SRC / 'private/blind_key.json').read_text())
assert len(PAIRS) == 40 and all(KEY[p['id']]['clip_id'] == p['clip_id'] and {KEY[p['id']]['A'], KEY[p['id']]['B']} == {'v1', 'v2'} for p in PAIRS)
PID = {p['id']: p for p in PAIRS}
TEMPL = [{'id': r['template_id'], 'situation': r['situation/side'], 'template': r['문형'], 'example': r['예문'], 'used': int(r['검증 340 사용 횟수'])}
         for r in rows(SRC / 'review/human_review_templates_v2.csv')]
assert len(TEMPL) == 36
TID = {t['id']: t for t in TEMPL}
R = HERE / 'results'; R.mkdir(exist_ok=True)
PLOG, TLOG, REV = R / 'pairs_log.jsonl', R / 'templates_log.jsonl', R / 'reveal_log.jsonl'
PCSV, TCSV = R / 'pair_ratings.csv', R / 'template_ratings.csv'
SC = ('1', '2', '3', '4', '5'); YN2 = ('있음', '없음')
PF = {'preference': ('A', 'B', '동률')}
for side in ('A', 'B'):
    PF.update({f'{side}_natural': SC, f'{side}_broadcast': SC, f'{side}_name_repeat': YN2, f'{side}_phrase_repeat': YN2})
TF = {'natural': SC, 'broadcast_ok': ('Y', 'N')}


def latest(path):
    d = {}
    if path.exists():
        for l in open(path): j = json.loads(l); d[j['id']] = j
    return d


def revealed(): return REV.exists() and REV.stat().st_size > 0


def complete(): return len(latest(PLOG)) == len(PAIRS)


def write_csvs():
    pl, tl, rv = latest(PLOG), latest(TLOG), revealed()
    cols = ['review_id', 'clip_id', '해설_A', '해설_B', *PF, 'memo', 'A_version', 'B_version', 'preferred_version', 'version', 'saved_after_reveal', 'saved_at']
    tmp = PCSV.with_suffix('.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(cols)
        for p in PAIRS:
            j = pl.get(p['id']); k = KEY[p['id']]
            ident = [k['A'], k['B'], (k[j['preference']] if j and j['preference'] in 'AB' else ('동률' if j else ''))] if rv else ['', '', '']
            if not j: w.writerow([p['id'], p['clip_id'], p['A'], p['B']] + [''] * len(PF) + [''] + ident + ['', '', '']); continue
            w.writerow([p['id'], p['clip_id'], p['A'], p['B']] + [j[c] for c in PF] + [j['memo']] + ident + [j['version'], j['saved_after_reveal'], j['saved_at']])
    os.replace(tmp, PCSV)
    cols = ['template_id', 'situation/side', '문형', '예문', '검증 340 사용 횟수', 'natural', 'broadcast_ok', 'awkward', 'version', 'saved_at']
    tmp = TCSV.with_suffix('.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(cols)
        for t in TEMPL:
            j = tl.get(t['id'])
            w.writerow([t['id'], t['situation'], t['template'], t['example'], t['used']] + ([j['natural'], j['broadcast_ok'], j['awkward'], j['version'], j['saved_at']] if j else [''] * 5))
    os.replace(tmp, TCSV)


def summary():
    pl = latest(PLOG); pref = Counter(); sums = {v: Counter() for v in ('v1', 'v2')}; n = Counter()
    for pid, j in pl.items():
        k = KEY[pid]; pref[k[j['preference']] if j['preference'] in 'AB' else '동률'] += 1
        for side in ('A', 'B'):
            v = k[side]; n[v] += 1
            sums[v]['natural'] += int(j[f'{side}_natural']); sums[v]['broadcast'] += int(j[f'{side}_broadcast'])
            sums[v]['name_repeat_yes'] += j[f'{side}_name_repeat'] == '있음'; sums[v]['phrase_repeat_yes'] += j[f'{side}_phrase_repeat'] == '있음'
    per = {v: {'n': n[v], 'mean_natural': round(sums[v]['natural'] / n[v], 2) if n[v] else None, 'mean_broadcast': round(sums[v]['broadcast'] / n[v], 2) if n[v] else None,
               'name_repeat_있음': sums[v]['name_repeat_yes'], 'phrase_repeat_있음': sums[v]['phrase_repeat_yes']} for v in ('v1', 'v2')}
    return {'preference': dict(pref), 'per_version': per, 'note': '평가자 1명·40쌍 기술 통계(검정 아님). 공개 후 수정분 포함 여부는 CSV saved_after_reveal 참고.'}


class H(SA.H):
    def do_GET(s):
        p = s.path.split('?')[0]
        m = re.fullmatch(r'/video/(P\d\d)', p)
        if m:
            if m[1] not in PID: return s._json(404, {})
            f = CLIPS / f"{PID[m[1]]['clip_id']}.mp4"
            return s._file(f, 'video/mp4') if f.exists() else s._json(404, {'error': '영상 없음'})
        if p == '/api/pairs':   # 정체(v1/v2) 없음
            st = {'pairs': PAIRS, 'ratings': latest(PLOG), 'complete': complete(), 'revealed': revealed()}
            if st['revealed']: st['key'] = {k: {'A': v['A'], 'B': v['B']} for k, v in KEY.items()}; st['summary'] = summary()
            return s._json(200, st)
        if p == '/api/reveal':
            if not complete(): return s._json(403, {'error': f'40쌍을 모두 저장해야 공개됩니다 (현재 {len(latest(PLOG))}/40)'})
            with SA.LOCK:
                if not revealed():
                    with open(REV, 'a') as f: f.write(json.dumps({'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'pairs_saved': len(latest(PLOG))}) + '\n')
                write_csvs()
            return s._json(200, {'key': {k: {'A': v['A'], 'B': v['B']} for k, v in KEY.items()}, 'summary': summary()})
        if p == '/api/templates':
            if not complete(): return s._json(403, {'error': f'블라인드 유지를 위해 40쌍 평가를 모두 저장한 뒤 열립니다 (현재 {len(latest(PLOG))}/40)'})
            return s._json(200, {'templates': TEMPL, 'ratings': latest(TLOG)})
        if p.startswith(('/private', '/results', '/scripts', '/api')): return s._json(404, {})
        return SimpleHTTPRequestHandler.do_GET(s)

    def do_POST(s):
        if s.path not in ('/api/save_pair', '/api/save_template'): return s._json(404, {})
        try: j = json.loads(s.rfile.read(int(s.headers.get('Content-Length', 0))) or b'{}')
        except ValueError: return s._json(400, {'error': 'bad json'})
        pair = s.path == '/api/save_pair'; F, ids, log = (PF, PID, PLOG) if pair else (TF, TID, TLOG)
        if j.get('id') not in ids: return s._json(400, {'error': 'id'})
        if not pair and not complete(): return s._json(403, {'error': '40쌍 평가를 먼저 저장하세요'})
        for k, opts in F.items():
            if str(j.get(k)) not in opts: return s._json(400, {'error': f'{k} 값을 선택하세요'})
        txt = str(j.get('memo' if pair else 'awkward') or '').strip()[:2000]
        with SA.LOCK:
            old = latest(log).get(j['id'], {})
            rec = {'id': j['id'], **{k: str(j[k]) for k in F}, ('memo' if pair else 'awkward'): txt, 'version': old.get('version', 0) + 1,
                   'saved_at': time.strftime('%Y-%m-%d %H:%M:%S')}
            if pair: rec['clip_id'] = PID[j['id']]['clip_id']; rec['saved_after_reveal'] = revealed()
            with open(log, 'a') as f: f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            write_csvs()
        out = {'saved': rec, 'complete': complete()}
        return s._json(200, out)


if __name__ == '__main__':
    with SA.LOCK: write_csvs()
    srv = ThreadingHTTPServer(('127.0.0.1', int(sys.argv[1]) if len(sys.argv) > 1 else 8776), H); srv.daemon_threads = True; srv.serve_forever()
