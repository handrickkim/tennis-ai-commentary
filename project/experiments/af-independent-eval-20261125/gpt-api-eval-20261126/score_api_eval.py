"""로컬 채점 전용(API 호출 없음). 사용: python3 -B score_api_eval.py runs/<model>_<시각>.jsonl
정답(gpt6_test_5points_answers.csv)과 비교한 결과를 runs/<같은이름>_score.json 에 새로 쓴다."""
import csv, json, re, sys
from pathlib import Path
run = Path(sys.argv[1]).resolve()
gold = {r['point_id']: r for r in csv.DictReader(open(run.parents[2] / 'gpt6-test-20261126' / 'gpt6_test_5points_answers.csv', encoding='utf-8'))}
def parse(t):
    m = re.search(r'\{.*?\}', re.sub(r'```(json)?', '', t or ''), re.S)
    try: return json.loads(m.group(0)) if m else {}
    except Exception: return {}
recs = [json.loads(l) for l in open(run, encoding='utf-8')]
bad = [r['point_id'] for r in recs if r['http_status'] != 200]
if bad or len(recs) != 5:
    sys.exit(f'채점 중단: 응답 실패 {bad} / 기록 {len(recs)}개 — API 오류를 오답으로 세지 않음')
rows = []
for r in recs:
    p = parse(r['raw_output']); g = gold[r['point_id']]
    ok = {k: int(p.get(k) == g[k]) for k in ('server', 'point_winner', 'finish_type')}
    rows.append({'point_id': r['point_id'], 'pred': p, 'gold': {k: g[k] for k in ok}, **{k + '_ok': v for k, v in ok.items()}, 'all3_ok': int(all(ok.values()))})
summ = {k: sum(x[k] for x in rows) for k in ('server_ok', 'point_winner_ok', 'finish_type_ok', 'all3_ok')} | {'n': len(rows)}
out = run.with_name(run.stem + '_score.json'); assert not out.exists()
out.write_text(json.dumps({'summary': summ, 'rows': rows}, ensure_ascii=False, indent=1), encoding='utf-8'); print(summ)
