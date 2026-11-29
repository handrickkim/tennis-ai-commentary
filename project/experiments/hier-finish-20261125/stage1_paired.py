"""1단계(서브/랠리 종료) 정답 여부의 같은 seed 짝 비교: A(6종 접기) vs B3(H형 end_phase). results/per_point.csv 만 읽음."""
import csv, json
from math import comb
from pathlib import Path
H = Path(__file__).resolve().parent
S = {'서브 에이스', '서비스 위너', '더블폴트'}
g = lambda f: '서브 종료' if f in S else '랠리 종료'
rows = list(csv.DictReader(open(H / 'results/per_point.csv', encoding='utf-8-sig')))
def p2(b, w):
    n = b + w; k = min(b, w)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
out = {}
for s in ('42', '43', '44'):
    a = [g(r[f'A/{s}']) == r['gold_phase'] for r in rows]; b = [g(r[f'B3/{s}']) == r['gold_phase'] for r in rows]
    imp = [r['clip_id'] for r, x, y in zip(rows, a, b) if y and not x]; wor = [r['clip_id'] for r, x, y in zip(rows, a, b) if x and not y]
    srv = [r for r in rows if r['gold_phase'] == '서브 종료']
    out[s] = {'A': sum(a), 'B3': sum(b), 'improved': imp, 'worsened': wor, 'p': round(p2(len(imp), len(wor)), 4),
              'serve_end_recall_A': sum(g(r[f'A/{s}']) == '서브 종료' for r in srv), 'serve_end_recall_B3': sum(g(r[f'B3/{s}']) == '서브 종료' for r in srv), 'n_serve_end': len(srv)}
(H / 'results/stage1_paired.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out, ensure_ascii=False, indent=1))
