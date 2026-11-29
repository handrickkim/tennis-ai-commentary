"""r1/epoch2 대비 ef/epoch2 쌍대 부트스트랩(검증 340, 클립 단위 10,000회, seed 0) — Macro-F1·Acc·리시버 재현율 차이의 95% 구간."""
import json, random
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; R1 = ROOT.parent / 'tennisvl-qlora-20261128'
def load(p): return {json.loads(l)['id']: json.loads(l) for l in open(p)}
A = load(R1 / 'results/eval/tvl_val__r1-epoch2.jsonl'); B = load(ROOT / 'results/eval/tvl_val__ef-epoch2.jsonl'); ids = sorted(A)
def lab(r, w): return None if w not in ('위쪽', '아래쪽') else ('S' if w == r['gold']['server'] else 'R')
def stats(D, s):
    g = [lab(D[i], D[i]['gold']['point_winner']) for i in s]; p = [lab(D[i], (D[i].get('pred') or {}).get('point_winner')) for i in s]
    f = []
    for l in 'SR':
        tp = sum(a == l and b == l for a, b in zip(g, p)); fp = sum(a != l and b == l for a, b in zip(g, p)); fn = sum(a == l and b != l for a, b in zip(g, p))
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0; f.append((2 * pr * rc / (pr + rc) if pr + rc else 0, rc))
    return (f[0][0] + f[1][0]) / 2, sum(a == b for a, b in zip(g, p)) / len(s), f[1][1]
rng = random.Random(0); D = []
for _ in range(10000):
    s = [rng.choice(ids) for _ in ids]; a = stats(A, s); b = stats(B, s); D.append([y - x for x, y in zip(a, b)])
out = {}
for k, n in enumerate(['macro_f1', 'acc', 'receiver_recall']):
    v = sorted(d[k] for d in D); out[n] = {'point': round(stats(B, ids)[k] - stats(A, ids)[k], 4), 'ci95': [round(v[250], 4), round(v[9749], 4)], 'P(diff>0)': round(sum(x > 0 for x in v) / 1e4, 3)}
(ROOT / 'results/compare/bootstrap_ef2_vs_r1e2.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out))
