"""Uniform(r1/epoch2 기존 저장 예측) vs E0-Dense(r1/epoch2, 프레임만 변경) — 검증 340. Oracle-Dense 는 진단 부분집합에서만 별도 보고(선택에 사용 금지).
출력: results/compare.json, results/paired_points.csv"""
import csv, json, math, random
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; R1 = ROOT.parent / 'tennisvl-qlora-20261128'
rd = lambda p: {json.loads(l)['id']: json.loads(l) for l in open(p)}
U = rd(R1 / 'results/eval/tvl_val__r1-epoch2.jsonl'); E = rd(ROOT / 'e0/results/eval/tvl_val__r1-epoch2.jsonl')
OP = ROOT / 'oracle/results/eval/tvl_val__r1-epoch2.jsonl'; O = rd(OP) if OP.exists() else {}
UC = ROOT / 'uniform_check/results/eval/tvl_val__r1-epoch2.jsonl'
res = {}
if UC.exists():
    uc = rd(UC); res['uniform_reuse_check'] = {'n': len(uc), 'identical_output_text': sum(uc[i]['output'] == U[i]['output'] for i in uc), 'identical_pred': sum(uc[i]['pred'] == U[i]['pred'] for i in uc)}
assert set(U) == set(E) and len(U) == 340
def role(r, w): return None if w not in ('위쪽', '아래쪽') else ('server' if w == r['gold']['server'] else 'returner')
def bucket(n): return '1' if n == 1 else '2' if n == 2 else '3-4' if n <= 4 else '5-8' if n <= 8 else '9+'
def sl(n): return 'short(1-2)' if n <= 2 else 'mid(3-4)' if n <= 4 else 'long(5+)'
def prf(g, p, l):
    tp = sum(a == l and b == l for a, b in zip(g, p)); fp = sum(a != l and b == l for a, b in zip(g, p)); fn = sum(a == l and b != l for a, b in zip(g, p))
    pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0; return round(pr, 4), round(rc, 4), round(2 * pr * rc / (pr + rc) if pr + rc else 0, 4)
def mf1(g, p, labels): return round(sum(prf(g, p, l)[2] for l in labels) / len(labels), 4)
def metrics(S, ids):
    R = [S[i] for i in ids]; P = [r['pred'] for r in R]; G = [r['gold'] for r in R]; n = len(R)
    gr = [role(r, r['gold']['point_winner']) for r in R]; pr = [role(r, r['pred'].get('point_winner')) for r in R]
    acc = lambda k: round(sum(p.get(k) == g[k] for p, g in zip(P, G)) / n, 4)
    sc = [(p.get('shot_count'), g['shot_count']) for p, g in zip(P, G) if isinstance(p.get('shot_count'), int)]
    return {'n': n, 'pw_acc': round(sum(a == b for a, b in zip(gr, pr)) / n, 4), 'pw_macro_f1': mf1(gr, pr, ('server', 'returner')),
            'server_PRF': prf(gr, pr, 'server'), 'receiver_PRF': prf(gr, pr, 'returner'), 'confusion(gold→pred)': dict(Counter(f'{a}→{b}' for a, b in zip(gr, pr))),
            'pred_server_rate': round(sum(x == 'server' for x in pr) / n, 4), 'gold_server_rate': round(sum(x == 'server' for x in gr) / n, 4),
            'server_acc': acc('server'), 'end_phase_acc': acc('end_phase'), 'end_phase_macro_f1': mf1([g['end_phase'] for g in G], [p.get('end_phase') for p in P], ('서브 종료', '랠리 종료')),
            'last_shot_acc': acc('last_shot'), 'last_shot_macro_f1': mf1([g['last_shot'] for g in G], [p.get('last_shot') for p in P], ('서브', '포핸드', '백핸드')),
            'last_shot_pred_dist': dict(Counter(p.get('last_shot') for p in P)), 'shot_mae': round(sum(abs(a - b) for a, b in sc) / max(1, len(sc)), 3),
            'shot_within1': round(sum(abs(a - b) <= 1 for a, b in sc) / n, 4), 'parse_rate': round(sum(r['parsed'] for r in R) / n, 4)}
def by(S, ids, key):
    g = defaultdict(list)
    for i in ids: g[key(S[i]['gold']['shot_count'])].append(i)
    return {k: {kk: v for kk, v in metrics(S, v).items() if kk in ('n', 'pw_acc', 'pw_macro_f1', 'receiver_PRF', 'pred_server_rate')} for k, v in sorted(g.items())}
def paired(A, B, ids, Bn=10000):
    ok = lambda S, i: role(S[i], S[i]['pred'].get('point_winner')) == role(S[i], S[i]['gold']['point_winner'])
    b01 = sum(ok(A, i) and not ok(B, i) for i in ids); b10 = sum(ok(B, i) and not ok(A, i) for i in ids); n = b01 + b10
    out = {'both_correct': sum(ok(A, i) and ok(B, i) for i in ids), 'uniform_only_correct': b01, 'dense_only_correct': b10, 'both_wrong': sum(not ok(A, i) and not ok(B, i) for i in ids),
           'mcnemar_exact_p': round(min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b01, b10) + 1)) / 2 ** n), 4) if n else 1.0,
           'pred_flip': dict(Counter(f"{role(A[i], A[i]['pred'].get('point_winner'))}→{role(B[i], B[i]['pred'].get('point_winner'))}" for i in ids
                                     if A[i]['pred'].get('point_winner') != B[i]['pred'].get('point_winner')))}
    rng = random.Random(0); D = {'pw_macro_f1': [], 'pw_acc': [], 'receiver_recall': []}
    for _ in range(Bn):
        s = [rng.choice(ids) for _ in ids]; a, b = metrics(A, s), metrics(B, s)
        D['pw_macro_f1'].append(b['pw_macro_f1'] - a['pw_macro_f1']); D['pw_acc'].append(b['pw_acc'] - a['pw_acc']); D['receiver_recall'].append(b['receiver_PRF'][1] - a['receiver_PRF'][1])
    a, b = metrics(A, ids), metrics(B, ids); pt = {'pw_macro_f1': b['pw_macro_f1'] - a['pw_macro_f1'], 'pw_acc': b['pw_acc'] - a['pw_acc'], 'receiver_recall': b['receiver_PRF'][1] - a['receiver_PRF'][1]}
    for k, v in D.items():
        v.sort(); out[k] = {'diff': round(pt[k], 4), 'ci95': [round(v[int(Bn * .025)], 4), round(v[int(Bn * .975)], 4)], 'P(diff>0)': round(sum(x > 0 for x in v) / Bn, 3)}
    return out
ALL = sorted(U)
res['uniform'] = metrics(U, ALL); res['e0_dense'] = metrics(E, ALL)
res['by_bucket'] = {'uniform': by(U, ALL, bucket), 'e0_dense': by(E, ALL, bucket)}
res['by_length'] = {'uniform': by(U, ALL, sl), 'e0_dense': by(E, ALL, sl)}
res['paired_e0_vs_uniform'] = paired(U, E, ALL)
res['paired_by_length'] = {k: {kk: v for kk, v in paired(U, E, [i for i in ALL if sl(U[i]['gold']['shot_count']) == k], 2000).items() if kk in ('both_correct', 'uniform_only_correct', 'dense_only_correct', 'both_wrong', 'mcnemar_exact_p')}
                           for k in ('short(1-2)', 'mid(3-4)', 'long(5+)')}
mm = defaultdict(lambda: [0, 0, 0])
for i in ALL:
    m = U[i]['match_id']; mm[m][0] += 1; mm[m][1] += role(U[i], U[i]['pred'].get('point_winner')) == role(U[i], U[i]['gold']['point_winner']); mm[m][2] += role(E[i], E[i]['pred'].get('point_winner')) == role(E[i], E[i]['gold']['point_winner'])
res['per_match'] = {'better': sum(v[2] > v[1] for v in mm.values()), 'worse': sum(v[2] < v[1] for v in mm.values()), 'same': sum(v[2] == v[1] for v in mm.values())}
if O:
    sub = sorted(O)
    res['ORACLE_DIAGNOSTIC(선택·조정에 사용 금지)'] = {'n_subset': len(sub), 'note': '같은 179포인트의 Uniform·E0 와만 비교. 전체 340 지표와 직접 비교하지 않음.', 'uniform': metrics(U, sub), 'e0_dense': metrics(E, sub), 'oracle_dense': metrics(O, sub),
                                                  'paired_oracle_vs_uniform': paired(U, O, sub, 5000), 'by_length': {'uniform': by(U, sub, sl), 'e0_dense': by(E, sub, sl), 'oracle_dense': by(O, sub, sl)}}
(ROOT / 'results/compare.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
with open(ROOT / 'results/paired_points.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['clip_id', 'match_id', 'shot_count', 'gold_point_winner', 'uniform_pred', 'e0_pred', 'oracle_pred', 'uniform_ok', 'e0_ok', 'oracle_ok'])
    for i in ALL:
        g = U[i]['gold']['point_winner']; o = O.get(i, {}).get('pred', {}).get('point_winner') if O else None
        w.writerow([i, U[i]['match_id'], U[i]['gold']['shot_count'], g, U[i]['pred'].get('point_winner'), E[i]['pred'].get('point_winner'), o, U[i]['pred'].get('point_winner') == g, E[i]['pred'].get('point_winner') == g, (o == g) if o else ''])
print(json.dumps(res, ensure_ascii=False, indent=1))
