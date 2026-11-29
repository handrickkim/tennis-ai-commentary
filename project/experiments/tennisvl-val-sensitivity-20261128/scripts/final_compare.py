"""최종 통합 비교(CPU, 저장 예측만). 원본 라벨(기본) vs 7건 보정 가정(민감도) 분리 보고.
340 공통: r1/epoch1, r1/epoch2(=Uniform), s2/epoch1, s2/epoch2, e0_dense(r1e2 + E0 프레임)
179 부분집합: Oracle-Dense 는 같은 179 안의 Uniform(r1e2)·E0 와만 비교.
지표: Acc, Macro-F1(server/returner), 리시버 recall, 항상-서버 기준선 대비, 더블폴트(8), 5+타, 쌍대 bootstrap(10,000, seed 0) + exact McNemar vs r1e2.
출력: results/final_compare.json, results/final_paired_points.csv"""
import csv, json, math, random
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent
A7 = {i['clip_id']: i['assumed_point_winner'] for i in json.loads((ROOT / 'assumed_labels_7.json').read_text())['items']}
rd = lambda p: {json.loads(l)['id']: json.loads(l) for l in open(p)}
SYS = {'r1/epoch1': EXP / 'tennisvl-qlora-20261128/results/eval/tvl_val__r1-epoch1.jsonl',
       'r1/epoch2': EXP / 'tennisvl-qlora-20261128/results/eval/tvl_val__r1-epoch2.jsonl',
       's2/epoch1': EXP / 'tennisvl-s2clean-20261128/results/eval/tvl_val__s2-epoch1.jsonl',
       's2/epoch2': EXP / 'tennisvl-s2clean-20261128/results/eval/tvl_val__s2-epoch2.jsonl',
       'e0_dense': EXP / 'tennisvl-dense-infer-20261128/e0/results/eval/tvl_val__r1-epoch2.jsonl'}
ORA = EXP / 'tennisvl-dense-infer-20261128/oracle/results/eval/tvl_val__r1-epoch2.jsonl'
S = {k: rd(v) for k, v in SYS.items()}; O = rd(ORA)
PT = {r['clip_id']: r for r in csv.DictReader(open(EXP / 'tennisvl-r1-error-analysis-20261128/point_table.csv', encoding='utf-8-sig'))}
ALL = sorted(S['r1/epoch2']); assert all(set(v) == set(ALL) for v in S.values()) and len(ALL) == 340 and set(O) <= set(ALL)
SUB = sorted(O)
DF = [i for i in ALL if PT[i]['end_type'] == '더블폴트']; LONG = [i for i in ALL if int(PT[i]['shot_count']) >= 5]


def gold_role(r, assumed):
    w = A7.get(r['id'], r['gold']['point_winner']) if assumed else r['gold']['point_winner']
    return 'server' if w == r['gold']['server'] else 'returner'


def pred_role(r):
    w = r['pred'].get('point_winner'); return None if w not in ('위쪽', '아래쪽') else ('server' if w == r['gold']['server'] else 'returner')


def met(D, ids, assumed):
    g = [gold_role(D[i], assumed) for i in ids]; p = [pred_role(D[i]) for i in ids]; n = len(ids); f1 = {}; rec = {}
    for l in ('server', 'returner'):
        tp = sum(a == l and b == l for a, b in zip(g, p)); fp = sum(a != l and b == l for a, b in zip(g, p)); fn = sum(a == l and b != l for a, b in zip(g, p))
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0; f1[l] = 2 * pr * rc / (pr + rc) if pr + rc else 0; rec[l] = rc
    acc = sum(a == b for a, b in zip(g, p)) / n; base = sum(x == 'server' for x in g) / n
    return {'n': n, 'acc': round(acc, 4), 'macro_f1': round((f1['server'] + f1['returner']) / 2, 4), 'receiver_recall': round(rec['returner'], 4),
            'server_recall': round(rec['server'], 4), 'pred_server_rate': round(sum(x == 'server' for x in p) / n, 4),
            'always_server_acc': round(base, 4), 'gain_over_always_server': round(acc - base, 4)}


def ok(D, i, assumed): return pred_role(D[i]) == gold_role(D[i], assumed)


def paired(B, X, ids, assumed, nb=10000):
    b = sum(ok(B, i, assumed) and not ok(X, i, assumed) for i in ids); x = sum(ok(X, i, assumed) and not ok(B, i, assumed) for i in ids); n = b + x
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, x) + 1)) / 2 ** n) if n else 1.0
    rng = random.Random(0); D = {'acc': [], 'macro_f1': [], 'receiver_recall': []}
    for _ in range(nb):
        s = [rng.choice(ids) for _ in ids]; mb, mx = met(B, s, assumed), met(X, s, assumed)
        for k in D: D[k].append(mx[k] - mb[k])
    mb, mx = met(B, ids, assumed), met(X, ids, assumed); out = {'base_only_correct': b, 'new_only_correct': x, 'mcnemar_exact_p': round(p, 4)}
    for k, v in D.items():
        v.sort(); out[k] = {'diff': round(mx[k] - mb[k], 4), 'ci95': [round(v[int(nb * .025)], 4), round(v[int(nb * .975)], 4)], 'P(diff>0)': round(sum(t > 0 for t in v) / nb, 3)}
    return out


def match_cmp(B, X, ids, assumed):
    m = {}
    for i in ids: k = B[i]['match_id']; a = m.setdefault(k, [0, 0]); a[0] += ok(B, i, assumed); a[1] += ok(X, i, assumed)
    return {'better': sum(v[1] > v[0] for v in m.values()), 'worse': sum(v[1] < v[0] for v in m.values()), 'same': sum(v[1] == v[0] for v in m.values())}


res = {'note': '기본=원본 라벨. 7건 보정 가정은 민감도 분석(가상 라벨)이며 공식 성능·실제 모델 개선이 아님. 검증 340은 반복 재사용됨(모델·설정 선택에 사용) → 낙관 편향 가능. 공식 테스트 미사용.',
       'n_double_fault': len(DF), 'n_long5plus': len(LONG), 'assumed_in_340': sum(i in A7 for i in ALL), 'assumed_in_oracle179': sum(i in A7 for i in SUB)}
for lab, assumed in (('original', False), ('assumed7', True)):
    R = {'340': {}, 'paired_vs_r1e2_340': {}, 'per_match_vs_r1e2': {}, 'oracle179': {}}
    for k, D in S.items():
        R['340'][k] = {**met(D, ALL, assumed), 'double_fault_correct': f"{sum(ok(D, i, assumed) for i in DF)}/{len(DF)}",
                       'long5plus': met(D, LONG, assumed)}
        if k != 'r1/epoch2':
            R['paired_vs_r1e2_340'][k] = paired(S['r1/epoch2'], D, ALL, assumed)
            R['per_match_vs_r1e2'][k] = match_cmp(S['r1/epoch2'], D, ALL, assumed)
            R['paired_vs_r1e2_340'][k]['long5plus_mcnemar'] = {kk: vv for kk, vv in paired(S['r1/epoch2'], D, LONG, assumed, 1).items() if kk in ('base_only_correct', 'new_only_correct', 'mcnemar_exact_p')}
    R['oracle179'] = {'uniform(r1e2)': met(S['r1/epoch2'], SUB, assumed), 'e0_dense': met(S['e0_dense'], SUB, assumed), 'oracle_dense': met(O, SUB, assumed),
                      'paired_oracle_vs_uniform': paired(S['r1/epoch2'], O, SUB, assumed), 'paired_oracle_vs_e0': paired(S['e0_dense'], O, SUB, assumed)}
    res[lab] = R
(ROOT / 'results/final_compare.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
with open(ROOT / 'results/final_paired_points.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['clip_id', 'match_id', 'shot_count', 'end_type', 'gold_role_original', 'gold_role_assumed7', 'assumed_changed'] + [f'{k}_role' for k in S] + ['oracle_role'])
    for i in ALL:
        r = S['r1/epoch2'][i]
        w.writerow([i, r['match_id'], PT[i]['shot_count'], PT[i]['end_type'], gold_role(r, False), gold_role(r, True), i in A7] + [pred_role(S[k][i]) for k in S] + [pred_role(O[i]) if i in O else ''])
print(json.dumps(res, ensure_ascii=False, indent=1))
