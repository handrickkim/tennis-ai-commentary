"""Oracle16 3단계(CPU): 4조건 × 일반/제약 생성 결과 비교. 채점은 core3_fold.score 그대로.
주 평가 = 확실 17 · 일반 그리디. 보조 = 제약 생성. 민감도 = 불확실 7 (주 평가와 합치지 않음).
짝 비교: 같은 포인트에서 한쪽만 맞힌 수로 정확 부호검정(양측, core3_fold.sign_test). 정확도는 Wilson 95% 구간.
출력: results/summary.json, results/per_point.csv, results/report_tables.md
"""
from __future__ import annotations
import csv, json, math, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'finish-analysis-20261124'))
import constrained_gen as cg  # noqa: E402
c3 = cg.c3
CONDS = ('v16r', 'taildense', 'oracle_c', 'oracle_ce')
NAME = {'v16r': 'V16-R', 'taildense': 'TailDense', 'oracle_c': 'Oracle-C', 'oracle_ce': 'Oracle-C+E'}
PAIRS = (('oracle_c', 'taildense'), ('oracle_c', 'v16r'), ('taildense', 'v16r'), ('oracle_ce', 'oracle_c'), ('oracle_ce', 'v16r'))
SERVE_END = ('서비스 위너', '서브 에이스', '더블폴트')


def wilson(k, n, z=1.96):
    if n == 0: return None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 3), round(min(1, c + h), 3)]


def main():
    cfg = json.loads((HERE / 'config.json').read_text())
    lab = {r['point_id']: r for r in csv.DictReader(open(cfg['labels'], encoding='utf-8-sig'))}
    cert = {p: r['certainty(확실/불확실/판단불가)'].strip() for p, r in lab.items()}
    run, rows, _ = cg.tv.setup(cg.cs.FRAMES); R = {r['clip_id']: r for r in rows}
    S = {}   # S[cond][mode][pid] = (metrics, pred, gold)
    for c in CONDS:
        recs = [json.loads(l) for l in (HERE / f'runs/{c}.jsonl').read_text().splitlines()]
        S[c] = {m: {x['clip_id']: c3.score(x[m], R[x['clip_id']]) for x in recs} for m in ('plain', 'constrained')}
    groups = {'certain': [p for p in lab if cert[p] == '확실'], 'uncertain': [p for p in lab if cert[p] == '불확실']}
    res = {'note': '개발용 — ZA 24포인트(탐지기·검수에 이미 쓰인 경기). 독립 평가 아님. 주 평가 = 확실 17 · 일반 그리디',
           'n': {g: len(v) for g, v in groups.items()}, 'gold_finish': {g: dict(Counter(R[p]['finish_type'] for p in v)) for g, v in groups.items()},
           'metrics': {}, 'pairs': {}}
    for g, ids in groups.items():
        for mode in ('plain', 'constrained'):
            for c in CONDS:
                sc = S[c][mode]; n = len(ids)
                k = {f: sum(sc[p][0][f] for p in ids) for f in ('finish_type', 'point_winner', 'server', 'all3', 'json_parsed')}
                preds = Counter(sc[p][1]['finish_type'] for p in ids)
                res['metrics'][f'{g}/{mode}/{c}'] = {
                    'n': n, **{f'{f}_correct': v for f, v in k.items()}, 'finish_wilson95': wilson(k['finish_type'], n), 'winner_wilson95': wilson(k['point_winner'], n),
                    'pred_service_winner': preds.get('서비스 위너', 0), 'pred_serve_end_total': sum(preds.get(s, 0) for s in SERVE_END),
                    'pred_finish_dist': dict(preds)}
            for a, b in PAIRS:
                for f in ('finish_type', 'point_winner'):
                    A, B = S[a][mode], S[b][mode]
                    fixed = [p for p in ids if A[p][0][f] and not B[p][0][f]]; broke = [p for p in ids if B[p][0][f] and not A[p][0][f]]
                    changed = [p for p in ids if A[p][1][f] != B[p][1][f]]
                    res['pairs'][f'{g}/{mode}/{NAME[a]} vs {NAME[b]}/{f}'] = {
                        'a_only_correct(개선)': fixed, 'b_only_correct(악화)': broke, 'sign_test_p': round(c3.sign_test(len(fixed), len(broke)), 4),
                        'prediction_changed': len(changed), 'n': len(ids)}
    (HERE / 'results/summary.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    with open(HERE / 'results/per_point.csv', 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['point_id', 'certainty', 'gold_finish', 'gold_winner'] + [f'{NAME[c]}_{m}_{f}' for m in ('plain', 'constrained') for c in CONDS for f in ('finish', 'winner')])
        for p in lab:
            w.writerow([p, cert[p], R[p]['finish_type'], R[p]['point_winner']] +
                       [S[c][m][p][1][f] for m in ('plain', 'constrained') for c in CONDS for f in ('finish_type', 'point_winner')])
    L = []
    for g in groups:
        for mode in ('plain', 'constrained'):
            L += [f'\n### {g} / {mode}', '| 조건 | 종료 방식 | 95% 구간 | 득점 선수 | 서브 선수 | 서비스 위너 예측 | 서브 종료 예측(3종) | 예측 분포 |', '|---|---|---|---|---|---|---|---|']
            for c in CONDS:
                m = res['metrics'][f'{g}/{mode}/{c}']
                L.append(f"| {NAME[c]} | {m['finish_type_correct']}/{m['n']} | {m['finish_wilson95']} | {m['point_winner_correct']}/{m['n']} | {m['server_correct']}/{m['n']} | "
                         f"{m['pred_service_winner']} | {m['pred_serve_end_total']} | {m['pred_finish_dist']} |")
            L += ['', '| 비교 | 항목 | 개선 | 악화 | 부호검정 p | 예측 바뀜 |', '|---|---|---|---|---|---|']
            for a, b in PAIRS:
                for f in ('finish_type', 'point_winner'):
                    x = res['pairs'][f'{g}/{mode}/{NAME[a]} vs {NAME[b]}/{f}']
                    L.append(f"| {NAME[a]} vs {NAME[b]} | {f} | {len(x['a_only_correct(개선)'])} {x['a_only_correct(개선)']} | {len(x['b_only_correct(악화)'])} {x['b_only_correct(악화)']} | {x['sign_test_p']} | {x['prediction_changed']} |")
    (HERE / 'results/report_tables.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
