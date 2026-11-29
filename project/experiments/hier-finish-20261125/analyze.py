"""F형(A, A-G) vs H형(B1, B2, B3) — ZA S2 50 탐색적 평가. 채점 core3_fold.score 그대로.
Oracle(정답 그룹 사용): A-G, B2 — 실제 성능 아님. 출력: results/summary.json, results/report_tables.md, results/per_point.csv
"""
from __future__ import annotations
import csv, json, math, statistics as st, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hier  # noqa: E402
c3 = hier.c3; PHASE, GROUP = hier.PHASE, hier.GROUP
SIX = hier.RALLY + hier.SERVE; SEEDS = (42, 43, 44)
SYSTEMS = {'A': ('F', 'free'), 'A-G (Oracle)': ('F', 'A_G_oracle'), 'H 자유': ('H', 'free'), 'B3': ('H', 'B3'), 'B2 (Oracle)': ('H', 'B2_oracle'), '반대 그룹 고정(진단)': ('H', 'reverse_diag')}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 3), round(min(1, c + h), 3)]


def dur(r): return (r['window'][1] - r['window'][0]) / r['source_fps']
def dbin(r): d = dur(r); return '≤5초' if d <= 5 else '5–8초' if d <= 8 else '>8초'


def metrics(texts, R, ids, phase_field=None):
    sc = {c: (c3.score(texts[c], R[c]) if texts[c] is not None else None) for c in ids}
    fin = {c: (sc[c][1]['finish_type'] if sc[c] else None) for c in ids}
    gold = {c: R[c]['finish_type'] for c in ids}
    ph = {c: PHASE.get(fin[c]) for c in ids}                     # 최종 6종 예측을 그룹으로 접음
    if phase_field is not None: ph1 = phase_field                 # H 의 end_phase 칸(B1)
    else: ph1 = ph
    gph = {c: PHASE[gold[c]] for c in ids}
    k = sum(fin[c] == gold[c] for c in ids)
    err = [c for c in ids if fin[c] != gold[c]]
    m = {'n': len(ids), 'final6': k, 'final6_wilson95': wilson(k, len(ids)),
         'phase_acc(최종 예측 접기)': sum(ph[c] == gph[c] for c in ids),
         'phase_acc(1단계 칸)': sum(ph1.get(c) == gph[c] for c in ids) if phase_field is not None else None,
         'phase_conf': {f'{g}→{p}': sum(gph[c] == g and ph1.get(c) == p for c in ids) for g in GROUP for p in list(GROUP) + [None]},
         'recall6': {f: f"{sum(fin[c] == f for c in ids if gold[c] == f)}/{sum(gold[c] == f for c in ids)}" for f in SIX},
         'conf6': {g: {str(p): sum(1 for c in ids if gold[c] == g and fin[c] == p) for p in SIX + (None,)} for g in SIX},
         'pred_dist': {str(p): n for p, n in Counter(fin.values()).items()},
         'pred_service_winner': sum(fin[c] == '서비스 위너' for c in ids), 'pred_serve_end': sum(PHASE.get(fin[c]) == '서브 종료' for c in ids),
         'point_winner': sum(bool(sc[c] and sc[c][0]['point_winner']) for c in ids), 'server': sum(bool(sc[c] and sc[c][0]['server']) for c in ids),
         'invalid': sum(fin[c] not in SIX for c in ids),
         'errors_phase_wrong': sum(ph1.get(c) != gph[c] for c in err), 'errors_phase_right_detail_wrong': sum(ph1.get(c) == gph[c] for c in err),
         'phase_acc_by_duration': {b: f"{sum(ph1.get(c) == gph[c] for c in ids if dbin(R[c]) == b)}/{sum(dbin(R[c]) == b for c in ids)}" for b in ('≤5초', '5–8초', '>8초')}}
    return m, fin, ph1


def main():
    rows = [json.loads(l) for l in hier.VIEW.read_text().splitlines() if l.strip()]; R = {r['clip_id']: r for r in rows}
    E = {}
    for form in 'FH':
        for s in SEEDS:
            p = HERE / 'runs' / f'{form}{s}' / 'eval.jsonl'
            if p.exists(): E[(form, s)] = {x['clip_id']: x for x in (json.loads(l) for l in p.read_text().splitlines())}
    ids = list(next(iter(E.values())).keys())
    res = {'note': 'ZA S2 50 = 탐색적 평가(독립 성능 아님). A-G·B2 = 정답 그룹을 알려 준 Oracle 값', 'available': [f'{f}{s}' for f, s in E],
           'checks': {}, 'per_seed': {}, 'seed_summary': {}, 'pairs': {}}
    for (f, s), ev in E.items():
        res['checks'][f'{f}{s}'] = {'free_equal_stored': sum(x['free_equal_stored'] for x in ev.values()),
                                    **({'h_free_finish_in_own_phase_group': sum(1 for x in ev.values() if (c3.parse(x['free'])[1] or {}).get('finish_type') in GROUP.get(x.get('pred_phase'), ())),
                                        'pred_phase_invalid': sum(x.get('pred_phase') is None for x in ev.values()),
                                        'forced_decoding_invalid': sum(x.get('B2_oracle') is None for x in ev.values())} if f == 'H' else {})}
    FIN = {}
    for name, (form, field) in SYSTEMS.items():
        for s in SEEDS:
            if (form, s) not in E: continue
            ev = E[(form, s)]
            pf = {c: ev[c].get('pred_phase') for c in ids} if name in ('B3', 'H 자유') else None
            m, fin, _ = metrics({c: ev[c].get(field) for c in ids}, R, ids, pf)
            res['per_seed'][f'{name}/{s}'] = m; FIN[(name, s)] = fin
        vals = [res['per_seed'][f'{name}/{s}'] for s in SEEDS if f'{name}/{s}' in res['per_seed']]
        if vals:
            agg = lambda k: {'values': [v[k] for v in vals], 'mean': round(st.mean(v[k] for v in vals), 2), 'min': min(v[k] for v in vals), 'max': max(v[k] for v in vals)}
            res['seed_summary'][name] = {k: agg(k) for k in ('final6', 'phase_acc(최종 예측 접기)', 'pred_service_winner', 'pred_serve_end', 'point_winner', 'invalid',
                                                             'errors_phase_wrong', 'errors_phase_right_detail_wrong')}
            if vals[0]['phase_acc(1단계 칸)'] is not None: res['seed_summary'][name]['phase_acc(1단계 칸)'] = agg('phase_acc(1단계 칸)')
    # 오류 전파: B2 − B3, A-G − A (seed 별)
    res['propagation'] = {s: {'B2_minus_B3': res['per_seed'][f'B2 (Oracle)/{s}']['final6'] - res['per_seed'][f'B3/{s}']['final6'] if f'B3/{s}' in res['per_seed'] else None,
                              'AG_minus_A': res['per_seed'][f'A-G (Oracle)/{s}']['final6'] - res['per_seed'][f'A/{s}']['final6'] if f'A/{s}' in res['per_seed'] else None} for s in SEEDS}
    # 짝 비교: 같은 seed 의 A vs B3, A-G vs B2 (부호검정) + 포인트별 3-seed 정답 수
    for a, b in (('B3', 'A'), ('B2 (Oracle)', 'A-G (Oracle)'), ('H 자유', 'A')):
        for s in SEEDS:
            if (a, s) in FIN and (b, s) in FIN:
                fx = [c for c in ids if FIN[(a, s)][c] == R[c]['finish_type'] != FIN[(b, s)][c]]; br = [c for c in ids if FIN[(b, s)][c] == R[c]['finish_type'] != FIN[(a, s)][c]]
                res['pairs'][f'{a} vs {b}/seed{s}'] = {'improved': fx, 'worsened': br, 'p': round(c3.sign_test(len(fx), len(br)), 4)}
    have = [s for s in SEEDS if ('A', s) in FIN and ('B3', s) in FIN]
    pp = {c: {'A': sum(FIN[('A', s)][c] == R[c]['finish_type'] for s in have), 'B3': sum(FIN[('B3', s)][c] == R[c]['finish_type'] for s in have)} for c in ids}
    res['point_level'] = {'seeds': have, 'B3_more_seeds_correct': [c for c in ids if pp[c]['B3'] > pp[c]['A']], 'A_more_seeds_correct': [c for c in ids if pp[c]['A'] > pp[c]['B3']],
                          'majority_correct_A': sum(pp[c]['A'] * 2 > len(have) for c in ids), 'majority_correct_B3': sum(pp[c]['B3'] * 2 > len(have) for c in ids)}
    mi = [c for c in ids if pp[c]['B3'] * 2 > len(have) >= 1 and not pp[c]['A'] * 2 > len(have)]; mw = [c for c in ids if pp[c]['A'] * 2 > len(have) >= 1 and not pp[c]['B3'] * 2 > len(have)]
    res['point_level']['majority_improved'] = mi; res['point_level']['majority_worsened'] = mw; res['point_level']['majority_sign_p'] = round(c3.sign_test(len(mi), len(mw)), 4)
    (HERE / 'results/summary.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    with open(HERE / 'results/per_point.csv', 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh); keys = [k for k in FIN]
        w.writerow(['clip_id', 'gold_finish', 'gold_phase', 'duration_s'] + [f'{n}/{s}' for n, s in keys])
        for c in ids: w.writerow([c, R[c]['finish_type'], PHASE[R[c]['finish_type']], round(dur(R[c]), 1)] + [FIN[k][c] for k in keys])
    # 표
    L = ['# F형 vs H형 — ZA S2 50 (탐색적, 독립 성능 아님)', '', 'Oracle = 정답 그룹(서브/랠리 종료)을 디코딩에 사용 — 실제 성능 아님', '',
         '## seed 별 최종 6종 정확도 (평균 [최소–최대])', '| 시스템 | seed 42 | seed 43 | seed 44 | 평균 [범위] | 상위 2종(접기) | 1단계 칸 | 서비스 위너 예측 | 서브 종료 예측 | 득점 선수 | 무효 |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for name in SYSTEMS:
        if name not in res['seed_summary']: continue
        S = res['seed_summary'][name]; v = {s: res['per_seed'].get(f'{name}/{s}', {}).get('final6', '–') for s in SEEDS}
        f = lambda k: f"{S[k]['mean']} [{S[k]['min']}–{S[k]['max']}]" if k in S else '–'
        L.append(f"| {name} | {v[42]} | {v[43]} | {v[44]} | {f('final6')} | {f('phase_acc(최종 예측 접기)')} | {f('phase_acc(1단계 칸)')} | {f('pred_service_winner')} | {f('pred_serve_end')} | {f('point_winner')} | {f('invalid')} |")
    L += ['', '## 오류 전파 (seed 별)', '| seed | B2(Oracle) − B3 | A-G(Oracle) − A |', '|---|---|---|'] + [f"| {s} | {v['B2_minus_B3']} | {v['AG_minus_A']} |" for s, v in res['propagation'].items()]
    L += ['', '## 최종 오류 분해 (seed 42, 43, 44 순) — 1단계 그룹 오류 / 그룹 맞고 세부 오류', '| 시스템 | 1단계 오류 | 세부 오류 |', '|---|---|---|']
    for name in ('A', 'B3', 'H 자유'):
        if name in res['seed_summary']: L.append(f"| {name} | {res['seed_summary'][name]['errors_phase_wrong']['values']} | {res['seed_summary'][name]['errors_phase_right_detail_wrong']['values']} |")
    for name in ('A', 'B3', 'B2 (Oracle)', 'A-G (Oracle)'):
        for s in SEEDS:
            m = res['per_seed'].get(f'{name}/{s}')
            if not m: continue
            L += ['', f'### {name} seed {s}: 재현율 {m["recall6"]}', f'1단계 혼동 {m["phase_conf"]} · 길이별 1단계 {m["phase_acc_by_duration"]}',
                  '| 정답＼예측 | ' + ' | '.join(SIX) + ' | 무효 |', '|' + '---|' * (len(SIX) + 2)]
            L += [f"| {g} | " + ' | '.join(str(m['conf6'][g][p]) for p in SIX) + f" | {m['conf6'][g]['None']} |" for g in SIX]
    L += ['', '## 짝 비교 (같은 seed)', '| 비교 | 개선 | 악화 | p |', '|---|---|---|---|'] + [f"| {k} | {len(v['improved'])} {v['improved']} | {len(v['worsened'])} {v['worsened']} | {v['p']} |" for k, v in res['pairs'].items()]
    pl = res['point_level']
    L += ['', f"## 포인트별 (seed {pl['seeds']} 다수결)", f"A 다수 정답 {pl['majority_correct_A']} · B3 다수 정답 {pl['majority_correct_B3']} · 개선 {pl['majority_improved']} · 악화 {pl['majority_worsened']} · p={pl['majority_sign_p']}"]
    L += ['', '## 점검', '```', json.dumps(res['checks'], ensure_ascii=False, indent=1), '```']
    (HERE / 'results/report_tables.md').write_text('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
