"""A(기존 어댑터·저장 예측) / A-R(같은 설정 재학습) / B(+ZA S1) 를 ZA S2 50 에서 비교. 채점은 core3_fold.score 그대로.
주 = 일반 greedy, 보조 = 제약 생성(A 는 finish-analysis 저장 결과). ZA S2 는 탐색적 평가 데이터 — 독립 일반화 성능 아님.
출력: results/summary.json, results/per_point.csv, results/report_tables.md
"""
from __future__ import annotations
import csv, json, math, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402
c3 = run.c3
EXP = run.EXP
SYS = ('A', 'AR', 'B'); NAME = {'A': 'A (기존)', 'AR': 'A-R (재학습)', 'B': 'B (+ZA S1)'}
RALLY = ('위너', '아웃', '네트 실수'); SERVE = ('서비스 위너', '서브 에이스', '더블폴트'); ALL6 = RALLY + SERVE
PAIRS = (('B', 'A'), ('AR', 'A'), ('B', 'AR'))


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 3), round(min(1, c + h), 3)]


def main():
    _, rows = run.setup('B'); R = {r['clip_id']: r for r in rows}
    test = [r['clip_id'] for r in rows if r['session_id'] == run.FOLD]
    A_plain = {p['clip_id']: p['output'] for p in (json.loads(l) for l in (EXP / 'mm-retrain-prep-20261124/runs/variable16/folds/zverev_alcaraz_match_01/predictions.jsonl').read_text().splitlines()) if p['system'] == 'lora'}
    A_base = {p['clip_id']: p['output'] for p in (json.loads(l) for l in (EXP / 'mm-retrain-prep-20261124/runs/variable16/folds/zverev_alcaraz_match_01/predictions.jsonl').read_text().splitlines()) if p['system'] == 'base'}
    A_con = {x['clip_id']: x['after'] for x in (json.loads(l) for l in (EXP / 'finish-analysis-20261124/runs/constrained-gen/constrained/zverev_alcaraz_match_01.jsonl').read_text().splitlines())}
    out = {'A': {'plain': A_plain, 'constrained': A_con}}; checks = {}
    for n in ('AR', 'B'):
        d = HERE / 'runs' / n
        P = [json.loads(l) for l in (d / 'folds' / run.FOLD / 'predictions.jsonl').read_text().splitlines()]
        C = {x['clip_id']: x for x in (json.loads(l) for l in (d / 'constrained.jsonl').read_text().splitlines())}
        out[n] = {'plain': {p['clip_id']: p['output'] for p in P if p['system'] == 'lora'}, 'constrained': {k: v['constrained'] for k, v in C.items()}}
        base = {p['clip_id']: p['output'] for p in P if p['system'] == 'base'}
        rep = json.loads((d / 'folds' / run.FOLD / 'training_report.json').read_text())
        checks[n] = {'base_equal_stored': f"{sum(base[c] == A_base[c] for c in test)}/{len(test)}",
                     'plain_regenerated_equal': f"{sum(v['plain_equal_run_fold'] for v in C.values())}/{len(C)}",
                     'train_count': rep['train_count'], 'optimizer_steps': rep['optimizer_steps'], 'training_seconds': rep['training_seconds'],
                     'final_train_loss': round(rep['epochs'][-1]['train_loss_running'], 4), 'peak_reserved_gib': round(rep['training_peak_gpu']['peak_reserved_bytes'] / 2**30, 2),
                     'reload_all_equal': rep['reload']['all_equal'], 'adapter_sha256': rep['adapter']['sha256'],
                     'train_finish_distribution': rep['train_finish_distribution']}
    checks['AR']['adapter_identical_to_A'] = checks['AR']['adapter_sha256'] == '7be7941254122b1a472dfa775e5341887a3fb9811f5ea5697106796ad4af621b'
    checks['AR']['plain_outputs_identical_to_A'] = f"{sum(out['AR']['plain'][c] == A_plain[c] for c in test)}/{len(test)}"
    S = {s: {m: {c: c3.score(out[s][m][c], R[c]) for c in test} for m in ('plain', 'constrained')} for s in SYS}
    train_n = {'A': json.loads((EXP / 'mm-retrain-prep-20261124/runs/variable16/folds/zverev_alcaraz_match_01/training_report.json').read_text())['train_finish_distribution'],
               'AR': checks['AR']['train_finish_distribution'], 'B': checks['B']['train_finish_distribution']}
    gold = Counter(R[c]['finish_type'] for c in test); rally_ids = [c for c in test if R[c]['finish_type'] in RALLY]
    res = {'note': 'ZA S2 50 = 탐색적 평가 데이터(이전 실험에서 반복 사용, 같은 경기). 독립 일반화 성능 아님', 'n': len(test), 'gold_finish': dict(gold),
           'checks': checks, 'metrics': {}, 'pairs': {}}
    L = ['# A / A-R / B 비교 — ZA S2 50 (탐색적 평가)', '', f'정답 분포: {dict(gold)}', '', '## 재현·학습 점검', '```', json.dumps(checks, ensure_ascii=False, indent=1), '```']
    for m in ('plain', 'constrained'):
        L += ['', f'## {m}', '| 시스템 | 종료 방식 | 95% 구간 | 위너 재현율 | 아웃 재현율 | 네트 재현율 | 랠리 3종 정답 | 서비스 위너 예측 | 서브 종료 예측 | 득점 선수 | 서브 선수 |', '|---|---|---|---|---|---|---|---|---|---|---|']
        for s in SYS:
            sc = S[s][m]; pred = {c: sc[c][1]['finish_type'] for c in test}
            k = sum(sc[c][0]['finish_type'] for c in test)
            rec = {f: (sum(pred[c] == f for c in test if R[c]['finish_type'] == f), gold[f]) for f in RALLY}
            conf = {g: {p: sum(1 for c in test if R[c]['finish_type'] == g and pred[c] == p) for p in ALL6 + (None,)} for g in ALL6}
            conf3 = {g: {**{p: conf[g][p] for p in RALLY}, '서브 종료로 예측': sum(conf[g][p] for p in SERVE), '무효': conf[g][None]} for g in RALLY}
            pc = Counter(pred.values())
            mt = {'finish_correct': k, 'finish_wilson95': wilson(k, len(test)), 'recall': {f: f'{a}/{b}' for f, (a, b) in rec.items()},
                  'rally3_correct_on_rally_gold': sum(pred[c] == R[c]['finish_type'] for c in rally_ids), 'confusion_rally3x3_plus': conf3, 'confusion_6x6': conf,
                  'pred_dist': {str(k): v for k, v in pc.items()}, 'pred_service_winner': pc.get('서비스 위너', 0), 'pred_serve_end': sum(pc.get(f, 0) for f in SERVE),
                  'point_winner_correct': sum(sc[c][0]['point_winner'] for c in test), 'server_correct': sum(sc[c][0]['server'] for c in test),
                  'train_vs_pred': {f: {'train': train_n[s].get(f, 0), 'pred': pc.get(f, 0), 'gold': gold.get(f, 0)} for f in ALL6}}
            res['metrics'][f'{m}/{s}'] = mt
            L.append(f"| {NAME[s]} | {k}/50 | {mt['finish_wilson95']} | {mt['recall']['위너']} | {mt['recall']['아웃']} | {mt['recall']['네트 실수']} | {mt['rally3_correct_on_rally_gold']}/{len(rally_ids)} | "
                     f"{mt['pred_service_winner']} ({mt['pred_service_winner'] * 2}%) | {mt['pred_serve_end']} | {mt['point_winner_correct']}/50 | {mt['server_correct']}/50 |")
        for s in SYS:
            c3x = res['metrics'][f'{m}/{s}']['confusion_rally3x3_plus']
            L += ['', f'혼동행렬 {NAME[s]} ({m}) — 행 정답, 열 예측', '| 정답＼예측 | 위너 | 아웃 | 네트 실수 | 서브 종료로 예측 | 무효 |', '|---|---|---|---|---|---|']
            L += [f"| {g} | {c3x[g]['위너']} | {c3x[g]['아웃']} | {c3x[g]['네트 실수']} | {c3x[g]['서브 종료로 예측']} | {c3x[g]['무효']} |" for g in RALLY]
        L += ['', '| 비교 | 항목 | 개선(앞쪽만 정답) | 악화(뒤쪽만 정답) | 부호검정 p | 예측 바뀜 |', '|---|---|---|---|---|---|']
        for a, b in PAIRS:
            for f in ('finish_type', 'point_winner'):
                fx = [c for c in test if S[a][m][c][0][f] and not S[b][m][c][0][f]]; br = [c for c in test if S[b][m][c][0][f] and not S[a][m][c][0][f]]
                ch = sum(S[a][m][c][1][f] != S[b][m][c][1][f] for c in test)
                res['pairs'][f'{m}/{a} vs {b}/{f}'] = {'improved': fx, 'worsened': br, 'sign_test_p': round(c3.sign_test(len(fx), len(br)), 4), 'changed': ch}
                L.append(f"| {NAME[a]} vs {NAME[b]} | {f} | {len(fx)} {fx} | {len(br)} {br} | {res['pairs'][f'{m}/{a} vs {b}/{f}']['sign_test_p']} | {ch} |")
        L += ['', '학습 수 ↔ 예측 수 (gold = S2 정답 수)', '| 클래스 | 정답 | A 학습/예측 | A-R 학습/예측 | B 학습/예측 |', '|---|---|---|---|---|']
        for f in ALL6:
            t = {s: res['metrics'][f'{m}/{s}']['train_vs_pred'][f] for s in SYS}
            L.append(f"| {f} | {gold.get(f, 0)} | {t['A']['train']}/{t['A']['pred']} | {t['AR']['train']}/{t['AR']['pred']} | {t['B']['train']}/{t['B']['pred']} |")
    with open(HERE / 'results/per_point.csv', 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh); w.writerow(['clip_id', 'gold_finish', 'gold_winner', 'duration_s'] + [f'{s}_{m}_{f}' for m in ('plain', 'constrained') for s in SYS for f in ('finish', 'winner')])
        for c in test:
            w.writerow([c, R[c]['finish_type'], R[c]['point_winner'], round(run.c3.ft and (R[c]['window'][1] - R[c]['window'][0]) / R[c]['source_fps'], 1)] +
                       [S[s][m][c][1][f] for m in ('plain', 'constrained') for s in SYS for f in ('finish_type', 'point_winner')])
    (HERE / 'results/summary.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    (HERE / 'results/report_tables.md').write_text('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
