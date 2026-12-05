"""L1(warmup 3% + cosine) vs A(r1, 고정 1e-4) val-B 비교 — 탐색적, 공식 선정 아님(CPU, 읽기 전용).
기준: A_s42(r1, 같은 seed·같은 데이터 순서). seed 변동 참고: A_s43(A', 같은 설정 seed 43). 단일 seed 결과 → 안정성 '입증' 표현 금지.
지표/CI: compare_models.py(수정 없음, 경기 군집 bootstrap B=4000 seed 0) + 추가 계산(포·백 κ, 백핸드 P/R/F1, 위치 편향, 서비스 점수, 체크포인트 변동).
서비스 점수 = service_fit_analysis.py 기본 가중치(해설 사실 25, 득점자 MF1 25, 5항목 20, 마지막 타구 MF1 15, 타구 수 정확 10, 종료 국면 5) — 탐색적.
출력: L1/results/L1_REPORT.md, l1_analysis.json, fig_l1_lr.png  (--dry-run: L1 예측 대신 A' 예측을 넣어 코드 경로만 점검, 출력은 scratch 폴더)"""
import json, math, subprocess, sys
from pathlib import Path
A = Path(__file__).resolve().parents[1]; X = A.parent; L1 = A / 'L1'; EV = A / 'valB/results/eval'; PY = sys.executable
DRY = '--dry-run' in sys.argv
OUT = Path(sys.argv[sys.argv.index('--out') + 1]) if '--out' in sys.argv else L1 / 'results'; OUT.mkdir(parents=True, exist_ok=True)
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
F = {'A_s42_e1': EV / 'tvl_val__r1-epoch1.jsonl', 'A_s42_e2': EV / 'tvl_val__r1-epoch2.jsonl',
     'A_s43_e1': EV / 'tvl_val__aprime_s43-epoch1.jsonl', 'A_s43_e2': EV / 'tvl_val__aprime_s43-epoch2.jsonl'}
LE = L1 / 'valB/results/eval'
F['L1_e1'] = F['A_s43_e1'] if DRY else LE / 'tvl_val__L1_s42-epoch1.jsonl'
F['L1_e2'] = F['A_s43_e2'] if DRY else LE / 'tvl_val__L1_s42-epoch2.jsonl'
for k, p in F.items():
    n = sum(1 for _ in open(p))
    if n != 680: raise SystemExit(f'{k} 예측 {n} != 680 — 분석 안 함')
pre = 'DRYRUN_' if DRY else ''
cmp = {}
for name, ref, systems in [(f'{pre}L1_vs_A_valB', 'A_s42_e2', list(F)), (f'{pre}L1e1_vs_Ae1_valB', 'A_s42_e1', ['A_s42_e1', 'L1_e1'])]:
    subprocess.run([PY, '-I', '-B', str(A / 'scripts/compare_models.py'), name, ref] + [f'{k}={F[k]}' for k in systems], check=True, capture_output=True)
    cmp[name] = json.loads((A / f'results/compare_{name}.json').read_text())['metrics']
M = cmp[f'{pre}L1_vs_A_valB']
P = {k: {r['id']: r for r in rd(p)} for k, p in F.items()}; ids = sorted(P['A_s42_e2']); G = {i: P['A_s42_e2'][i]['gold'] for i in ids}
pred = lambda k, i: (P[k][i]['pred'] or {})


def kappa(k):   # 정답·예측 모두 포/백인 클립(QUALITY_REPORT 정의)
    pr = [(G[i]['last_shot'], pred(k, i).get('last_shot')) for i in ids if G[i]['last_shot'] in ('포핸드', '백핸드') and pred(k, i).get('last_shot') in ('포핸드', '백핸드')]
    n = len(pr)
    if not n: return None, 0
    po = sum(a == b for a, b in pr) / n; pe = sum((sum(a == c for a, _ in pr) / n) * (sum(b == c for _, b in pr) / n) for c in ('포핸드', '백핸드'))
    return (round((po - pe) / (1 - pe), 3) if pe < 1 else 0.0), n


W = {'commentary_all_facts': 25, 'winner_macro_f1': 25, 'all_5_fields': 20, 'last_shot_macro_f1': 15, 'shot_exact': 10, 'end_phase_acc': 5}
T = {}
for k in F:
    m = M[k]; kp, kn = kappa(k); bh = m['last_shot_PRF']['백핸드']
    v = {'winner_macro_f1': m['winner_macro_f1'], 'winner_acc': m['winner_acc'], 'receiver_R': m['receiver_win_PRF'][1], 'pred_server_win_rate': m['pred_server_win_rate'],
         'server_win_bias': round(m['pred_server_win_rate'] - m['gold_server_win_rate'], 4),
         'top_winner_bias': round(sum(pred(k, i).get('point_winner') == '위쪽' for i in ids) / len(ids) - sum(G[i]['point_winner'] == '위쪽' for i in ids) / len(ids), 4),
         'server_acc': m['server_acc'], 'backhand_P': bh[0], 'backhand_R': bh[1], 'backhand_F1': bh[2], 'backhand_pred_n': m['last_shot_pred_dist'].get('백핸드', 0),
         'fh_bh_kappa': kp, 'kappa_n': kn, 'last_shot_macro_f1': m['last_shot_macro_f1'], 'all_5_fields': m['all_5_fields'],
         'commentary_all_facts': m['commentary_v2']['all_stated_facts_correct'], 'shot_exact': m['shot_exact'], 'end_phase_acc': m['end_phase_acc']}
    v['service_score'] = round(100 * sum(w * v[kk] for kk, w in W.items()) / sum(W.values()), 2); T[k] = v
# 검산: A_s42_e2 서비스 점수·κ 가 기존 산출과 같은지
import csv
mm = {r['model']: r for r in csv.DictReader(open(A / 'results/service_fit/valB/multi_metric.csv', encoding='utf-8-sig'))}
chk = {'A_s42_e2_service_score_vs_multi_metric': [T['A_s42_e2']['service_score'], float(mm['A_s42_e2']['service_score'])]}
assert abs(chk['A_s42_e2_service_score_vs_multi_metric'][0] - chk['A_s42_e2_service_score_vs_multi_metric'][1]) < 0.05, chk
KEYS = list(T['A_s42_e2'])
var = {run: {kk: (round(T[f'{run}_e2'][kk] - T[f'{run}_e1'][kk], 4) if isinstance(T[f'{run}_e2'][kk], (int, float)) and isinstance(T[f'{run}_e1'][kk], (int, float)) else None) for kk in KEYS}
       for run in ('A_s42', 'A_s43', 'L1')}
vs = {k: M[k]['vs_ref'] for k in ('L1_e2', 'A_s43_e2', 'A_s43_e1', 'A_s42_e1', 'L1_e1')}
vs['L1_e1_vs_A_s42_e1'] = cmp[f'{pre}L1e1_vs_Ae1_valB']['L1_e1']['vs_ref']
# 학습 기록: 학습률·데이터 순서·첫 step 손실
tr = {}
if not DRY:
    run = L1 / 'runs/L1_s42'; lr = rd(run / 'lr_log.jsonl'); st = rd(run / 'steps.jsonl'); r1 = rd(X / 'tennisvl-qlora-20261128/runs/r1/steps.jsonl')
    tr = {'updates': len(lr), 'lr_first5': [x['lr'] for x in lr[:5]], 'lr_peak': max(x['lr'] for x in lr), 'lr_at_epoch1_end': lr[778]['lr'], 'lr_last': lr[-1]['lr'],
          'order_equal_r1': [c for s in st for c in s['examples']] == [c for s in r1 for c in s['examples']],
          'step1_loss': [st[0]['loss'], r1[0]['loss']], 'mean_loss_epoch': {e: [round(sum(s['loss'] for s in x if s['epoch'] == e) / sum(1 for s in x if s['epoch'] == e), 4) for x in (st, r1)] for e in (1, 2)},
          'peak_reserved_gib': max(s['peak_reserved_gib'] for s in st)}
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
        ax[0].plot([x['update'] for x in lr], [x['lr'] for x in lr], lw=1.5, label='L1 (warmup+cosine)'); ax[0].axhline(1e-4, ls='--', c='gray', lw=1, label='A (고정 1e-4)')
        ax[0].set_xlabel('update'); ax[0].set_ylabel('lr'); ax[0].legend(fontsize=8)
        sm = lambda s: [sum(v['loss'] for v in s[max(0, j - 49):j + 1]) / len(s[max(0, j - 49):j + 1]) for j in range(len(s))]
        ax[1].plot(sm(r1), lw=1, label='A s42'); ax[1].plot(sm(st), lw=1, label='L1'); ax[1].set_xlabel('update'); ax[1].set_ylabel('loss (50-step 평균)'); ax[1].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(OUT / 'fig_l1_lr.png', dpi=150)
    except Exception as e: tr['plot_error'] = str(e)
f3 = lambda x: '—' if x is None else (f'{x:.3f}' if isinstance(x, float) else str(x))
LAB = [('winner_macro_f1', '득점자 MF1'), ('receiver_R', '리시버 Recall'), ('backhand_P', '백핸드 P'), ('backhand_R', '백핸드 R'), ('backhand_F1', '백핸드 F1'), ('backhand_pred_n', '백핸드 예측 수(정답 279)'),
       ('fh_bh_kappa', '포·백 κ'), ('pred_server_win_rate', '예측 서버득점률(정답 0.656)'), ('server_win_bias', '서버 편향'), ('top_winner_bias', '위치 편향(위쪽)'), ('server_acc', '서버 식별'),
       ('last_shot_macro_f1', '마지막 타구 MF1'), ('all_5_fields', '5항목 전체'), ('commentary_all_facts', '해설 사실'), ('service_score', '서비스 점수(탐색)')]
cols = ['A_s42_e1', 'A_s42_e2', 'L1_e1', 'L1_e2', 'A_s43_e1', 'A_s43_e2']
L = [f"# {'[DRY-RUN: L1 자리에 A′ 예측 — 코드 점검용, 결과 아님] ' if DRY else ''}L1 학습률 스케줄 탐색 실험 — val-B 680", '',
     '- **탐색적 개선 실험. 공식 선정 후보 아님**(PROTOCOL.md 불변). test-B 미사용.',
     '- 변경 변수 하나: 학습률 스케줄(warmup 3% = 47 update + cosine → 0, 최대 1e-4). 데이터 A 3,113·seed 42·2 epoch·나머지 설정 = A(r1).',
     '- **seed 1개 결과다. 학습 안정성 개선이 입증됐다고 해석하지 않는다.** seed 변동 참고값: A_s43 − A_s42.', '',
     '## 1. 지표', '', '| 지표 | ' + ' | '.join(cols) + ' |', '|---' * (len(cols) + 1) + '|']
L += [f'| {lab} | ' + ' | '.join(f3(T[c][k]) for c in cols) + ' |' for k, lab in LAB]
L += ['', '## 2. 기준 대비 차이 (compare_models: 득점자 MF1·Acc, 경기 군집 bootstrap 95% CI, McNemar)', '', '| 비교 | MF1 차 [CI] | Acc 차 [CI] | McNemar |', '|---|---|---|---|']
for lab, v in [('L1_e2 − A_s42_e2', vs['L1_e2']), ('L1_e1 − A_s42_e1', vs['L1_e1_vs_A_s42_e1']), ('(참고 seed 변동) A_s43_e2 − A_s42_e2', vs['A_s43_e2'])]:
    L.append(f"| {lab} | {v['macro_f1_diff']:+.3f} {v['macro_f1_diff_ci95']} | {v['acc_diff']:+.3f} {v['acc_diff_ci95']} | {v['mcnemar_this_only:ref_only']} p={v['mcnemar_p']} |")
L += ['', '## 3. 체크포인트별 변동 (e2 − e1, 같은 학습 안)', '', '| 지표 | A_s42 | A_s43 | L1 |', '|---|---|---|---|']
L += [f'| {lab} | ' + ' | '.join(f3(var[r][k]) for r in ('A_s42', 'A_s43', 'L1')) + ' |' for k, lab in LAB]
if tr:
    L += ['', '## 4. 학습 기록', '', f"- update {tr['updates']}, 실제 lr: 처음 {tr['lr_first5']}, 최대 {tr['lr_peak']:.2e}, epoch1 끝 {tr['lr_at_epoch1_end']:.2e}, 마지막 {tr['lr_last']:.2e} (`runs/L1_s42/lr_log.jsonl`, `fig_l1_lr.png`)",
          f"- 데이터 순서 r1 과 동일: {tr['order_equal_r1']}; 첫 update 손실 L1 {tr['step1_loss'][0]:.4f} vs r1 {tr['step1_loss'][1]:.4f}(갱신 전이라 같아야 함)",
          f"- epoch 평균 손실 [L1, r1]: {tr['mean_loss_epoch']}; 최대 예약 {tr['peak_reserved_gib']} GiB"]
L += ['', '## 해석 제한', '- 같은 학습 안 e1↔e2 변동이 줄었더라도 seed 1개·체크포인트 2개라 "안정화"로 일반화하지 않는다. cosine 은 epoch 2 끝에서 lr→0 이라 e2 는 구조적으로 덜 움직인다(비교 시 감안).',
      '- 차이가 seed 변동(A_s43 − A_s42) 이하이면 판단 보류. L2(고정 5e-5)는 이 결과를 본 뒤 별도 승인.']
(OUT / 'L1_REPORT.md').write_text('\n'.join(L) + '\n')
(OUT / 'l1_analysis.json').write_text(json.dumps({'dry_run': DRY, 'table': T, 'vs_ref': vs, 'ckpt_variation_e2_minus_e1': var, 'train': tr, 'checks': chk}, ensure_ascii=False, indent=1))
print('\n'.join(L))
