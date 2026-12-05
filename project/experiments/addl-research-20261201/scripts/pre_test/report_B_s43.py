"""B s43 완료 후 보고(CPU, 기존 결과만). 서비스 적합성 자동 갱신(service_fit.json·multi_metric.csv·bootstrap_vs_ref.csv)이 B s43 을 '완료'로 반영한 뒤 실행.
추가 계산: compare_models.py(수정 없음)로 B_s43 체크포인트 vs B_s42 같은 체크포인트(seed 편차 CI). 출력: results/pre_test/B_s43_REPORT.md, b_s43_report.json
추가 seed 필요 여부 판정 기준(B s43 결과를 보기 전 12-02 고정, PRE_TEST_READINESS.md §5):
  (a) |MF1(B_s43_e2) − MF1(B_s42_e2)| > 0.059(= |A'−A|, 공식 임계값) 또는 (b) 두 seed 의 공식 개선 판정이 다르면 → seed 편차가 개선 폭과 같은 수준 → 추가 seed 권고.
  둘 다 아니면 → B 개선의 seed 재현 확인(추가 seed 불필요, 단 2개 seed 라는 한계는 명시)."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import csv, json, subprocess, sys
from pathlib import Path
A = Path(__file__).resolve().parents[2]; SF = A / 'results/service_fit/valB'; OUT = A / 'results/pre_test'; E = A / 'valB/results/eval'
PY = (_WS + '/tennis-vlm-env/bin/python'); TH = 0.0592
sf = json.loads((SF / 'service_fit.json').read_text()); off = {r['model']: r for r in sf['official']['per_model']}
mm = {r['model']: r for r in csv.DictReader(open(SF / 'multi_metric.csv', encoding='utf-8-sig'))}
bs = {(r['model'], r['metric']): r for r in csv.DictReader(open(SF / 'bootstrap_vs_ref.csv', encoding='utf-8-sig'))}
CK = {'B_s43_e1': 'epoch1', 'B_s43_e2': 'epoch2', 'B_s43_@1558': 'step1558'}
miss = [m for m in CK if mm.get(m, {}).get('status') != '완료']
if miss: raise SystemExit(f'B s43 미완료/미반영: {miss} — 서비스 적합성 갱신 후 다시 실행')
# seed 편차: 같은 체크포인트끼리 compare_models (기준 = B_s42 해당 체크포인트)
dev = {}
for ck, f in [('epoch1', 'epoch1'), ('epoch2', 'epoch2'), ('step1558', 'step1558')]:
    name = f'seed_B_{ck}_valB'
    p42, p43 = E / f'tvl_val__B_s42-{f}.jsonl', E / f'tvl_val__B_s43-{f}.jsonl'
    if not (A / f'results/compare_{name}.json').exists():
        subprocess.run([PY, '-I', '-B', str(A / 'scripts/compare_models.py'), name, 's42', f's42={p42}', f's43={p43}'], check=True, capture_output=True)
    v = json.loads((A / f'results/compare_{name}.json').read_text())['metrics']['s43']['vs_ref']; dev[ck] = v
KEYS = [('winner_acc', '득점자 Acc'), ('winner_macro_f1', '득점자 MF1'), ('receiver_win_R', '리시버 R'), ('pred_server_win_rate', '예측 서버 득점률'), ('top_winner_bias', '위치 편향'),
        ('server_acc', '서버'), ('end_phase_acc', '종료 국면'), ('shot_exact', '타구 정확'), ('last_shot_macro_f1', '마지막 타구 MF1'), ('backhand_P', '백핸드 P'), ('backhand_R', '백핸드 R'),
        ('backhand_F1', '백핸드 F1'), ('backhand_flag', '백핸드 판정'), ('all_5_fields', '5필드'), ('commentary_all_facts', '해설 사실'), ('parse_failure_rate', '파싱 실패'), ('service_score', '서비스 점수(탐색)')]
cols = ['A_s42_e2', 'B_s42_e1', 'B_s42_e2', 'B_s42_@1558', 'B_s43_e1', 'B_s43_e2', 'B_s43_@1558', 'D_s42_e1']
L = ['# B s43 결과 보고 (val-B 680, test-B 미사용)', '', '## 1. 체크포인트별 전체 지표', '', '| 지표 | ' + ' | '.join(cols) + ' |', '|---' * (len(cols) + 1) + '|']
L += ['| ' + lab + ' | ' + ' | '.join(str(mm.get(c, {}).get(k, '—')) for c in cols) + ' |' for k, lab in KEYS]
L += ['', '## 2. 기준(A s42 e2) 대비 변화와 95% CI (경기 군집 bootstrap B=4000, seed 0)', '', '| 후보 | MF1 차 [95% CI] (공식) | Acc 차 [CI] | 해설 사실 차 [CI] | 5필드 차 [CI] | 마지막 타구 MF1 차 [CI] |', '|---|---|---|---|---|---|']
for m in ('B_s43_e1', 'B_s43_e2', 'B_s43_@1558', 'B_s42_e2', 'D_s42_e1'):
    o = off.get(m); g = lambda met: (lambda r: f"{float(r['diff']):+.3f} {r['ci95']}" if r else '—')(bs.get((m, met)))
    L.append(f"| {m} | {o['diff_vs_ref']:+.3f} {o['ci95(compare_models)']} | {g('winner_acc')} | {g('commentary_all_facts')} | {g('all_5_fields')} | {g('last_shot_macro_f1')} |" if o else
             f"| {m} | (분석 전용) {g('winner_macro_f1')} | {g('winner_acc')} | {g('commentary_all_facts')} | {g('all_5_fields')} | {g('last_shot_macro_f1')} |")
L += ['', '## 3. B s42 ↔ B s43 seed 편차 (같은 체크포인트, 기준 = s42)', '', '| 체크포인트 | MF1 차(s43−s42) [95% CI] | Acc 차 [CI] | McNemar |', '|---|---|---|---|']
L += [f"| {ck} | {v['macro_f1_diff']:+.3f} {v['macro_f1_diff_ci95']} | {v['acc_diff']:+.3f} {v['acc_diff_ci95']} | {v['mcnemar_this_only:ref_only']} p={v['mcnemar_p']} |" for ck, v in dev.items()]
L += ['', '## 4. 공식 개선 조건 (PROTOCOL §4: MF1 차 > 0.059, CI 하한 > 0, 허용 범위 전부)', '', '| 후보 | MF1 차 | CI 하한 | 허용 범위 | 위반 | 개선 인정 |', '|---|---|---|---|---|---|']
for m in ('B_s43_e1', 'B_s43_e2', 'B_s42_e1', 'B_s42_e2', 'D_s42_e1'):
    o = off[m]; L.append(f"| {m} | {o['diff_vs_ref']:+.3f} | {o['ci95(compare_models)'][0] if o['ci95(compare_models)'] else '—'} | {'통과' if o['tolerance_pass'] else '위반'} | {', '.join(o['tolerance_fail']) or '-'} | {'예' if o['official_improvement'] else '아니오'} |")
d2 = abs(float(mm['B_s43_e2']['winner_macro_f1']) - float(mm['B_s42_e2']['winner_macro_f1'])); same = off['B_s43_e2']['official_improvement'] == off['B_s42_e2']['official_improvement']
need = d2 > TH or not same
L += ['', '## 5. 추가 seed 필요 여부 (사전 고정 기준)', '', f"- |MF1(B_s43_e2) − MF1(B_s42_e2)| = {d2:.3f} (기준 0.059 {'초과' if d2 > TH else '이하'})",
      f"- 공식 개선 판정 일치: {'예' if same else '아니오'} (s42 {off['B_s42_e2']['official_improvement']}, s43 {off['B_s43_e2']['official_improvement']})",
      f"- 판정: **{'추가 seed 권고(별도 승인 필요)' if need else '추가 seed 불필요 — 단, seed 2개라는 한계 명시'}**", '',
      '## 6. 최종 모델 선정 근거 (공식 규칙 그대로)', '', f"- 공식 선정(자동 계산): **{sf['official']['selected']}** — {sf['official']['reason']}{' (잠정: 필수 실험 미완료)' if sf['official']['provisional'] else ''}",
      f"- 미완료 필수 실험: {sf['missing_required'] or '없음'}", '- 서비스 점수·Pareto·상황별 결과는 탐색적이며 선정 근거가 아니다. test-B 는 최종 확정·승인 후 1회만.']
OUT.mkdir(parents=True, exist_ok=True); (OUT / 'B_s43_REPORT.md').write_text('\n'.join(L) + '\n')
(OUT / 'b_s43_report.json').write_text(json.dumps({'seed_dev': dev, 'need_more_seeds': need, 'abs_mf1_diff_e2': d2, 'official': {m: off[m] for m in off if m.startswith('B_')}, 'selected': sf['official']}, ensure_ascii=False, indent=1))
print('\n'.join(L))
