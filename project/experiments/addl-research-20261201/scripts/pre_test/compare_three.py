"""A s42 e2 · B s42 e2 · D s42 e1 val-B 전체 지표 비교표(CPU, 기존 결과만 읽음).
입력: results/compare_svcfit_valB.json(기준 A_s42_e2, compare_models.py), results/compare_top3_vsB_valB.json(기준 B_s42_e2, 같은 스크립트),
      results/service_fit/valB/multi_metric.csv·bootstrap_vs_ref.csv(탐색적), val-B summary(타구 수 MAE).
출력: results/pre_test/THREE_MODEL_COMPARISON.md, three_model_comparison.csv"""
import csv, json
from pathlib import Path
A = Path(__file__).resolve().parents[2]; OUT = A / 'results/pre_test'; OUT.mkdir(parents=True, exist_ok=True)
M = ['A_s42_e2', 'B_s42_e2', 'D_s42_e1']; SUMK = {'A_s42_e2': 'r1/epoch2', 'B_s42_e2': 'B_s42/epoch2', 'D_s42_e1': 'D_s42/epoch1'}
ca = json.loads((A / 'results/compare_svcfit_valB.json').read_text())['metrics']; cb = json.loads((A / 'results/compare_top3_vsB_valB.json').read_text())['metrics']
mm = {r['model']: r for r in csv.DictReader(open(A / 'results/service_fit/valB/multi_metric.csv', encoding='utf-8-sig'))}
bs = [r for r in csv.DictReader(open(A / 'results/service_fit/valB/bootstrap_vs_ref.csv', encoding='utf-8-sig'))]
summ = {}
for f in (A / 'valB/results/eval').glob('tvl_val__summary__*.json'):
    d = json.loads(f.read_text())
    for k, v in d['metrics'].items(): summ.setdefault(k, v['gold'])
f3 = lambda x: '—' if x is None else f'{x:.3f}'
rows = []
def add(name, fn, grp):
    rows.append([grp, name] + [fn(m) for m in M])
add('득점자 Accuracy', lambda m: f3(ca[m]['winner_acc']), '득점자(공식)')
add('득점자 Macro-F1 (공식 주지표)', lambda m: f3(ca[m]['winner_macro_f1']), '득점자(공식)')
add('서버 득점 P / R / F1', lambda m: ' / '.join(f3(x) for x in ca[m]['server_win_PRF']), '득점자(공식)')
add('리시버 득점 P / R / F1', lambda m: ' / '.join(f3(x) for x in ca[m]['receiver_win_PRF']), '득점자(공식)')
add('예측 서버 득점률 (정답 0.656)', lambda m: f3(ca[m]['pred_server_win_rate']), '득점자(공식)')
add('위치 편향(위쪽 득점 예측률−정답)', lambda m: mm[m]['top_winner_bias'], '득점자(탐색)')
add('서버 식별 정확도', lambda m: f3(ca[m]['server_acc']), '기타 필드')
add('종료 국면 정확도', lambda m: f3(ca[m]['end_phase_acc']), '기타 필드')
add('타구 수 정확 / ±1', lambda m: f'{f3(ca[m]["shot_exact"])} / {f3(ca[m]["shot_within1"])}', '기타 필드')
add('타구 수 MAE', lambda m: f3(summ[SUMK[m]]['shot_count']['mae']), '기타 필드')
add('마지막 타구 정확도', lambda m: f3(ca[m]['last_shot_acc']), '마지막 타구')
add('마지막 타구 Macro-F1', lambda m: f3(ca[m]['last_shot_macro_f1']), '마지막 타구')
for c in ('서브', '포핸드', '백핸드'):
    add(f'{c} P / R / F1', lambda m, c=c: ' / '.join(f3(x) for x in ca[m]['last_shot_PRF'][c]), '마지막 타구')
add('예측 분포 서브/포핸드/백핸드 (정답 84/317/279)', lambda m: '/'.join(str(ca[m]['last_shot_pred_dist'].get(c, 0)) for c in ('서브', '포핸드', '백핸드')), '마지막 타구')
add('5필드 모두 정답', lambda m: f3(ca[m]['all_5_fields']), '종합')
add('파싱 실패율', lambda m: f3(ca[m]['parse_failure_rate']), '종합')
add('해설 사실 모두 정답(v2)', lambda m: f3(ca[m]['commentary_v2']['all_stated_facts_correct']), '해설')
add('해설 오류 심각도 critical/major/minor/none', lambda m: '/'.join(str(ca[m]['commentary_v2']['severity'].get(s, 0)) for s in ('critical', 'major', 'minor', 'none')), '해설')
add('서비스 점수(탐색적)', lambda m: mm[m]['service_score'], '탐색')
add('클립당 추론 시간 s / 평가 최대 GiB', lambda m: f"{mm[m]['infer_s_per_clip']} / {mm[m]['eval_peak_GiB']}", '비용')
add('학습 시간 h / 학습 최대 GiB', lambda m: f"{float(mm[m]['train_seconds']) / 3600:.1f} / {mm[m]['train_peak_GiB']}", '비용')
# 쌍 비교(공식 CI 정의 = compare_models: 경기 군집 bootstrap B=4000 seed 0)
pair = []
for m, ref, src in [('B_s42_e2', 'A_s42_e2', ca), ('D_s42_e1', 'A_s42_e2', ca), ('D_s42_e1', 'B_s42_e2', cb)]:
    v = src[m]['vs_ref']; pair.append([f'{m} − {ref}', f"{v['macro_f1_diff']:+.3f}", str(v['macro_f1_diff_ci95']), f"{v['acc_diff']:+.3f}", str(v['acc_diff_ci95']),
                                       f"{v['mcnemar_this_only:ref_only']} p={v['mcnemar_p']}"])
with open(OUT / 'three_model_comparison.csv', 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.writer(f); w.writerow(['구분', '지표'] + M); w.writerows(rows); w.writerow([]); w.writerow(['쌍', 'MF1 차', 'MF1 95% CI', 'Acc 차', 'Acc 95% CI', 'McNemar 단독정답'])
    w.writerows(pair)
L = ['# A s42 e2 · B s42 e2 · D s42 e1 — val-B 680 전체 지표', '',
     '출처: compare_models.py(수정 없음) 결과, 서비스 적합성 분석(탐색적). test-B 미사용. 공식 선정은 PROTOCOL.md §4 만 따른다.', '',
     '| 구분 | 지표 | ' + ' | '.join(M) + ' |', '|---|---|---|---|---|'] + ['| ' + ' | '.join(r) + ' |' for r in rows]
L += ['', '## 쌍 비교 (경기 군집 bootstrap B=4000, seed 0; McNemar = 득점자 정답 여부)', '', '| 쌍 | MF1 차 | 95% CI | Acc 차 | 95% CI | McNemar(이쪽만 정답:기준만 정답) |', '|---|---|---|---|---|---|']
L += ['| ' + ' | '.join(p) + ' |' for p in pair]
L += ['', '참고: val-B 는 선정용 반복 비교이므로 p값·CI 는 참고 수준(PROTOCOL §2). D − B 비교는 공식 개선 판정이 아니라 후보 간 설명용이다.']
(OUT / 'THREE_MODEL_COMPARISON.md').write_text('\n'.join(L) + '\n'); print('\n'.join(L))
