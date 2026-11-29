"""Comparison CSV, error breakdowns, representative cases, case/summary figures (CPU, reads saved results only)."""
import csv, json
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent.parent; FIG = HERE / 'figures'
for fp in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc']: font_manager.fontManager.addfont(fp)
plt.rcParams.update({'font.family': 'Noto Sans CJK KR', 'axes.unicode_minus': False, 'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
M = json.load(open(HERE / 'TEST_METRICS.json')); T = M['test_full_380']; V = M['validation_340_recomputed']; B = M['baseline_always_server']
CV = M['commentary_v2']
P = [json.loads(l) for l in open(HERE / 'TEST_PREDICTIONS.jsonl')]
C = {r['id']: r for r in json.load(open(HERE / 'results/commentary_rows.json'))['test_pos']}
CN = {r['id']: r for r in json.load(open(HERE / 'results/commentary_rows.json'))['test_name']}
F5 = ['server', 'shot_count', 'last_shot', 'end_phase', 'point_winner']

# ---------- comparison CSV ----------
rows = [('서버 식별 정확도', V['server_acc'], T['server_acc']), ('득점자 정확도', V['point_winner_acc'], T['point_winner_acc']),
        ('득점자 Macro-F1 (서버/리시버 득점)', V['point_winner_macro_f1'], T['point_winner_macro_f1']), ('서버 득점 Recall', V['server_win_recall'], T['server_win_recall']),
        ('리시버 득점 Recall', V['receiver_win_recall'], T['receiver_win_recall']), ('타구 수 정확 일치', V['shot_count_exact'], T['shot_count_exact']),
        ('타구 수 ±1', V['shot_count_within1'], T['shot_count_within1']), ('타구 수 MAE', V['shot_count_mae'], T['shot_count_mae']),
        ('마지막 타구 정확도', V['last_shot_acc'], T['last_shot_acc']), ('종료 국면 정확도', V['end_phase_acc'], T['end_phase_acc']),
        ('서버+득점자+국면 모두 정답', V['server+winner+end_phase'], T['server+winner+end_phase']), ('5필드 모두 정답', V['all_5_fields'], T['all_5_fields']),
        ('JSON 파싱 실패율', V['parse_failure_rate'], T['parse_failure_rate']), ('예측 서버 득점률', V['pred_server_win_rate'], T['pred_server_win_rate']),
        ('정답 서버 득점률(데이터 특성)', V['gold_server_win_rate'], T['gold_server_win_rate']),
        ('Always-server 득점자 정확도', B['validation']['always_server_acc'], B['test']['always_server_acc']),
        ('r1 − Always-server 정확도 차이', B['validation']['acc_diff'], B['test']['acc_diff']),
        ('McNemar exact p (vs Always-server)', B['validation']['mcnemar_exact_p'], B['test']['mcnemar_exact_p']),
        ('정확도 차이 95% CI 하한(경기 군집)', B['validation']['acc_diff_ci95_match_cluster_boot'][0], B['test']['acc_diff_ci95_match_cluster_boot'][0]),
        ('정확도 차이 95% CI 상한(경기 군집)', B['validation']['acc_diff_ci95_match_cluster_boot'][1], B['test']['acc_diff_ci95_match_cluster_boot'][1]),
        ('Macro-F1 차이 (vs Always-server)', B['validation']['macro_f1_diff'], B['test']['macro_f1_diff']),
        ('v2 해설 입력 사실 보존(문장=입력)', CV['validation_pos_recomputed']['input_preserved'] / 340, CV['test_pos(배포 설정)']['input_preserved'] / 380),
        ('v2 해설 서술 사실 모두 정답(라벨 대비)', CV['validation_pos_recomputed']['all_stated_facts_correct'], CV['test_pos(배포 설정)']['all_stated_facts_correct']),
        ('v2 해설 득점자 서술 정확(라벨 대비)', CV['validation_pos_recomputed']['fact_winner_vs_label'], CV['test_pos(배포 설정)']['fact_winner_vs_label'])]
with open(HERE / 'VALIDATION_TEST_COMPARISON.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['평가 항목', 'Validation 340개', 'Test 380개', '차이(Test−Validation)'])
    for name, v, t in rows: w.writerow([name, round(v, 4), round(t, 4), round(t - v, 4)])
    w.writerow(['클립 수 / 경기 수', '340 / 17', '380 / 19', '']); w.writerow(['평균 클립 처리 시간(초)', '측정 안 됨(4개 시스템 동시 평가)', M['timing']['per_clip_total_s']['mean'], ''])

# ---------- breakdowns ----------
def tour(m): return m.split('-')[2]
SURF = {'Australian_Open': '하드', 'US_Open': '하드', 'Roland_Garros': '클레이', 'Wimbledon': '잔디'}
bd = {}
for key, fn in (('tournament', lambda p: tour(p['match_id'])), ('surface', lambda p: SURF.get(tour(p['match_id']), '?')), ('gender', lambda p: p['match_id'].split('-')[1]),
                ('rally_length', lambda p: '1–2' if p['gold']['shot_count'] <= 2 else '3–4' if p['gold']['shot_count'] <= 4 else '5+'),
                ('frames', lambda p: str(p['frames'])), ('gold_end_phase', lambda p: p['gold']['end_phase'])):
    g = {}
    for p in P: g.setdefault(fn(p), []).append(p)
    bd[key] = {k: {'n': len(v), 'point_winner_acc': round(sum(x['field_correct']['point_winner'] for x in v) / len(v), 4),
                   'always_server_acc': round(sum(x['gold']['point_winner'] == x['gold']['server'] for x in v) / len(v), 4),
                   'end_phase_acc': round(sum(x['field_correct']['end_phase'] for x in v) / len(v), 4),
                   'shot_exact': round(sum(x['field_correct']['shot_count'] for x in v) / len(v), 4)} for k, v in sorted(g.items())}
role = lambda p, w: '서버' if w == p['gold']['server'] else '리시버'
err = Counter()
for p in P:
    if not p['field_correct']['point_winner']: err[f"{role(p, p['gold']['point_winner'])} 득점 → {role(p, p['pred']['point_winner'])} 득점으로 예측"] += 1
shot_err = Counter(abs(p['pred']['shot_count'] - p['gold']['shot_count']) for p in P)
wins_matches = sum(v['point_winner_acc'] > v['always_server_acc'] for v in M['by_match_test'].values())
ties_matches = sum(v['point_winner_acc'] == v['always_server_acc'] for v in M['by_match_test'].values())
E = {'breakdowns': bd, 'point_winner_error_direction': dict(err), 'shot_count_abs_error_dist': dict(sorted(shot_err.items())),
     'matches_model_better_equal_worse_than_always_server': [wins_matches, ties_matches, len(M['by_match_test']) - wins_matches - ties_matches],
     'commentary_severity_test': CV['test_pos(배포 설정)']['severity']}

# ---------- representative cases ----------
def pick(cond, k):
    out = []; seen = set()
    for p in P:
        if cond(p) and p['match_id'] not in seen: out.append(p); seen.add(p['match_id'])
        if len(out) == k: break
    return out
succ = pick(lambda p: all(p['field_correct'].values()) and p['gold']['shot_count'] >= 5 and role(p, p['gold']['point_winner']) == '리시버', 1) + \
       pick(lambda p: all(p['field_correct'].values()) and p['gold']['end_phase'] == '서브 종료', 1) + \
       pick(lambda p: all(p['field_correct'].values()) and 3 <= p['gold']['shot_count'] <= 4 and role(p, p['gold']['point_winner']) == '서버', 1)
fail = pick(lambda p: role(p, p['gold']['point_winner']) == '리시버' and not p['field_correct']['point_winner'] and p['gold']['shot_count'] >= 5, 1) + \
       pick(lambda p: role(p, p['gold']['point_winner']) == '서버' and not p['field_correct']['point_winner'], 1) + \
       pick(lambda p: p['gold']['end_phase'] == '서브 종료' and p['gold']['shot_count'] == 1 and not p['field_correct']['point_winner'], 1) + \
       pick(lambda p: p['field_correct']['point_winner'] and abs(p['pred']['shot_count'] - p['gold']['shot_count']) >= 3, 1)
LAB = ['성공: 긴 랠리 리시버 득점', '성공: 서브 종료 포인트', '성공: 3–4구 서버 득점', '실패: 긴 랠리 리시버 득점 → 서버 득점', '실패: 서버 득점 → 리시버 득점',
       '실패: 더블폴트형(1구·서브 종료·리시버 득점)', '실패: 득점자는 맞았지만 타구 수 3구 이상 차이']
cases = []
for lab, p in zip(LAB, succ + fail):
    c = C[p['clip_id']]; cn = CN[p['clip_id']]
    cases.append({'label': lab, 'clip_id': p['clip_id'], 'vlm_raw_output': p['raw_output'], 'pred': p['pred'], 'gold': p['gold'],
                  'v2_pos': c['text'], 'v2_name': cn['text'], 'severity_vs_label': c['judge']['severity'], 'input_preserved': c['input_preserved'], 'time_total_s': p['time_total_s']})
E['representative_cases'] = cases; E['case_selection_rule'] = '각 범주에서 TEST_PREDICTIONS 순서상 첫 번째 사례(경기 중복 없이). 결과를 보고 고른 것이 아니라 규칙으로 선택.'
(HERE / 'results/error_analysis.json').write_text(json.dumps(E, ensure_ascii=False, indent=1))

# ---------- case figure ----------
fig, axes = plt.subplots(len(cases), 1, figsize=(15, 2.05 * len(cases) + 1))
fmt = lambda d: f"{d['server']}/{d['shot_count']}/{d['last_shot']}/{d['end_phase']}/{d['point_winner']}"
for ax, c in zip(axes, cases):
    ax.axis('off'); ok = c['label'].startswith('성공')
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc='#eef6ee' if ok else '#fbeeee', ec='#d4d3cd'))
    ax.text(0.01, 0.86, c['label'], transform=ax.transAxes, fontsize=12.5, fontweight='bold', va='top', color='#1d6b1d' if ok else '#a32020')
    ax.text(0.01, 0.62, f"{c['clip_id']}", transform=ax.transAxes, fontsize=9, color='#555', va='top')
    ax.text(0.01, 0.42, f"정답  {fmt(c['gold'])}     VLM  {fmt(c['pred'])}   (서버/타구 수/마지막 타구/종료 국면/득점자)", transform=ax.transAxes, fontsize=10.5, va='top')
    ax.text(0.01, 0.20, f"v2 해설: {c['v2_name']}", transform=ax.transAxes, fontsize=11.5, va='top', color='#0b3d7a')
fig.suptitle('공식 Test 대표 사례 — r1 epoch2 → v2 해설 (규칙으로 선택, 영상 없음)', x=0.01, ha='left', fontsize=15, fontweight='bold')
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(FIG / '05_test_representative_cases.png', dpi=300, bbox_inches='tight', pad_inches=0.3); plt.close(fig)

# ---------- summary card ----------
b = B['test']; tm = M['timing']; cv = CV['test_pos(배포 설정)']
lines = [('공식 Test 380 (19경기, 1회 평가) — r1 epoch2 + v2', 17, 'bold'),
         (f"득점자 정확도 {T['point_winner_acc']:.3f} vs Always-server {b['always_server_acc']:.3f}: +{b['acc_diff'] * 100:.1f}%p, McNemar {b['mcnemar_model_only_correct']}:{b['mcnemar_baseline_only_correct']}, p = {b['mcnemar_exact_p']:.4f}, 경기 군집 95% CI [{b['acc_diff_ci95_match_cluster_boot'][0] * 100:+.1f}, {b['acc_diff_ci95_match_cluster_boot'][1] * 100:+.1f}]%p", 12, None),
         (f"득점자 Macro-F1 {T['point_winner_macro_f1']:.3f} (기준선 {b['always_server_macro_f1']:.3f}) · 서버 득점 Recall {T['server_win_recall']:.3f} · 리시버 득점 Recall {T['receiver_win_recall']:.3f}", 12, None),
         (f"서버 {T['server_acc']:.3f} · 종료 국면 {T['end_phase_acc']:.3f} · 타구 수 정확 {T['shot_count_exact']:.3f} / ±1 {T['shot_count_within1']:.3f} · 마지막 타구 {T['last_shot_acc']:.3f} (백핸드 예측 0) · 5필드 모두 {T['all_5_fields']:.3f}", 12, None),
         (f"Validation 340 대비: 득점자 {V['point_winner_acc']:.3f}→{T['point_winner_acc']:.3f}, Macro-F1 {V['point_winner_macro_f1']:.3f}→{T['point_winner_macro_f1']:.3f}, 국면 {V['end_phase_acc']:.3f}→{T['end_phase_acc']:.3f}", 12, None),
         (f"v2 해설: 입력 사실 보존 {cv['input_preserved']}/380, 서술 사실 모두 정답 {cv['all_stated_facts_correct']:.3f}, 득점자 반대 서술(치명) {cv['severity'].get('critical', 0)}건 — 자연스러움은 이번에 사람 평가하지 않음", 12, None),
         (f"처리 시간: 클립당 평균 {tm['per_clip_total_s']['mean']:.2f}초 (생성 {tm['per_clip_generate_s_mean']:.2f}초), 380클립 추론 {tm['inference_loop_seconds(evaluate.py meta)'] / 60:.1f}분 — 프레임 추출 제외, 실시간 아님", 12, None),
         ('주의: Test 선수 21명 모두 학습에 등장(새 경기 일반화, 새 선수 일반화 아님) · 단일 seed · 정답 서버 득점률 Test 0.624 / Val 0.671', 10.5, None)]
fig, ax = plt.subplots(figsize=(16, 5.2)); ax.axis('off'); y = 0.97
for t, s, wgt in lines:
    ax.text(0, y, t, fontsize=s, fontweight=wgt or 'normal', va='top', color='#a32020' if t.startswith('주의') else '#111'); y -= 0.13 if s > 13 else 0.115
fig.savefig(FIG / '06_key_results_summary.png', dpi=300, bbox_inches='tight', pad_inches=0.3); plt.close(fig)
print(json.dumps({k: E[k] for k in ('point_winner_error_direction', 'shot_count_abs_error_dist', 'matches_model_better_equal_worse_than_always_server')}, ensure_ascii=False))
for k in ('tournament', 'surface', 'gender', 'rally_length', 'frames', 'gold_end_phase'): print(k, bd[k])
for c in cases: print(c['label'], c['clip_id'][:50], c['severity_vs_label'], c['v2_name'])
