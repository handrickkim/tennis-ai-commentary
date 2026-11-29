"""졸업논문용 표·그림 생성 (CPU, 기존 결과 파일 읽기 전용).
출처 파일은 모두 기존 실험 폴더의 저장 결과이며 이 스크립트는 그것을 수정하지 않는다.
- VLM: 검증 340 저장 예측 요약(공식 테스트 380·AF 122 미사용)
- 인간 평가 A: 8776 40쌍(평가자 1명, v1 vs v2) — 보고서 수치(아래 SRC 명시)
- 인간 평가 B: 8777 독립 평가 108항목 × 3명(v2 vs v3.1) — 최종 분석 폴더 JSON
색: dataviz 기준 팔레트 슬롯 1–3(밝은 면) + 동률은 중립 회색. Node 미설치로 검증 스크립트 실행 불가 → 기준 문서상 사전 검증된 앞 슬롯만 사용."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import csv, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

X = Path((_WS + '/tennis-commentary/experiments'))
O = Path(__file__).resolve().parent.parent; F = O / 'figures'; T = O / 'tables'
SRC = {
    'vlm_r1': X / 'tennisvl-qlora-20261128/results/eval/tvl_val__summary__base_f42_r1-epoch1_r1-epoch2.json',
    'vlm_bpw': X / 'tennisvl-qlora-20261128/results/eval/tvl_val__summary__balanced_pw-epoch1_balanced_pw-epoch2.json',
    'vlm_s2': X / 'tennisvl-s2clean-20261128/results/eval/tvl_val__summary__s2-epoch1_s2-epoch2.json',
    'vlm_cmp': X / 'tennisvl-val-sensitivity-20261128/results/final_compare.json',
    's2_cmp': X / 'tennisvl-s2clean-20261128/results/compare/val_compare.json',
    'indep_pre': X / 'tennisvl-commentary-indep-eval-final-analysis-20261129/prereg_output/analysis.json',
    'indep_sup': X / 'tennisvl-commentary-indep-eval-final-analysis-20261129/supplementary_results.json',
    'ab40_report': X / 'tennisvl-commentary-final-review-20261128/REPORT.md',
}
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
C1, C2, C3, NEU = '#2a78d6', '#eb6834', '#1baf7a', '#a3a29c'
plt.rcParams.update({'font.family': 'Noto Sans CJK KR', 'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlecolor': INK, 'figure.facecolor': SURF, 'axes.facecolor': SURF,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight'})

def wcsv(name, header, rows):
    with open(T / name, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)

# ---------------- 1. VLM 검증 340 ----------------
m1 = json.loads(SRC['vlm_r1'].read_text())['metrics']; mb = json.loads(SRC['vlm_bpw'].read_text())['metrics']; ms = json.loads(SRC['vlm_s2'].read_text())['metrics']
M = {**{k: v['gold'] for k, v in m1.items()}, **{k: v['gold'] for k, v in mb.items()}, **{k: v['gold'] for k, v in ms.items()}}
order = ['base', 'f42', 'r1/epoch1', 'r1/epoch2', 'balanced_pw/epoch1', 'balanced_pw/epoch2', 's2/epoch1', 's2/epoch2']
label = {'base': 'Qwen3-VL-4B 원본(미학습)', 'f42': 'F42(이전 자체 데이터 QLoRA)', 'r1/epoch1': 'r1 epoch1', 'r1/epoch2': 'r1 epoch2 (최종)',
         'balanced_pw/epoch1': 'balanced_pw epoch1', 'balanced_pw/epoch2': 'balanced_pw epoch2', 's2/epoch1': 'S2 epoch1', 's2/epoch2': 'S2 epoch2 (비교)'}
def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict): return '—'
        d = d.get(k)
    return d if d is not None else '—'
rows = []
for s in order:
    d = M[s]
    rows.append([label[s], g(d, 'server', 'acc'), g(d, 'point_winner', 'acc'), g(d, 'point_winner', 'macro_f1_server_vs_receiver'),
                 g(d, 'end_phase', 'acc'), g(d, 'last_shot', 'acc'), g(d, 'shot_count', 'exact'), g(d, 'shot_count', 'within1'), g(d, 'shot_count', 'mae'),
                 g(d, 'point_winner', 'pred_server_win_rate'), g(d, 'server+winner+end_phase')])
wcsv('T1_vlm_val340_all_systems.csv', ['시스템', '서버 Acc', '득점자 Acc', '득점자 Macro-F1(서버/리시버)', '종료 국면 Acc', '마지막 타구 Acc', '타구 수 정확', '타구 수 ±1', '타구 수 MAE', '예측 서버 득점률', '서버+득점자+국면 모두 정답'], rows)
cmp = json.loads(SRC['vlm_cmp'].read_text()); orig = cmp['original']['340']; pv = cmp['original']['paired_vs_r1e2_340']
rows = []
for s in ('r1/epoch1', 'r1/epoch2', 's2/epoch1', 's2/epoch2'):
    o = orig[s]; p = pv.get(s, {})
    rows.append([label[s], o['acc'], o['macro_f1'], o['server_recall'], o['receiver_recall'], o['pred_server_rate'], o['always_server_acc'], o['double_fault_correct'],
                 o['long5plus']['acc'], (f"{p['new_only_correct']} vs {p['base_only_correct']} (p={p['mcnemar_exact_p']})" if p else '기준'),
                 (f"{p['macro_f1']['diff']:+.4f} {p['macro_f1']['ci95']}" if p else '기준')])
wcsv('T2_point_winner_r1_vs_s2.csv', ['시스템', '득점자 Acc', 'Macro-F1', '서버 득점 Recall', '리시버 득점 Recall', '예측 서버 득점률', '항상 서버 기준 Acc', '더블폴트 정답', '5구+ Acc', 'r1e2 대비 McNemar(이쪽만 정답 vs r1e2만)', 'r1e2 대비 Macro-F1 차이 [95% CI]'], rows)

# Fig1: r1e2 vs S2e2 vs base — 핵심 지표 (그룹 가로 막대)
mets = [('서버', ('server', 'acc')), ('득점자', ('point_winner', 'acc')), ('종료 국면', ('end_phase', 'acc')), ('마지막 타구', ('last_shot', 'acc')), ('타구 수(정확)', ('shot_count', 'exact')), ('타구 수(±1)', ('shot_count', 'within1'))]
sysf = [('base', '원본(미학습)', NEU), ('r1/epoch2', 'r1 epoch2 (최종)', C1), ('s2/epoch2', 'S2 epoch2 (비교)', C2)]
fig, ax = plt.subplots(figsize=(7.2, 4.6)); h = 0.26
for k, (s, lab, c) in enumerate(sysf):
    ys = [i + (k - 1) * h for i in range(len(mets))]; vs = [g(M[s], *p) for _, p in mets]
    ax.barh(ys, vs, height=h - 0.04, color=c, label=lab, edgecolor=SURF, linewidth=1)
    for y, v in zip(ys, vs): ax.text(v + 0.01, y, f'{v:.3f}' + (' (출력 형식 오류)' if s == 'base' and v == 0 else ''), va='center', fontsize=7.2, color=INK2)
yw = 1  # 득점자 행: 항상 서버 기준선(이 행에만 해당)
ax.plot([0.6706, 0.6706], [yw - 0.45, yw + 0.45], color=INK, lw=1.2, ls=(0, (2, 2))); ax.text(0.6706, yw - 0.5, '항상 서버 득점 0.671', fontsize=7, color=INK, ha='center', va='bottom')
ax.set_yticks(range(len(mets))); ax.set_yticklabels([m for m, _ in mets]); ax.invert_yaxis(); ax.set_xlim(0, 1.15); ax.set_xlabel('정확도 (검증 340, 모델 선택에 사용됨)')
ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_title('그림 1. 경기 인식 모델 필드별 정확도 — TennisVL 검증 340', loc='left', fontsize=11, pad=26)
ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, fontsize=8.5)
fig.savefig(F / 'fig1_vlm_field_accuracy.png'); plt.close(fig)

# Fig2: 득점자 — 랠리 길이별 r1e2 vs 항상 서버
L = [('1–2구', 111, .874, .883), ('3–4구', 88, .716, .591), ('5구+', 141, .582, .553)]
fig, ax = plt.subplots(figsize=(6.2, 3.6)); w = 0.36
for k, (nm, c, idx) in enumerate([('r1 epoch2', C1, 2), ('항상 서버 득점(기준선)', NEU, 3)]):
    xs = [i + (k - .5) * w for i in range(3)]; vs = [r[idx] for r in L]
    ax.bar(xs, vs, width=w - 0.04, color=c, label=nm, edgecolor=SURF)
    for x, v in zip(xs, vs): ax.text(x, v + 0.015, f'{v:.3f}', ha='center', fontsize=8, color=INK2)
ax.set_xticks(range(3)); ax.set_xticklabels([f'{r[0]}\n(n={r[1]})' for r in L]); ax.set_ylim(0, 1); ax.set_ylabel('득점자 정확도')
ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8.5, loc='upper right')
ax.set_title('그림 2. 득점자 판단 — 랠리 길이별 (검증 340)', loc='left', fontsize=11)
fig.savefig(F / 'fig2_point_winner_by_length.png'); plt.close(fig)

# ---------------- 2. 인간 평가 ----------------
pre = json.loads(SRC['indep_pre'].read_text()); sup = json.loads(SRC['indep_sup'].read_text())
AB40 = {'n_pairs': 40, 'raters': 1, 'pref_v2': 40, 'pref_v1': 0, 'tie': 0, 'nat_v1': 2.18, 'nat_v2': 3.95, 'nat_diff': 1.78, 'nat_ci': (1.65, 1.90),
        'bc_v1': 2.18, 'bc_v2': 3.93, 'bc_diff': 1.75, 'bc_ci': (1.60, 1.88), 'name_rep': ('77.5%', '0%'), 'awk': ('97.5%', '15%')}
wcsv('T3_human_eval_A_40pairs_v1_vs_v2.csv', ['지표', 'v1', 'v2', '차이(v2−v1) [95% CI]', '비고'], [
    ['선호', AB40['pref_v1'], AB40['pref_v2'], f"동률 {AB40['tie']}", '부호검정 p=1.8e-12'],
    ['자연스러움 평균(1–5)', AB40['nat_v1'], AB40['nat_v2'], f"+{AB40['nat_diff']} {list(AB40['nat_ci'])}", '쌍 부트스트랩'],
    ['중계 적합성 평균(1–5)', AB40['bc_v1'], AB40['bc_v2'], f"+{AB40['bc_diff']} {list(AB40['bc_ci'])}", '자연스러움과 80개 중 79개 동일 점수'],
    ['이름 반복 있음', AB40['name_rep'][0], AB40['name_rep'][1], '', 'McNemar 31:0'],
    ['어색한 표현·반복 있음', AB40['awk'][0], AB40['awk'][1], '', 'McNemar 33:0'],
    ['설계', '평가자 1명 · 40쌍 · 검증 340 중 층화 추출 · VLM 예측 입력', '', '', f"출처 {SRC['ab40_report'].relative_to(X)}"]])
A = sup['all']
wcsv('T4_human_eval_B_indep_108x3_v2_vs_v3_1.csv', ['지표', 'v2', 'v3.1', '차이(v3.1−v2) [95% CI, 항목 부트스트랩]', '비고'], [
    ['자연스러움 평균(1–5) — 주 지표', A['natural_v2'], A['natural_v3_1'], f"{A['natural_diff']} {A['natural_ci95']}", '사전 등록'],
    ['중계 적합성 평균(1–5)', A['broadcast_v2'], A['broadcast_v3_1'], f"{A['broadcast_diff']} {A['broadcast_ci95']}", '자연스러움과 648 중 647 동일 점수'],
    ['선호(응답 324)', A['pref_v2'], A['pref_v3_1'], f"동률 {A['pref_tie']}", '부호검정 p≈8e-12(응답 합산, 사전 등록식)'],
    ['선호 항목 평균 점수(+1=v3.1)', '', '', f"{A['pref_score_item_mean(+1=v3.1,-1=v2)']} {A['pref_score_ci95']}", '보조(군집)'],
    ['오해 소지 표현 있음', A['misleading_rate_v2'], A['misleading_rate_v3_1'], f"{A['misleading_diff(v3_1-v2)']} {A['misleading_diff_ci95']}", f"McNemar p={pre['factual']['misleading_mcnemar']['p']}"],
    ['득점자/서버/타구 수 틀림(응답 수)', f"{A['winner_틀림_v2']}/{A['server_틀림_v2']}/{A['count_틀림_v2']}", f"{A['winner_틀림_v3_1']}/{A['server_틀림_v3_1']}/{A['count_틀림_v3_1']}", '0', 'A/B 판단 324/324 동일'],
    ['Krippendorff α 자연스러움 / 중계', pre['natural']['alpha_interval'], pre['broadcast']['alpha_interval'], '', '기준 ≥ 0.4 미충족'],
    ['Fleiss κ 선호', pre['preference']['fleiss_kappa'], '', '', ''],
    ['사전 등록 판정', pre['verdict'], '', '', '']])
wcsv('T5_indep_per_rater.csv', ['평가자', '자연스러움 v2', 'v3.1', '차이', '95% CI', '선호 v3.1', '선호 v2', '동률', '오해 소지 v2', '오해 소지 v3.1'],
     [[r['label'], r['natural_v2'], r['natural_v3_1'], r['natural_diff'], r['natural_ci95'], r['pref_v3_1'], r['pref_v2'], r['pref_tie'], r['misleading_rate_v2'], r['misleading_rate_v3_1']] for r in sup['by_rater']])
wcsv('T6_indep_by_length.csv', ['그룹', '항목', '자연스러움 v2', 'v3.1', '차이', '95% CI', '선호 v3.1/v2/동률', '오해 소지 v2/v3.1'],
     [[r['label'], r['n_items'], r['natural_v2'], r['natural_v3_1'], r['natural_diff'], r['natural_ci95'], f"{r['pref_v3_1']}/{r['pref_v2']}/{r['pref_tie']}", f"{r['misleading_rate_v2']}/{r['misleading_rate_v3_1']}"] for r in sup['by_length'] + sup['by_stratum']])

# Fig3: 두 평가를 분리한 패널
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.8), sharey=True)
for ax, title, pairs, cs in [(axs[0], '평가 A — 최초 A/B 40쌍\n(평가자 1명, 검증 클립, VLM 예측 입력)', [('v1', AB40['nat_v1']), ('v2', AB40['nat_v2'])], [NEU, C1]),
                             (axs[1], '평가 B — 독립 평가 108항목 × 3명\n(학습 분할, 정답 라벨 입력, 사전 등록)', [('v2', A['natural_v2']), ('v3.1', A['natural_v3_1'])], [C1, C2])]:
    ax.bar([p[0] for p in pairs], [p[1] for p in pairs], color=cs, width=0.55, edgecolor=SURF)
    for i, (_, v) in enumerate(pairs): ax.text(i, v + 0.06, f'{v:.2f}', ha='center', fontsize=9, color=INK)
    ax.set_title(title, fontsize=9.5, loc='left'); ax.set_ylim(1, 5); ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel('자연스러움 평균 (1–5)')
axs[0].set_xlabel(f"차이 v2−v1 = +{AB40['nat_diff']:.2f}  95% CI [{AB40['nat_ci'][0]:.2f}, {AB40['nat_ci'][1]:.2f}]", fontsize=8.5)
axs[1].set_xlabel(f"차이 v3.1−v2 = {A['natural_diff']:.2f}  95% CI [{A['natural_ci95'][0]:.2f}, {A['natural_ci95'][1]:.2f}]", fontsize=8.5)
fig.suptitle('그림 3. 해설 생성기 인간 평가 — 두 평가는 설계·평가자·입력이 달라 직접 비교하지 않는다', x=0.02, ha='left', fontsize=10.5)
fig.tight_layout(); fig.savefig(F / 'fig3_human_eval_A_vs_B_separate.png'); plt.close(fig)

# Fig4: 평가자별 + 전체 자연스러움 차이(점 + CI)
rows4 = [(r['label'], r['natural_diff'], r['natural_ci95']) for r in sup['by_rater']] + [('전체(3명)', A['natural_diff'], A['natural_ci95'])] + [(r['label'], r['natural_diff'], r['natural_ci95']) for r in sup['by_length']]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for i, (nm, d, ci) in enumerate(rows4):
    c = C2 if nm == '전체(3명)' else INK2
    ax.plot(ci, [i, i], color=c, lw=2, solid_capstyle='round'); ax.plot(d, i, 'o', ms=8, color=c, mec=SURF, mew=2)
    ax.text(0.30, i, f'{d:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]', va='center', fontsize=8, color=INK2)
ax.axvline(0, color=INK, lw=1); ax.axhline(3.5, color=GRID, lw=0.8); ax.axhline(2.5, color=GRID, lw=0.8)
ax.set_yticks(range(len(rows4))); ax.set_yticklabels([r[0] for r in rows4]); ax.invert_yaxis(); ax.set_xlim(-1.2, 0.8)
ax.set_xlabel('자연스러움 차이 v3.1 − v2 (항목 부트스트랩 95% CI)'); ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.text(-0.03, len(rows4) - 0.35, '← v2가 높음', fontsize=8, color=INK2, ha='right'); ax.text(0.03, len(rows4) - 0.35, 'v3.1이 높음 →', fontsize=8, color=INK2, ha='left')
ax.set_ylim(len(rows4) - 0.1, -0.6)
ax.set_title('그림 4. 독립 평가 — 평가자별·길이별 자연스러움 차이', loc='left', fontsize=11)
fig.savefig(F / 'fig4_indep_natural_diff_by_rater_length.png'); plt.close(fig)

# Fig5: 선호 100% 누적 막대 (평가자별 + 전체)
P = [(r['label'], r['pref_v2'], r['pref_tie'], r['pref_v3_1']) for r in sup['by_rater']] + [('전체', A['pref_v2'], A['pref_tie'], A['pref_v3_1'])]
fig, ax = plt.subplots(figsize=(6.8, 3.0))
for i, (nm, a, t, b) in enumerate(P):
    n = a + t + b; left = 0
    for v, c, lab in ((a, C1, 'v2 선호'), (t, NEU, '동률'), (b, C2, 'v3.1 선호')):
        ax.barh(i, v / n, left=left, color=c, height=0.62, edgecolor=SURF, linewidth=2, label=lab if i == 0 else None)
        if v / n > 0.07: ax.text(left + v / n / 2, i, f'{v}', ha='center', va='center', fontsize=8, color='white' if c != NEU else INK)
        left += v / n
ax.set_yticks(range(len(P))); ax.set_yticklabels([p[0] for p in P]); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel('응답 비율 (각 평가자 108, 전체 324)')
ax.legend(frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
ax.set_title('그림 5. 독립 평가 선호 — Fleiss κ = 0.003', loc='left', fontsize=11, pad=24)
fig.savefig(F / 'fig5_indep_preference.png'); plt.close(fig)

# Fig6: 최종 시스템 구조도
fig, ax = plt.subplots(figsize=(9.6, 4.4)); ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis('off')
def box(x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec=INK2, lw=1))
    ax.text(x + w / 2, y + h - 2.2, title, ha='center', va='top', fontsize=9, color=INK, weight='bold')
    ax.text(x + w / 2, y + h - 6.4, body, ha='center', va='top', fontsize=7.4, color=INK2, linespacing=1.35)
def arrow(x1, y1, x2, y2): ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.2))
box(1, 24, 17, 19, '① 포인트 영상 클립', '서브 시작 → 포인트 종료\n가변 프레임 추출\n(≤5초 8장 · ≤10초 12장\n · 그 외 16장, 긴 변 640)', '#eef3fb')
box(23, 24, 23, 19, '② 경기 인식 모델', 'Qwen3-VL-4B-Instruct\nNF4 4비트 + QLoRA r1 epoch2\nLoRA r16/α32, LLM 36층\n(시각 인코더 동결)', '#eef3fb')
box(51, 24, 20, 19, '③ 5필드 JSON', 'server · shot_count\nlast_shot · end_phase\npoint_winner\n(위치: 위쪽/아래쪽)', '#f4f4f2')
box(76, 24, 23, 19, '④ 입력 구성', '포/백 예측은 불확실 표시\n(검증 340 백핸드 예측 0)\n이름: 위치 표기 또는\n경기 메타데이터로 매핑', '#f4f4f2')
arrow(18.6, 33.5, 22.5, 33.5); arrow(46.6, 33.5, 50.5, 33.5); arrow(71.6, 33.5, 75.5, 33.5)
box(51, 2, 23, 16, '⑤ 해설 생성기 v2 (규칙)', 'v1 validate: 범위·모순 검사\n36문형 결정적 선택\n문장 재해석 점검 → 실패 시\n안전 문장 · 정보 없으면 hold', '#fdf0ea')
box(79, 2, 20, 16, '⑥ 한국어 해설 1문장', '예: "9구까지 이어진 긴 랠리,\nMedvedev 선수가 끝내\n자신의 서브 포인트를\n지켜냅니다."', '#fdf0ea')
arrow(87.5, 23.5, 70, 18.6); arrow(74.6, 10, 78.5, 10)
ax.text(1, 14, '사용하지 않는 것', fontsize=8.5, color=INK, weight='bold')
ax.text(1, 11.5, '· 해설 LLM 호출 없음(규칙 문장)\n· 종료 원인(아웃·네트·위너) 생성 안 함\n  — 5필드 입력에 없음\n· 점수·경기 상황 생성 안 함', fontsize=7.6, color=INK2, va='top', linespacing=1.4)
ax.set_title('그림 6. 최종 시스템 구조 — r1 epoch2 경기 인식 + 해설 생성기 v2', loc='left', fontsize=11)
fig.savefig(F / 'fig6_system_architecture.png'); plt.close(fig)
print('ok', sorted(p.name for p in F.iterdir()), sorted(p.name for p in T.iterdir()))
