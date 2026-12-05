"""발표용 그림(CPU). results/analysis.json → figures/. 있으면 거부."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
E = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(E / 'scripts'))
from prompt_tc import CLASSES  # noqa: E402
OUT = E / 'figures'
if OUT.exists(): sys.exit('figures/ 이미 있음')
R = json.loads((E / 'results/analysis.json').read_text()); OUT.mkdir()
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.edgecolor': '#c3c2b7', 'axes.labelcolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e',
                     'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'axes.spines.top': False, 'axes.spines.right': False, 'text.color': '#0b0b0b'})
SYS = {'M0': ('원본 4B', '#2a78d6'), 'MB': ('B_s42_e2', '#eb6834'), 'TC': ('TC(기술 어댑터)', '#1baf7a'), 'TS': ('TS(라벨 섞음)', '#eda100')}
# 1. Macro-F1 + CI (8 실행)
runs = ['M0|A8', 'MB|A8', 'TC|A8', 'M0|C1', 'MB|C1', 'TC|C1', 'TS|C1', 'TC|B8']
fig, ax = plt.subplots(figsize=(9, 4.4), dpi=160)
for j, k in enumerate(runs):
    s, m = k.split('|'); v = R['runs'][k]['macro_f1']; lo, hi = R['bootstrap']['macro_f1_ci95'][k]
    ax.bar(j, v, width=0.62, color=SYS[s][1], edgecolor='#fcfcfb', linewidth=2, hatch='//' if m == 'B8' else None)
    ax.errorbar(j, v, yerr=[[v - lo], [hi - v]], fmt='none', ecolor='#52514e', elinewidth=1.1, capsize=3)
    ax.text(j, hi + 0.015, f'{v:.2f}', ha='center', va='bottom', fontsize=9)
ax.axhline(R['aux']['Z0']['uniform_random_expected_macro_f1_approx'], color='#898781', ls=':', lw=1); ax.text(-0.45, R['aux']['Z0']['uniform_random_expected_macro_f1_approx'] + 0.01, '무작위 ≈0.17', ha='left', fontsize=8, color='#52514e')
ax.set_xticks(range(len(runs)), [f"{SYS[k.split('|')[0]][0]}\n{k.split('|')[1]}" + ('\n(진단용)' if k.endswith('B8') else '') for k in runs], fontsize=8)
ax.set_ylabel('6종 Macro-F1 (평가 240)'); ax.set_ylim(0, 1); ax.yaxis.grid(True, color='#e1e0d9', lw=0.6); ax.set_axisbelow(True)
ax.set_title('기술 인식 Macro-F1 (막대 = 경기 bootstrap 95% CI, B8 = 타구 시각 미검증 진단용)', fontsize=10.5, loc='left')
fig.tight_layout(); fig.savefig(OUT / 'fig1_macro_f1_all_runs.png'); plt.close(fig)
# 2. 기술별 Recall (C1 입력, 4 비교군)
fig, ax = plt.subplots(figsize=(9, 4), dpi=160); w = 0.2
for j, s in enumerate(('M0', 'MB', 'TC', 'TS')):
    v = [R['runs'][f'{s}|C1']['per_class'][c]['recall'] for c in CLASSES]
    ax.bar([i + (j - 1.5) * w for i in range(6)], v, width=w, color=SYS[s][1], edgecolor='#fcfcfb', linewidth=1.5, label=SYS[s][0])
ax.axhline(0.5, color='#d03b3b', ls='--', lw=1); ax.text(5.6, 0.51, 'S3 기준 0.5(발리·스매시)', ha='right', fontsize=8, color='#d03b3b')
ax.set_xticks(range(6), CLASSES); ax.set_ylim(0, 1.05); ax.set_ylabel('Recall (C1 입력)'); ax.yaxis.grid(True, color='#e1e0d9', lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, ncol=2, loc='upper right'); ax.set_title('기술별 재현율 — 같은 240클립, 같은 C1 입력', fontsize=10.5, loc='left')
fig.tight_layout(); fig.savefig(OUT / 'fig2_recall_by_class_C1.png'); plt.close(fig)
# 3. 혼동행렬(C1, 4 비교군)
cmap = LinearSegmentedColormap.from_list('b', ['#fcfcfb', '#cde2fb', '#86b6ef', '#2a78d6', '#104281'])
fig, axs = plt.subplots(1, 4, figsize=(15, 4.2), dpi=150); cols = CLASSES + ['무효']
for ax, s in zip(axs, ('M0', 'MB', 'TC', 'TS')):
    cm = R['runs'][f'{s}|C1']['confusion_gold_x_pred']; mat = [[cm[g].get(p, 0) for p in cols] for g in CLASSES]
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=40)
    for i in range(6):
        for j in range(7):
            if mat[i][j]: ax.text(j, i, mat[i][j], ha='center', va='center', fontsize=8, color='#ffffff' if mat[i][j] > 22 else '#0b0b0b')
    ax.set_xticks(range(7), cols, fontsize=7, rotation=45); ax.set_yticks(range(6), CLASSES, fontsize=7); ax.spines[:].set_visible(False)
    ax.set_title(f"{SYS[s][0]} · Macro-F1 {R['runs'][f'{s}|C1']['macro_f1']:.2f}", fontsize=9, loc='left')
axs[0].set_ylabel('정답'); fig.supxlabel('예측(무효 = 파싱 실패·6종 밖)', fontsize=9)
fig.tight_layout(); fig.savefig(OUT / 'fig3_confusion_C1.png'); plt.close(fig)
print('figures', [p.name for p in OUT.iterdir()])
