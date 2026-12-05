"""aggregate_scale.py 결과(summary.json)로 그림 생성. usage: plot_scale.py --set valB|val340 → results/scale/<set>/fig_*.png (흰 배경, 200 dpi)
평가 완료된 모델만 그린다(대기·미실행은 그리지 않고 제목 아래에 개수만 표시)."""
import argparse, json, sys
from pathlib import Path
sys.dont_write_bytecode = True
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
A = Path(__file__).resolve().parents[1]; X = A.parent
ap = argparse.ArgumentParser(); ap.add_argument('--set', required=True); a = ap.parse_args(); O = A / 'results/scale' / a.set
S = json.loads((O / 'summary.json').read_text()); rows = S['rows']; done = [r for r in rows if r['eval_status'] == '완료' and 'winner_acc' in r]
for fp in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc']: font_manager.fontManager.addfont(fp)
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.family': 'Noto Sans CJK KR', 'axes.unicode_minus': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
                     'axes.edgecolor': '#b5b4ae', 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})
COL = {'A': '#2a78d6', 'B': '#eb6834', 'C': '#1baf7a', 'D': '#6250d6', 'S2': '#eda100'}; MK = {42: 'o', 43: 's'}
pending = sum(r['eval_status'] != '완료' for r in rows)
note = f'{a.set} · 평가 완료 {len(done)}개 · 대기·미실행 {pending}개(그리지 않음)'
def save(fig, name): fig.text(0.01, 0.005, note, fontsize=8, color=MUTED); fig.savefig(O / name, dpi=200, bbox_inches='tight'); plt.close(fig)
def style(ax, t): ax.set_title(t, loc='left', fontsize=11.5, fontweight='bold'); ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
if not done: raise SystemExit('평가 완료 결과 없음')
ends = [r for r in done if r['selection_candidate']]

# 1 데이터 규모별 Acc·Macro-F1(epoch 끝 체크포인트)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, (k, t) in zip(axs, [('winner_acc', '득점자 정확도'), ('winner_macro_f1', '득점자 Macro-F1')]):
    for r in ends:
        ax.scatter(r['train_n'], r[k], color=COL[r['exp']], marker=MK.get(r['seed'], 'o'), s=60, zorder=3, facecolors='none' if r['checkpoint'] == 'epoch1' else COL[r['exp']])
        ax.annotate(f"{r['model']}", (r['train_n'], r[k]), xytext=(5, 3), textcoords='offset points', fontsize=7.5, color=MUTED)
    if k == 'winner_acc' and done: ax.axhline(done[0]['gold_server_win_rate'], ls='--', color=MUTED, lw=1); ax.text(ax.get_xlim()[0], done[0]['gold_server_win_rate'], ' 항상 서버', va='bottom', fontsize=8, color=MUTED)
    ax.set_xscale('log'); ax.set_xlabel('학습 클립 수(로그)'); style(ax, t)
fig.suptitle('데이터 규모별 득점자 성능 (속 빈 표시 = epoch 1, ○ seed 42 · □ seed 43)', x=.01, ha='left', fontsize=13, fontweight='bold'); fig.tight_layout(); save(fig, 'fig1_scale_acc_f1.png')

# 2 seed 별 변동(같은 실험·체크포인트)
cfg = sorted({(r['exp'], r['checkpoint']) for r in ends}); ks = [('winner_acc', 'Acc'), ('winner_macro_f1', 'Macro-F1'), ('pred_server_win_rate', '서버 예측률')]
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, (k, t) in zip(axs, ks):
    for i, c in enumerate(cfg):
        for r in [r for r in ends if (r['exp'], r['checkpoint']) == c]:
            ax.scatter(i, r[k], color=COL[r['exp']], marker=MK.get(r['seed'], 'o'), s=55, zorder=3)
        v = [r[k] for r in ends if (r['exp'], r['checkpoint']) == c]
        if len(v) > 1: ax.plot([i, i], [min(v), max(v)], color=COL[c[0]], lw=2); ax.text(i + .08, max(v), f'범위 {max(v) - min(v):.3f}', fontsize=7.5, color=MUTED)
    ax.set_xticks(range(len(cfg))); ax.set_xticklabels([f'{e}\n{c}' for e, c in cfg], fontsize=8); style(ax, t)
fig.suptitle('seed별 성능(○ 42 · □ 43) — seed 2개는 변동 범위 추정이 아님', x=.01, ha='left', fontsize=13, fontweight='bold'); fig.tight_layout(); save(fig, 'fig2_seed_variation.png')

# 3 epoch 별 학습 손실과 검증 성능
fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
for r in [r for r in done if r['checkpoint'].startswith('epoch') and r.get('epoch_train_loss')]:
    ep = int(r['checkpoint'][5:]); loss = r['epoch_train_loss'].get(str(ep)) or r['epoch_train_loss'].get(ep)
    if loss is None: continue
    axs[0].scatter(loss, r['winner_macro_f1'], color=COL[r['exp']], marker=MK.get(r['seed'], 'o'), s=55); axs[0].annotate(r['model'], (loss, r['winner_macro_f1']), xytext=(4, 3), textcoords='offset points', fontsize=7.5, color=MUTED)
    axs[1].scatter(loss, r['backhand_P/R/F1'][1], color=COL[r['exp']], marker=MK.get(r['seed'], 'o'), s=55); axs[1].annotate(r['model'], (loss, r['backhand_P/R/F1'][1]), xytext=(4, 3), textcoords='offset points', fontsize=7.5, color=MUTED)
for ax, t in zip(axs, ['득점자 Macro-F1', '백핸드 재현율']): ax.invert_xaxis(); ax.set_xlabel('해당 epoch 평균 학습 손실(오른쪽일수록 낮음)'); style(ax, t)
fig.suptitle('epoch 평균 학습 손실 vs 검증 성능 — 손실 감소 ≠ 성능 향상', x=.01, ha='left', fontsize=13, fontweight='bold'); fig.tight_layout(); save(fig, 'fig3_loss_vs_val.png')

# 4 서버·리시버 혼동행렬
raw = S['metrics_raw']; nm = [r['model'] for r in done]; c = min(4, len(nm)); rr = -(-len(nm) // c)
fig, axs = plt.subplots(rr, c, figsize=(3.3 * c, 3.0 * rr), squeeze=False)
for ax, m in zip(axs.flat, nm):
    cf = raw[m]['winner_confusion']; lab = ['서버 득점', '리시버 득점']; mat = np.array([[cf.get(f'{g}→{p}', 0) for p in lab] for g in lab])
    ax.imshow(mat, cmap='Blues', vmin=0, vmax=mat.max() * 1.15)
    for i in range(2):
        for j in range(2): ax.text(j, i, mat[i, j], ha='center', va='center', fontsize=11, fontweight='bold', color='white' if mat[i, j] > mat.max() * .6 else INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['서버', '리시버'], fontsize=8); ax.set_yticks([0, 1]); ax.set_yticklabels(['서버', '리시버'], fontsize=8); ax.set_title(m, fontsize=9, loc='left'); ax.spines[:].set_visible(False)
for ax in list(axs.flat)[len(nm):]: ax.axis('off')
fig.suptitle('득점자(역할) 혼동행렬 — 행 정답, 열 예측', x=.01, ha='left', fontsize=13, fontweight='bold'); fig.tight_layout(); save(fig, 'fig4_winner_confusion.png')

# 5 포·백 예측 분포와 성능
fig, axs = plt.subplots(1, 2, figsize=(13, max(3.5, .35 * len(done) + 1.5)))
cats = ['서브', '포핸드', '백핸드']; cc = {'서브': '#6250d6', '포핸드': '#eda100', '백핸드': '#e87ba4'}
names = ['정답'] + nm; dists = [raw[nm[0]]['last_shot_gold_dist']] + [raw[m]['last_shot_pred_dist'] for m in nm]; left = np.zeros(len(names))
for ct in cats:
    v = np.array([d.get(ct, 0) for d in dists]); axs[0].barh(range(len(names)), v, left=left, color=cc[ct], edgecolor='white', lw=1.5, label=ct); left += v
axs[0].set_yticks(range(len(names))); axs[0].set_yticklabels(names, fontsize=8); axs[0].invert_yaxis(); axs[0].legend(frameon=False, ncol=3, fontsize=8); style(axs[0], '마지막 타구 예측 분포')
y = np.arange(len(nm)); w = .38
axs[1].barh(y - w / 2, [r['forehand_P/R/F1'][2] for r in done], w, color=cc['포핸드'], label='포핸드 F1'); axs[1].barh(y + w / 2, [r['backhand_P/R/F1'][2] for r in done], w, color=cc['백핸드'], label='백핸드 F1')
axs[1].set_yticks(y); axs[1].set_yticklabels([m + (' (붕괴)' if r['backhand_collapse(<5%)'] else '') for m, r in zip(nm, done)], fontsize=8); axs[1].invert_yaxis(); axs[1].legend(frameon=False, fontsize=8); style(axs[1], '포핸드·백핸드 F1')
fig.tight_layout(); save(fig, 'fig5_forehand_backhand.png')

# 6 optimizer step 기준 비교(중간 체크포인트 포함)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
for ax, (k, t) in zip(axs, [('winner_macro_f1', '득점자 Macro-F1'), ('last_shot_macro_f1', '마지막 타구 Macro-F1')]):
    for e in sorted({r['exp'] for r in done}):
        for s in (42, 43):
            pts = sorted((r['optimizer_step'], r[k], r['checkpoint']) for r in done if r['exp'] == e and r['seed'] == s and r.get('optimizer_step'))
            if pts: ax.plot([p[0] for p in pts], [p[1] for p in pts], '-' + MK[s], color=COL[e], label=f'{e} s{s}', ms=6, lw=1.6)
    ax.set_xlabel('optimizer step'); ax.legend(frameon=False, fontsize=7.5, ncol=2); style(ax, t)
fig.suptitle('같은·비슷한 step 기준 비교(데이터 규모와 학습량 효과는 완전히 분리되지 않음)', x=.01, ha='left', fontsize=12.5, fontweight='bold'); fig.tight_layout(); save(fig, 'fig6_step_matched.png')

# 7 모델별 5항목 성능
ks = [('server_acc', '서버'), ('winner_acc', '득점자'), ('shot_exact', '타구 수(정확)'), ('last_shot_acc', '마지막 타구'), ('end_phase_acc', '종료 국면'), ('all_5_fields', '5항목 전체')]
fig, ax = plt.subplots(figsize=(max(9, 1.1 * len(done) + 3), 4.5)); w = .8 / len(ks); x = np.arange(len(done))
pal = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#6250d6']
for i, (k, t) in enumerate(ks): ax.bar(x + (i - len(ks) / 2 + .5) * w, [r[k] for r in done], w, color=pal[i], label=t, edgecolor='white', lw=.8)
ax.set_xticks(x); ax.set_xticklabels(nm, rotation=30, ha='right', fontsize=8); ax.set_ylim(0, 1.05); ax.legend(frameon=False, ncol=6, fontsize=8, loc='upper center', bbox_to_anchor=(.5, 1.12)); style(ax, '')
fig.suptitle('모델별 다섯 필드 정확도', x=.01, ha='left', fontsize=13, fontweight='bold', y=1.06); fig.tight_layout(); save(fig, 'fig7_five_fields.png')

# 8 학습·추론 시간
runs = {}
for r in done:
    if r.get('train_seconds_total'): runs.setdefault(f"{r['exp']}_s{r['seed']}", r['train_seconds_total'] / 3600)
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
axs[0].bar(list(runs), list(runs.values()), color=[COL[k.split('_')[0]] for k in runs]); [axs[0].text(i, v, f'{v:.1f}h', ha='center', va='bottom', fontsize=8) for i, v in enumerate(runs.values())]; style(axs[0], '학습 시간(실행 전체)')
it = [(r['model'], r.get('infer_seconds_per_clip(approx, 1 run 공유)')) for r in done if r.get('infer_seconds_per_clip(approx, 1 run 공유)')]
axs[1].bar([m for m, _ in it], [v for _, v in it], color='#52514e'); axs[1].tick_params(axis='x', rotation=30, labelsize=7.5); style(axs[1], '추론 시간(초/클립, 같은 실행의 시스템 수로 나눈 근사)')
fig.tight_layout(); save(fig, 'fig8_time.png')
print('figures', sorted(p.name for p in O.glob('fig*.png')))
