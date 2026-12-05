"""A' (r1 settings, seed 43) vs r1 (seed 42) vs S2 on validation-340 (CPU, read-only on inputs).
Inputs: results/compare_val340_Aprime.json (compare_models.py), r1/A' steps.jsonl + training_report.json, r1 train.jsonl, prediction jsonl files.
Outputs: results/aprime_analysis/{*.csv, *.json, fig_*.png}."""
import csv, json, sys, collections as C
from pathlib import Path
sys.dont_write_bytecode = True
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
X = Path(__file__).resolve().parents[2]; R = X / 'addl-research-20261201/results'; O = R / 'aprime_analysis'; O.mkdir(parents=True, exist_ok=True)
for fp in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc']: font_manager.fontManager.addfont(fp)
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.family': 'Noto Sans CJK KR', 'axes.unicode_minus': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
                     'axes.edgecolor': '#b5b4ae', 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})
COL = {'r1': '#2a78d6', "A'": '#eb6834', 'S2': '#1baf7a'}
RUNS = {'r1': ('r1e1', 'r1e2'), "A'": ('ap_e1', 'ap_e2'), 'S2': ('s2e1', 's2e2')}
SEED = {'r1': 42, "A'": 43, 'S2': 'S2 설정(seed 42)'}
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
CMP = json.load(open(R / 'compare_val340_Aprime.json')); M = CMP['metrics']

# ---------- 1. per-epoch metric table ----------
def row(k):
    m = M[k]; return {'winner_acc': m['winner_acc'], 'winner_macro_f1': m['winner_macro_f1'], 'server_win_recall': m['server_win_PRF'][1], 'receiver_win_P': m['receiver_win_PRF'][0],
                      'receiver_win_recall': m['receiver_win_PRF'][1], 'receiver_win_F1': m['receiver_win_PRF'][2], 'pred_server_win_rate': m['pred_server_win_rate'],
                      'server_acc': m['server_acc'], 'end_phase_acc': m['end_phase_acc'], 'shot_exact': m['shot_exact'], 'shot_within1': m['shot_within1'],
                      'last_shot_acc': m['last_shot_acc'], 'last_shot_macro_f1': m['last_shot_macro_f1'], 'backhand_recall': m['last_shot_PRF']['백핸드'][1],
                      'backhand_F1': m['last_shot_PRF']['백핸드'][2], 'forehand_F1': m['last_shot_PRF']['포핸드'][2], 'serve_F1': m['last_shot_PRF']['서브'][2],
                      'pred_backhand_n': m['last_shot_pred_dist'].get('백핸드', 0), 'pred_forehand_n': m['last_shot_pred_dist'].get('포핸드', 0), 'pred_serve_n': m['last_shot_pred_dist'].get('서브', 0),
                      'all_5_fields': m['all_5_fields'], 'commentary_all_facts': m['commentary_v2']['all_stated_facts_correct'], 'parse_failure_rate': m['parse_failure_rate']}
T = []
for run, ks in RUNS.items():
    for ep, k in enumerate(ks, 1): T.append({'run': run, 'seed': SEED[run], 'epoch': ep, 'system': k, **row(k)})
keys = list(T[0])
with open(O / 'epoch_metrics_val340.csv', 'w', newline='', encoding='utf-8-sig') as f: w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(T)

# seed difference (A' - r1) and S2 - r1 at the same epoch, plus paired tests from compare files
E1 = json.load(open(R / 'compare_val340_Aprime_e1ref.json'))['metrics']['ap_e1']['vs_ref']
D = []
for ep in (1, 2):
    r1 = next(t for t in T if t['run'] == 'r1' and t['epoch'] == ep)
    for run in ("A'", 'S2'):
        t = next(t for t in T if t['run'] == run and t['epoch'] == ep)
        d = {'comparison': f'{run} - r1', 'epoch': ep, **{m: round(t[m] - r1[m], 4) for m in keys[4:]}}
        D.append(d)
with open(O / 'same_epoch_diff_vs_r1.csv', 'w', newline='', encoding='utf-8-sig') as f: w = csv.DictWriter(f, list(D[0])); w.writeheader(); w.writerows(D)
paired = {'ap_e1_vs_r1e1': E1, 'ap_e2_vs_r1e2': M['ap_e2']['vs_ref'], 's2e2_vs_r1e2': M['s2e2']['vs_ref'], 's2e1_vs_r1e2': M['s2e1']['vs_ref'], 'r1e1_vs_r1e2': M['r1e1']['vs_ref']}

# prediction agreement between systems (winner)
P = {k: {r['id']: (r['pred'] or {}) for r in rd(p)} for k, p in CMP['files'].items()}; G = {r['id']: r['gold'] for r in rd(CMP['files']['r1e2'])}; ids = sorted(G)
sysk = [k for ks in RUNS.values() for k in ks]
AG = {a: {b: sum(P[a][i].get('point_winner') == P[b][i].get('point_winner') for i in ids) for b in sysk} for a in sysk}
LAG = {a: {b: sum(P[a][i].get('last_shot') == P[b][i].get('last_shot') for i in ids) for b in sysk} for a in sysk}
with open(O / 'winner_agreement_matrix.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['system'] + sysk); [w.writerow([a] + [AG[a][b] for b in sysk]) for a in sysk]
# clips correct by both seeds at epoch 2 / by either
ok = lambda k, i: P[k][i].get('point_winner') == G[i]['point_winner']
both = {'r1e2_and_ap_e2_both_correct': sum(ok('r1e2', i) and ok('ap_e2', i) for i in ids), 'either_correct': sum(ok('r1e2', i) or ok('ap_e2', i) for i in ids),
        'both_wrong': sum(not ok('r1e2', i) and not ok('ap_e2', i) for i in ids), 'n': len(ids)}

# ---------- 2. training loss & batch composition ----------
TR = {r['clip_id']: r['target'] for r in rd(X / 'tennisvl-qlora-20261128/data/train.jsonl')}
STEPS = {'r1': rd(X / 'tennisvl-qlora-20261128/runs/r1/steps.jsonl'), "A'": rd(X / 'addl-research-20261201/aprime/runs/aprime_s43/steps.jsonl')}
REP = {'r1': json.load(open(X / 'tennisvl-qlora-20261128/runs/r1/training_report.json')), "A'": json.load(open(X / 'addl-research-20261201/aprime/runs/aprime_s43/training_report.json'))}
assert all(e in TR for s in STEPS.values() for st in s for e in st['examples'])
sw = lambda c: TR[c]['point_winner'] == TR[c]['server']; bh = lambda c: TR[c]['last_shot'] == '백핸드'
LOSS, COMP, LOSSBY = {}, [], []
for run, S in STEPS.items():
    rep = REP[run]
    LOSS[run] = {'epoch_train_loss': [round(e['train_loss'], 5) for e in rep['epochs']], 'training_seconds': rep['training_seconds'],
                 'peak_reserved_GiB': round(rep['training_peak_gpu']['peak_reserved_bytes'] / 2**30, 3), 'watchdog_max_reserved_gib': rep['watchdog_max_reserved_gib'],
                 'optimizer_steps': rep['optimizer_steps'], 'first_step_loss': round(S[0]['loss'], 4),
                 'per_epoch_loss_quartiles': {ep: [round(float(np.mean([s['loss'] for s in S if s['epoch'] == ep][q * len([1 for s in S if s['epoch'] == ep]) // 4:(q + 1) * len([1 for s in S if s['epoch'] == ep]) // 4])), 4) for q in range(4)] for ep in (1, 2)},
                 'last_100_steps_mean_loss': {ep: round(float(np.mean([s['loss'] for s in S if s['epoch'] == ep][-100:])), 4) for ep in (1, 2)}}
    for ep in (1, 2):
        es = [s for s in S if s['epoch'] == ep]
        for K in (50, 100, 200, len(es)):
            ex = [c for s in es[-K:] for c in s['examples']]
            COMP.append({'run': run, 'epoch_checkpoint': ep, 'last_K_steps': K if K != len(es) else f'all({K})', 'examples': len(ex),
                         'server_win_share': round(sum(map(sw, ex)) / len(ex), 4), 'backhand_last_shot_share': round(sum(map(bh, ex)) / len(ex), 4)})
        # step loss grouped by number of backhand / receiver-win examples in the step (4 examples per step)
        for feat, fn in (('n_backhand_in_step', bh), ('n_receiver_win_in_step', lambda c: not sw(c))):
            g = C.defaultdict(list)
            for s in es: g[sum(map(fn, s['examples']))].append(s['loss'])
            for n in sorted(g): LOSSBY.append({'run': run, 'epoch': ep, 'feature': feat, 'count_in_step': n, 'steps': len(g[n]), 'mean_loss': round(float(np.mean(g[n])), 4), 'median_loss': round(float(np.median(g[n])), 4)})
for name, rows in (('training_batch_composition_before_checkpoint.csv', COMP), ('step_loss_by_batch_composition.csv', LOSSBY)):
    with open(O / name, 'w', newline='', encoding='utf-8-sig') as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
with open(O / 'step_loss_r1_vs_aprime.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['step', 'epoch', 'r1_loss', 'aprime_loss', 'r1_grad_norm', 'aprime_grad_norm'])
    for a, b in zip(STEPS['r1'], STEPS["A'"]): w.writerow([a['step'], a['epoch'], round(a['loss'], 5), round(b['loss'], 5), round(a['grad_norm'], 4), round(b['grad_norm'], 4)])

json.dump({'set': 'validation-340', 'n_clips': CMP['n_clips'], 'n_matches': CMP['n_matches'], 'gold_server_win_rate': M['r1e2']['gold_server_win_rate'],
           'gold_last_shot_dist': M['r1e2']['last_shot_gold_dist'], 'per_epoch': T, 'same_epoch_diff_vs_r1': D, 'paired_tests': paired, 'winner_agreement': AG, 'last_shot_agreement': LAG,
           'seed_epoch2_overlap': both, 'training': LOSS, 'batch_composition_before_checkpoint': COMP, 'step_loss_by_composition': LOSSBY,
           'source_files': CMP['files']}, open(O / 'aprime_analysis.json', 'w'), ensure_ascii=False, indent=1)

# ---------- 3. figures ----------
def save(fig, name): fig.savefig(O / name, dpi=200, bbox_inches='tight'); plt.close(fig)
# 3a per-epoch metrics, small multiples
mets = [('winner_acc', '승자 정확도'), ('winner_macro_f1', '승자 Macro-F1'), ('receiver_win_recall', '리시버 득점 재현율'), ('pred_server_win_rate', '서버 득점 예측 비율'),
        ('last_shot_macro_f1', '마지막 샷 Macro-F1'), ('pred_backhand_n', '백핸드 예측 수 (/340)')]
fig, axs = plt.subplots(2, 3, figsize=(13, 7.2))
for ax, (m, lab) in zip(axs.flat, mets):
    for run in RUNS:
        ys = [next(t[m] for t in T if t['run'] == run and t['epoch'] == ep) for ep in (1, 2)]
        ax.plot([1, 2], ys, '-o', color=COL[run], lw=2, ms=8, label=run, zorder=3)

    lo, hi = ax.get_ylim()
    for x in (1, 2):   # spread labels so near-equal values do not overlap (>= 6% of axis height apart)
        pts = sorted(((next(t[m] for t in T if t['run'] == run and t['epoch'] == x), run) for run in RUNS)); pos = []
        for y, run in pts: pos.append(max(y, pos[-1] + .065 * (hi - lo)) if pos else y)
        for (y, run), py in zip(pts, pos): ax.annotate(f'{y:.3f}' if m != 'pred_backhand_n' else f'{y}', (x, y), xytext=(x + (.06 if x == 2 else -.06), py), textcoords='data', ha='left' if x == 2 else 'right', va='center', fontsize=8.5, color=COL[run])
    if m == 'pred_server_win_rate': ax.axhline(M['r1e2']['gold_server_win_rate'], color=MUTED, ls='--', lw=1); ax.text(1.5, M['r1e2']['gold_server_win_rate'] - .004, f"정답 비율 {M['r1e2']['gold_server_win_rate']:.3f}", ha='center', va='top', fontsize=8, color=MUTED)
    if m == 'pred_backhand_n': ax.axhline(M['r1e2']['last_shot_gold_dist'].get('백핸드', 0), color=MUTED, ls='--', lw=1); ax.text(1.85, M['r1e2']['last_shot_gold_dist']['백핸드'] + 5, f"정답 백핸드 {M['r1e2']['last_shot_gold_dist']['백핸드']}", ha='center', fontsize=8, color=MUTED)
    ax.set_xlim(.55, 2.45); ax.set_xticks([1, 2]); ax.set_xticklabels(['epoch 1', 'epoch 2']); ax.set_title(lab, loc='left', fontsize=11.5, fontweight='bold'); ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
fig.legend(*axs[0, 0].get_legend_handles_labels(), frameon=False, fontsize=10.5, loc='upper right', ncol=3, bbox_to_anchor=(1, 1.0))
fig.suptitle("validation-340: r1(seed 42) · A'(seed 43, r1과 동일 설정) · S2 에포크별 성능", x=.01, ha='left', fontsize=14, fontweight='bold')
fig.text(.01, -.01, 'A\'는 seed만 바꾼 r1 반복. S2는 다른 학습 데이터 설정(참고). 같은 340클립, 파싱 실패 0.', fontsize=9, color=MUTED); fig.tight_layout(); save(fig, 'fig_epoch_metrics_val340.png')

# 3b confusion matrices
def cms(kind, labs, glabs, fname, title):
    fig, axs = plt.subplots(2, 3, figsize=(13, 8.2 if kind == 'last' else 7))
    for c, run in enumerate(RUNS):
        for r, k in enumerate(RUNS[run]):
            ax = axs[r, c]
            if kind == 'win':
                role = lambda g, w: '서버 득점' if w == g['server'] else '리시버 득점'
                mat = np.array([[sum(role(G[i], G[i]['point_winner']) == a and role(G[i], P[k][i].get('point_winner')) == b for i in ids) for b in labs] for a in glabs])
            else:
                mat = np.array([[sum(G[i]['last_shot'] == a and P[k][i].get('last_shot') == b for i in ids) for b in labs] for a in glabs])
            ax.imshow(mat, cmap='Blues', vmin=0, vmax=mat.max() * 1.15)
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]): v = mat[i, j]; ax.text(j, i, str(v), ha='center', va='center', fontsize=12, color='white' if v > mat.max() * .6 else INK, fontweight='bold')
            ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, fontsize=9.5); ax.set_yticks(range(len(glabs))); ax.set_yticklabels(glabs, fontsize=9.5)
            ax.set_title(f'{run} epoch {r + 1}', loc='left', fontsize=11.5, fontweight='bold', color=COL[run]); ax.spines[:].set_visible(False)
            if c == 0: ax.set_ylabel('정답')
            if r == 1: ax.set_xlabel('예측')
    fig.suptitle(title, x=.01, ha='left', fontsize=14, fontweight='bold'); fig.tight_layout(); save(fig, fname)
cms('win', ['서버 득점', '리시버 득점'], ['서버 득점', '리시버 득점'], 'fig_confusion_winner.png', '승자(역할 기준) 혼동행렬 — validation-340')
cms('last', ['서브', '포핸드', '백핸드'], ['서브', '포핸드', '백핸드'], 'fig_confusion_last_shot.png', '마지막 샷 혼동행렬 — validation-340')

# 3c last-shot prediction distribution
fig, ax = plt.subplots(figsize=(12, 5))
cats = ['서브', '포핸드', '백핸드']; ccol = {'서브': '#6250d6', '포핸드': '#eda100', '백핸드': '#e87ba4'}
names = ['정답'] + [f'{run} e{ep}' for run in RUNS for ep in (1, 2)]; dists = [M['r1e2']['last_shot_gold_dist']] + [M[k]['last_shot_pred_dist'] for run in RUNS for k in RUNS[run]]
left = np.zeros(len(names))
for cat in cats:
    v = np.array([d.get(cat, 0) for d in dists]); ax.barh(range(len(names)), v, left=left, color=ccol[cat], edgecolor='white', linewidth=2, label=cat, height=.65)
    for y, (l, x) in enumerate(zip(left, v)):
        if x >= 14: ax.text(l + x / 2, y, str(x), ha='center', va='center', fontsize=9, color=INK)
    left += v
ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.invert_yaxis(); ax.set_xlim(0, 340); ax.set_xlabel('클립 수 (/340)')
ax.legend(frameon=False, ncol=3, loc='upper right', bbox_to_anchor=(1, 1.1)); ax.set_title('마지막 샷 예측 분포 — validation-340', loc='left', fontsize=14, fontweight='bold')
ax.grid(axis='x', color=GRID); ax.set_axisbelow(True); fig.tight_layout(); save(fig, 'fig_last_shot_pred_distribution.png')

# 3d training loss curves
fig, ax = plt.subplots(figsize=(12, 4.8)); W = 50
for run, S in STEPS.items():
    l = np.array([s['loss'] for s in S]); rm = np.convolve(l, np.ones(W) / W, mode='valid'); ax.plot(np.arange(W, len(l) + 1), rm, color=COL[run], lw=2, label=f"{run} (seed {SEED[run]})")
    for ep, el in enumerate(LOSS[run]['epoch_train_loss'], 1): ax.text(1558 * (ep - .5) / 2 + (25 if run == 'r1' else -25), .16 - .015 * (run != 'r1'), f'{run} e{ep} 평균 {el:.4f}', ha='center', fontsize=9, color=COL[run])
ax.axvline(779.5, color=MUTED, ls='--', lw=1); ax.text(782, .19, 'epoch 1 → 2', fontsize=9, color=MUTED)
ax.set_ylim(0, .2); ax.set_xlabel('optimizer step'); ax.set_ylabel(f'학습 손실 ({W}-step 이동평균)'); ax.grid(axis='y', color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False, loc='upper right')
ax.set_title("학습 손실 — r1 vs A' (같은 데이터·설정, seed만 다름)", loc='left', fontsize=14, fontweight='bold'); fig.tight_layout(); save(fig, 'fig_training_loss.png')

# 3e loss vs per-class performance (epoch mean train loss vs receiver recall / backhand recall)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, (m, lab) in zip(axs, [('receiver_win_recall', '리시버 득점 재현율'), ('backhand_recall', '백핸드 재현율')]):
    for run in ('r1', "A'"):
        xs = LOSS[run]['epoch_train_loss']; ys = [next(t[m] for t in T if t['run'] == run and t['epoch'] == ep) for ep in (1, 2)]
        ax.plot(xs, ys, '-o', color=COL[run], lw=2, ms=8, label=run)
        for ep, (x, y) in enumerate(zip(xs, ys), 1): ax.annotate(f'e{ep} ({y:.3f})', (x, y), textcoords='offset points', xytext=(6, 6), fontsize=9, color=INK)
    ax.invert_xaxis(); ax.set_xlabel('에포크 평균 학습 손실 (오른쪽일수록 낮음)'); ax.set_title(lab, loc='left', fontsize=12, fontweight='bold'); ax.grid(color=GRID); ax.set_axisbelow(True)
axs[0].legend(frameon=False); fig.suptitle('학습 손실과 클래스별 성능 — 손실은 거의 같지만 성능은 크게 다르다', x=.01, ha='left', fontsize=13.5, fontweight='bold'); fig.tight_layout(); save(fig, 'fig_loss_vs_class_performance.png')
print(json.dumps({'paired': paired, 'both': both, 'loss': LOSS, 'comp': COMP}, ensure_ascii=False, indent=1)[:6000])
for r in LOSSBY: print(r)
