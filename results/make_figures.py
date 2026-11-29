"""Regenerate the README figures from the aggregated metrics in results/metrics/ (CPU only).

Usage:  python results/make_figures.py
No model, dataset or GPU is needed; every number is read from results/metrics/.
"""
from __future__ import annotations
import csv, json, textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
MET = HERE / 'metrics'
OUT = HERE / 'figures'
OUT.mkdir(exist_ok=True)

# categorical slots (validated reference palette), fixed per entity
C = {'r1': '#2a78d6', 'S2': '#eb6834', 'balanced_pw': '#1baf7a', 'endfocus': '#6250d6', 'F42': '#eda100',
     'base': '#9a9994', 'baseline': '#52514e', 'v1': '#9a9994', 'v2': '#2a78d6', 'v3.1': '#eb6834',
     'train': '#2a78d6', 'val': '#eb6834'}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white'})


def read_csv(name):
    with open(MET / name, encoding='utf-8-sig') as f:
        return list(csv.reader(f))


def footnote(fig, text, y=0.01, width=190):
    fig.text(0.01, y, textwrap.fill(text, width), ha='left', va='bottom', fontsize=8, color=INK2)


# ---------------------------------------------------------------- fig 3: model comparison
def fig_models():
    t1 = read_csv('vlm_val340_all_systems.csv')[1:]
    row = {r[0]: r for r in t1}
    pick = [('Qwen3-VL-4B (no tuning)', 'base', t1[0]), ('F42 (own-data QLoRA)', 'F42', t1[1]),
            ('balanced_pw ep2', 'balanced_pw', t1[5]), ('S2 ep2', 'S2', t1[7]), ('r1 ep2 (kept)', 'r1', t1[3])]
    always = json.loads((MET / 'vlm_val340_recomputed_stats.json').read_text())['systems']['always_server']
    panels = [('Server identification\naccuracy', 1, None), ('Point-winner\naccuracy', 2, always['pw_acc']),
              ('Point-winner macro-F1\n(server-win vs receiver-win)', 3, always['pw_macro_f1']), ('End-phase\naccuracy', 4, None)]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), sharey=True)
    for ax, (title, col, base) in zip(axes, panels):
        for i, (lab, key, r) in enumerate(pick):
            v = float(r[col]) if r[col] not in ('—', '') else None
            if v is None:
                ax.text(0.02, i, 'n/a', va='center', color=INK2, fontsize=9); continue
            ax.barh(i, v, color=C[key], height=0.62)
            ax.text(v + 0.015, i, f'{v:.3f}', va='center', fontsize=9, color=INK, zorder=5,
                    bbox=dict(fc='white', ec='none', pad=0.6))
        if base is not None:
            ax.axvline(base, color=C['baseline'], ls='--', lw=1.2, zorder=1)
            ax.text(base, len(pick) - 0.25, f'always-server {base:.3f}', fontsize=8, color=INK2, ha='center', va='center', bbox=dict(fc='white', ec='none', pad=1.0))
        ax.set_xlim(0, 1.15); ax.set_title(title); ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axes[0].set_yticks(range(len(pick))); axes[0].set_yticklabels([p[0] for p in pick])
    axes[0].set_ylim(-0.6, len(pick) + 0.05)
    fig.suptitle('Match-fact recognition on the TennisVL validation split (n = 340 clips, 17 matches)', x=0.01, ha='left', fontsize=12, fontweight='bold')
    footnote(fig, 'Validation split was reused for model/setting selection (optimistic).  Official test subset results: see official_test_vs_validation.png.  '
                  'r1 vs always-server accuracy: +4.1 pp, McNemar 42:28, p = 0.12 (not significant); macro-F1 0.632 vs 0.401.  '
                  'Untuned model emitted out-of-schema end-phase strings (0.000).  F42 was not trained on last-shot / shot-count.')
    fig.tight_layout(rect=(0, 0.09, 1, 0.93))
    fig.savefig(OUT / 'model_comparison_val340.png', dpi=150); plt.close(fig)


# ---------------------------------------------------------------- fig 4: r1 vs S2
def fig_r1_s2():
    t2 = read_csv('point_winner_r1_vs_s2.csv')
    r1, s2 = t2[2], t2[4]
    names = ['Accuracy', 'Macro-F1', 'Server-win\nrecall', 'Receiver-win\nrecall', 'Predicted\nserver-win rate', 'Double-fault\nwinner correct']
    def df(x): a, b = x.split('/'); return int(a) / int(b)
    vals = {'r1': [float(r1[1]), float(r1[2]), float(r1[3]), float(r1[4]), float(r1[5]), df(r1[7])],
            'S2': [float(s2[1]), float(s2[2]), float(s2[3]), float(s2[4]), float(s2[5]), df(s2[7])]}
    fig, ax = plt.subplots(figsize=(11, 4.3))
    w = 0.36
    for j, (k, lab) in enumerate([('r1', 'r1 epoch2 (kept)'), ('S2', 'S2 epoch2 (comparison)')]):
        xs = [i + (j - 0.5) * w for i in range(len(names))]
        ax.bar(xs, vals[k], width=w - 0.04, color=C[k], label=lab)
        for x, v, n in zip(xs, vals[k], names):
            ax.text(x, v + 0.015, f'{v:.3f}' if 'Double' not in n else ('0/8' if v == 0 else f'{int(v * 8)}/8'), ha='center', fontsize=8.5, color=INK)
    ax.hlines(0.6706, 3.55, 4.45, colors=C['baseline'], linestyles='--', lw=1.2, label='gold server-win rate (0.671)')
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names); ax.set_ylim(0, 1.05)
    ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True); ax.legend(frameon=False, loc='upper left')
    ax.set_title('Point-winner recognition: r1 vs S2 (TennisVL validation, n = 340; receiver-win n = 112, double faults n = 8)', loc='left')
    ax.annotate('S2 − r1 = +0.161\n95% CI [+0.069, +0.254]', xy=(3.18, 0.585), xytext=(2.45, 0.93), fontsize=8.5, color=INK,
                arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
    footnote(fig, 'Same accuracy (0.712 vs 0.712; McNemar 32:32, p = 1.00).  Macro-F1 difference +0.037, 95% CI [−0.020, +0.094].  '
                  'S2 shifts the error direction (fewer receiver→server errors, more server→receiver errors).  '
                  'r1 was kept as the conservative default, not because it is better overall.')
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(OUT / 'r1_vs_s2_point_winner.png', dpi=150); plt.close(fig)


# ---------------------------------------------------------------- fig 5: training loss
def fig_loss():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={'width_ratios': [2.2, 1]})
    for key, lab in [('r1', 'r1 (natural sampling, 3,113 clips)'), ('s2', 'S2 (cleaned, 2,997 clips)'),
                     ('balanced_pw', 'balanced_pw (winner-balanced sampler)'), ('endfocus', 'endfocus (end-weighted frames)')]:
        rows = read_csv(f'training_loss_tennisvl_{key}.csv')[1:]
        st = [int(r[0]) for r in rows]; ls = [float(r[2]) for r in rows]
        k = 50; sm = [sum(ls[max(0, i - k + 1):i + 1]) / len(ls[max(0, i - k + 1):i + 1]) for i in range(len(ls))]
        col = C['S2' if key == 's2' else key]
        a.plot(st, sm, color=col, lw=2, label=lab)
    a.set_xlabel('optimizer step (1 clip × grad-accum 4)'); a.set_ylabel('training loss (50-step moving average)')
    a.set_title('Qwen3-VL-4B QLoRA on TennisVL (2 epochs, RTX 4070 12 GB)', loc='left')
    a.grid(color=GRID, lw=0.8); a.legend(frameon=False, fontsize=8.5); a.set_ylim(0, None)
    rows = read_csv('training_loss_windows_qwen2b.csv')[1:]
    ep = [int(r[0]) for r in rows]
    b.plot([e for e, r in zip(ep, rows) if r[1]], [float(r[1]) for r in rows if r[1]], 'o-', color=C['train'], lw=2, ms=6, label='train loss')
    b.plot(ep, [float(r[2]) for r in rows], 's-', color=C['val'], lw=2, ms=6, label='validation loss')
    b.set_xlabel('epoch'); b.set_title('Prior work: Qwen3-VL-2B QLoRA\n(Windows, RTX 4060 Laptop 8 GB)', loc='left', fontsize=10)
    b.text(6, 1.4641, ' 1.464', va='center', fontsize=8.5, color=INK); b.text(0, 2.1244, ' 2.124', va='bottom', fontsize=8.5, color=INK)
    b.grid(color=GRID, lw=0.8); b.legend(frameon=False, fontsize=8.5)
    footnote(fig, 'Left: per-step training loss only — validation loss was not logged in the TennisVL runs; selection used task metrics on validation 340.  '
                  'Right: forehand-description task, 12 train / 5 validation clips (different task and data from the final model).')
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(OUT / 'training_loss.png', dpi=150); plt.close(fig)


# ---------------------------------------------------------------- fig 6: commentary generator evaluation
def fig_commentary():
    cmp_ = json.loads((MET / 'bridge_v1_vs_v2_dev_compare.json').read_text())['pos']['original']
    v1, v2 = cmp_['v1'], cmp_['v2']
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 4.3), gridspec_kw={'width_ratios': [1, 1, 1.6]})
    for ax, (title, pairs, ci, note) in zip((a, b), [
        ('Human eval A: v1 vs v2\n40 pairs · 1 rater (researcher) · AI-assisted', [('v1', 2.18), ('v2', 3.95)], '+1.78 [1.65, 1.90]', 'development evaluation'),
        ('Human eval B: v2 vs v3.1 (pre-registered)\n108 items × 3 rater IDs', [('v2', 4.565), ('v3.1', 4.201)], '−0.364 [−0.481, −0.244]', 'Krippendorff α = 0.150 (< 0.4 target)')]):
        for i, (k, v) in enumerate(pairs):
            ax.bar(i, v, color=C[k], width=0.6); ax.text(i, v + 0.06, f'{v:.2f}', ha='center', fontsize=9, color=INK)
        ax.set_xticks([0, 1]); ax.set_xticklabels([p[0] for p in pairs]); ax.set_ylim(1, 5.75); ax.set_yticks([1, 2, 3, 4, 5]); ax.set_ylabel('mean naturalness (1–5)')
        ax.set_title(title, loc='left', fontsize=10); ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.text(0.5, 5.55, f'diff {ci} (95% CI)', ha='center', fontsize=8.5, color=INK); ax.text(0.5, 5.28, note, ha='center', fontsize=8, color=INK2)
    labs = ['Same player named twice\nin one sentence', 'Phrase not supported\nby the input facts', 'End phase stated\ncorrectly', 'All stated facts\ncorrect vs labels']
    vv1 = [v1['name_repeated_in_commentary'] / 340, v1['unsupported_vs_input(점검 규칙 위반 문장 수)'] / 340, v1['fact_phase'][0], v1['all_stated_facts_ok']]
    vv2 = [v2['name_repeated_in_commentary'] / 340, v2['unsupported_vs_input(점검 규칙 위반 문장 수)'] / 340, v2['fact_phase'][0], v2['all_stated_facts_ok']]
    y = range(len(labs))
    c.barh([i + 0.19 for i in y], vv1, height=0.36, color=C['v1'], label='v1 (used in 8771 demo)')
    c.barh([i - 0.19 for i in y], vv2, height=0.36, color=C['v2'], label='v2 (final)')
    for i in y:
        c.text(vv1[i] + 0.01, i + 0.19, f'{vv1[i] * 100:.1f}%', va='center', fontsize=8.5, color=INK)
        c.text(vv2[i] + 0.01, i - 0.19, f'{vv2[i] * 100:.1f}%', va='center', fontsize=8.5, color=INK)
    c.set_yticks(list(y)); c.set_yticklabels(labs); c.invert_yaxis(); c.set_xlim(0, 1.12); c.legend(frameon=False, fontsize=8.5, loc='lower right')
    c.set_title('Automatic development checks\n(input: r1 ep2 predictions on val 340)', loc='left', fontsize=10); c.grid(axis='x', color=GRID, lw=0.8); c.set_axisbelow(True)
    footnote(fig, 'Eval A and B differ in raters, inputs, data split and versions — do not compare their numbers.  Eval B used gold labels of 108 clips from the TennisVL training split as input.  '
                  'Fact preservation (sentence = input facts) was 340/340 for every version; it does not imply the facts are true — point-winner accuracy stays 0.712.')
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(OUT / 'commentary_evaluation.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    fig_models(); fig_r1_s2(); fig_loss(); fig_commentary()
    print('figures written to', OUT)
