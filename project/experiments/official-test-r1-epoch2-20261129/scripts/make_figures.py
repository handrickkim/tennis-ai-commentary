"""Presentation figures from TEST_METRICS.json / TEST_PREDICTIONS.jsonl (CPU). White background, 300 dpi PNG."""
import json
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent.parent; FIG = HERE / 'figures'; FIG.mkdir(exist_ok=True)
for fp in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc']: font_manager.fontManager.addfont(fp)
plt.rcParams.update({'font.family': 'Noto Sans CJK KR', 'axes.unicode_minus': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#bbbbb5'})
VALC, TESTC, BASEC, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#52514e', '#111', '#555', '#e6e5e0'
M = json.load(open(HERE / 'TEST_METRICS.json')); T = M['test_full_380']; V = M['validation_340_recomputed']; B = M['baseline_always_server']
P = [json.loads(l) for l in open(HERE / 'TEST_PREDICTIONS.jsonl')]
save = lambda fig, name: (fig.savefig(FIG / name, dpi=300, bbox_inches='tight', pad_inches=0.3), plt.close(fig))

# 1. validation vs test
keys = [('server_acc', '서버 식별'), ('point_winner_acc', '득점자 정확도'), ('point_winner_macro_f1', '득점자 Macro-F1'), ('server_win_recall', '서버 득점 Recall'),
        ('receiver_win_recall', '리시버 득점 Recall'), ('shot_count_exact', '타구 수 정확'), ('shot_count_within1', '타구 수 ±1'), ('last_shot_acc', '마지막 타구'),
        ('end_phase_acc', '종료 국면'), ('all_5_fields', '5필드 모두 정답')]
fig, ax = plt.subplots(figsize=(15, 5.6)); w = 0.38
for j, (D, lab, col) in enumerate([(V, 'Validation 340 (모델 선택에 사용)', VALC), (T, 'Official Test 380 (1회 평가)', TESTC)]):
    xs = [i + (j - 0.5) * w for i in range(len(keys))]; vals = [D[k] for k, _ in keys]
    ax.bar(xs, vals, w - 0.04, color=col, label=lab)
    for x, v in zip(xs, vals): ax.text(x, v + 0.012, f'{v:.3f}', ha='center', fontsize=8.5, color=INK)
for j, (D, col) in enumerate([(B['validation'], VALC), (B['test'], TESTC)]):
    x0 = 1 + (j - 0.5) * w; ax.hlines(D['always_server_acc'], x0 - w / 2 + 0.02, x0 + w / 2 - 0.02, colors=BASEC, linestyles='--', lw=1.6)
ax.plot([], [], ls='--', color=BASEC, label='Always-server 득점자 정확도 (각 세트)')
ax.set_xticks(range(len(keys))); ax.set_xticklabels([k[1] for k in keys], fontsize=10); ax.set_ylim(0, 1.1); ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='upper right', fontsize=9.5, ncol=3)
ax.set_title('Qwen3-VL-4B QLoRA r1 epoch2 — Validation 340 vs 공식 Test 380', loc='left', fontsize=15, fontweight='bold')
fig.text(0.01, -0.03, f"Test: TennisVL 공식 테스트 19경기 380클립(사전 제외 1경기 20클립), 학습·검증과 클립·경기·영상 해시 중복 0, 선수는 21명 모두 학습에 등장. "
         f"Validation은 모델 선택에 반복 사용됨. 파싱 실패 포함 전체 기준. Always-server Test {B['test']['always_server_acc']:.3f} / Val {B['validation']['always_server_acc']:.3f}.", fontsize=9, color=MUTED, wrap=True)
save(fig, '01_validation_vs_test.png')

# 2. confusion matrices (test)
def cm(ax, conf, labels, title, cmap='Blues'):
    import numpy as np
    mat = np.array([[conf.get(f'{a}→{b}', 0) for b in labels] for a in labels]); ax.imshow(mat, cmap=cmap, vmin=0)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = mat[i, j]; ax.text(j, i, str(v), ha='center', va='center', fontsize=13, color='white' if v > mat.max() * 0.55 else INK, fontweight='bold')
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels); ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel('예측'); ax.set_ylabel('정답'); ax.set_title(title, fontsize=12, fontweight='bold', loc='left')
    other = sum(v for k, v in conf.items() if k.split('→')[1] not in labels and k.split('→')[0] in labels)
    if other: ax.text(0, len(labels) - 0.35, f'형식 밖·누락 예측 {other}건', fontsize=9, color='#b03030')
fig, axs = plt.subplots(1, 4, figsize=(20, 5.2))
cm(axs[0], {k: v for k, v in T['point_winner_confusion_role'].items() if v}, ['서버 득점', '리시버 득점'], f"득점자 (정확도 {T['point_winner_acc']:.3f})")
cm(axs[1], T['server_confusion'], ['위쪽', '아래쪽'], f"서버 (정확도 {T['server_acc']:.3f})")
cm(axs[2], T['end_phase_confusion'], ['서브 종료', '랠리 종료'], f"종료 국면 (정확도 {T['end_phase_acc']:.3f})")
cm(axs[3], T['last_shot_confusion'], ['서브', '포핸드', '백핸드'], f"마지막 타구 (정확도 {T['last_shot_acc']:.3f})")
fig.suptitle('공식 Test 380 혼동행렬 — r1 epoch2', x=0.01, ha='left', fontsize=15, fontweight='bold'); fig.tight_layout()
save(fig, '02_test_confusion_matrices.png')

# 3. class-wise performance (test)
from itertools import chain
def pr(conf, c):
    tp = conf.get(f'{c}→{c}', 0); fn = sum(v for k, v in conf.items() if k.startswith(c + '→') and k != f'{c}→{c}'); fp = sum(v for k, v in conf.items() if k.endswith('→' + c) and k != f'{c}→{c}')
    return (tp / (tp + fp) if tp + fp else 0), (tp / (tp + fn) if tp + fn else 0), tp + fn
groups = [('득점자', T['point_winner_confusion_role'], ['서버 득점', '리시버 득점']), ('종료 국면', T['end_phase_confusion'], ['서브 종료', '랠리 종료']),
          ('마지막 타구', T['last_shot_confusion'], ['서브', '포핸드', '백핸드'])]
labs, prec, rec, ns = [], [], [], []
for g, conf, cls in groups:
    for c in cls: p, r, n = pr(conf, c); labs.append(f'{g}\n{c} (n={n})'); prec.append(p); rec.append(r); ns.append(n)
fig, ax = plt.subplots(figsize=(15, 5.4)); x = range(len(labs))
ax.bar([i - 0.2 for i in x], rec, 0.38, color=TESTC, label='Recall'); ax.bar([i + 0.2 for i in x], prec, 0.38, color='#f4b48f', label='Precision')
for i in x: ax.text(i - 0.2, rec[i] + 0.015, f'{rec[i]:.3f}', ha='center', fontsize=9); ax.text(i + 0.2, prec[i] + 0.015, f'{prec[i]:.3f}', ha='center', fontsize=9)
ax.set_xticks(list(x)); ax.set_xticklabels(labs, fontsize=10); ax.set_ylim(0, 1.12); ax.grid(axis='y', color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False)
ax.set_title('공식 Test 380 클래스별 성능 — r1 epoch2', loc='left', fontsize=15, fontweight='bold')
save(fig, '03_test_classwise_performance.png')

# 4. timing
tot = [p['time_total_s'] for p in P]; tm = M['timing']
fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={'width_ratios': [1.5, 1]})
a.hist(tot, bins=30, color=TESTC, edgecolor='white'); a.axvline(tm['per_clip_total_s']['mean'], color=INK, ls='--', lw=1.2)
a.text(tm['per_clip_total_s']['mean'], a.get_ylim()[1] * 0.92, f"  평균 {tm['per_clip_total_s']['mean']:.2f}초 · 중앙값 {tm['per_clip_total_s']['median']:.2f}초", fontsize=10)
a.set_xlabel('클립당 처리 시간(초) = 프레임 전처리 + GPU 생성'); a.set_ylabel('클립 수'); a.grid(axis='y', color=GRID)
a.set_title(f"클립별 추론 시간 (380클립, 추론 루프 {tm['inference_loop_seconds(evaluate.py meta)']:.0f}초, 모델 적재 포함 {tm['wall_seconds_incl_model_load']:.0f}초)", loc='left', fontsize=12, fontweight='bold')
fr = sorted(tm['by_frames'], key=int); b.bar([f'{f}프레임' for f in fr], [tm['by_frames'][f] for f in fr], color=VALC)
for i, f in enumerate(fr): b.text(i, tm['by_frames'][f] + 0.03, f"{tm['by_frames'][f]:.2f}s\n(n={sum(p['frames'] == int(f) for p in P)})", ha='center', fontsize=9.5)
b.set_title('입력 프레임 수별 평균 시간', loc='left', fontsize=12, fontweight='bold'); b.grid(axis='y', color=GRID); b.set_ylim(0, max(tm['by_frames'].values()) * 1.35)
fig.text(0.01, -0.04, 'RTX 4070 12GB, NF4, 배치 1, greedy(max 64 tokens). 영상 디코딩·프레임 추출·포인트 분할 시간 제외 → 실시간 처리 시간이 아님.', fontsize=9, color=MUTED)
fig.tight_layout(); save(fig, '04_test_inference_time.png')
print('figures ok')
