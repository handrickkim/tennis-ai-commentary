"""CPU 전용. 8791 기술 라벨 검수 결과 집계(읽기 전용). 원본 판정표·검수 항목은 수정하지 않는다.
- 사전 정의(LABEL_DEFINITIONS_1205.md §4): 라벨 정밀도 = 일치/(일치+불일치), 판단불가는 분모 제외. 0.8 미만 기술은 제외 또는 병합.
  타구 시각 '틀림' > 20% 이면 B 방식 재검토.
- ② 단계(label_agree·hit_time_ok·hitter_ok)가 비어 있으면 사전 정의 값은 '미산출'로 두고,
  대체 지표(블라인드 '보이는 기술' = 메타 라벨 비율)를 별도 이름으로 보고한다. 경계 규칙(드롭 발리 등)은 적용하지 않은 엄격 비교다.
usage: tennis-vlm-env/bin/python -I -B aggregate_audit.py → audit_result_1205/ (있으면 거부)"""
import csv, hashlib, io, json, math, re, sys
from collections import Counter, defaultdict
from pathlib import Path
H = Path(__file__).resolve().parent; A = H.parent; X = A.parent; OUT = H / 'audit_result_1205'
if OUT.exists(): sys.exit('audit_result_1205/ 이미 있음 — 덮어쓰지 않음')
SHEET = H / 'review_data/label_review.csv'
raw = SHEET.read_bytes(); sheet_sha = hashlib.sha256(raw).hexdigest()
rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline='')))
items = {it['item']: it for it in json.loads((H / 'audit/audit_items.json').read_text())['items']}
key = json.loads((H / 'audit/strip_key.json').read_text())
KO = {'serve': '서브', 'ground': '그라운드', 'slice': '슬라이스', 'volley': '발리', 'smash': '스매시', 'drop': '드롭샷', 'lob': '로브'}
T7 = list(KO.values()); M = {'A8': 'A8', 'B8_oracle': 'B8', 'C1_tail': 'C1'}
def wilson(k, n, z=1.96):
    if n == 0: return (None, None)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))
def sign_p(b, w):   # 양측 정확 부호 검정
    n = b + w
    if n == 0: return 1.0
    k = min(b, w); return round(min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n), 4)
S = {'sheet_sha256': sheet_sha, 'n_rows': len(rows)}
# ---- 1. 저장 상태
F = ['seen_technique', 'label_agree', 'corrected_technique', 'hit_time_ok', 'hitter_ok', 'strip_X', 'strip_Y', 'strip_Z', 'memo', 'saved_at']
S['filled'] = {f: sum(bool(r[f].strip()) for r in rows) for f in F}
S['items_match_audit'] = sorted(r['item'] for r in rows) == sorted(items)
S['missing_cells'] = [{'item': r['item'], 'field': f} for r in rows for f in ('seen_technique', 'strip_X', 'strip_Y', 'strip_Z') if not r[f].strip()]
S['step2_complete'] = sum(bool(r['label_agree'] and r['hit_time_ok'] and r['hitter_ok']) for r in rows)
log = [json.loads(l) for l in (H / 'review_data/save_log.jsonl').read_text().splitlines()]
ts = sorted(r['saved_at'] for r in rows if r['saved_at']); S['review_window'] = [ts[0], ts[-1]]
# ---- 2·3. 메타 라벨 대 블라인드 판정
D = []
for r in rows:
    it = items[r['item']]; meta = KO[it['tech']]; seen = r['seen_technique']
    D.append({'item': r['item'], 'match': it['match'], 'meta': meta, 'seen': seen, 'side': it['hitter_side'], 'type': it['type'], 'wing': it['wing'],
              'scores': {M[key[r['item']][L]]: (int(r['strip_' + L]) if r['strip_' + L] else None) for L in 'XYZ'}, 'memo': r['memo'],
              'cap012': {M[key[r['item']][L]]: it['strip_metrics'][L]['last_012'] for L in 'XYZ'}})
judg = [d for d in D if d['seen'] != '판단불가']
S['seen_unjudgeable'] = len(D) - len(judg)
agree = sum(d['seen'] == d['meta'] for d in judg)
S['blind_agreement_overall'] = {'agree': agree, 'n': len(judg), 'rate': round(agree / len(judg), 3), 'wilson95': wilson(agree, len(judg))}
per = {}
for t in T7:
    g = [d for d in judg if d['meta'] == t]; k = sum(d['seen'] == t for d in g)
    pr = [d for d in judg if d['seen'] == t]; kp = sum(d['meta'] == t for d in pr)
    per[t] = {'n_meta': len(g), 'agree': k, 'label_precision_proxy': round(k / len(g), 3) if g else None, 'wilson95': wilson(k, len(g)),
              'n_seen': len(pr), 'seen_also_meta': kp, 'passes_0_8_point': (k / len(g) >= 0.8) if g else None,
              'unjudgeable': sum(d['meta'] == t and d['seen'] == '판단불가' for d in D)}
S['per_technique'] = per
CM = {t: Counter(d['seen'] for d in D if d['meta'] == t) for t in T7}
S['confusion_meta_x_seen'] = {t: {s: CM[t][s] for s in T7 + ['판단불가']} for t in T7}
# 근거: 희소 기술 + 대조(서브·그라운드) 분리
rare = [d for d in judg if d['meta'] not in ('서브', '그라운드')]
S['agreement_rare5'] = {'agree': sum(d['seen'] == d['meta'] for d in rare), 'n': len(rare)}
S['agreement_by_side'] = {s: {'agree': sum(d['seen'] == d['meta'] for d in judg if d['side'] == s), 'n': sum(d['side'] == s for d in judg)} for s in ('위쪽', '아래쪽')}
# ---- 4. 타구 시각·타구자
def yn(f):
    c = Counter(r[f] for r in rows); n = c['맞음'] + c['틀림']
    return {'맞음': c['맞음'], '틀림': c['틀림'], '판단불가': c['판단불가'], '빈칸': c[''], 'rate_wrong': round(c['틀림'] / n, 3) if n else None}
S['hit_time'] = yn('hit_time_ok'); S['hitter'] = yn('hitter_ok')
S['label_agree_field'] = dict(Counter(r['label_agree'] for r in rows))
# ---- 5. 식별 가능성(방식 공개)
S['strip_key_method_counts'] = {L: dict(Counter(M[key[i][L]] for i in key)) for L in 'XYZ'}
def idstat(ds, m):
    v = [d['scores'][m] for d in ds if d['scores'][m] is not None]; c = Counter(v)
    return {'n': len(v), 'mean': round(sum(v) / len(v), 3) if v else None, 'p2': round(c[2] / len(v), 3) if v else None,
            'p1': round(c[1] / len(v), 3) if v else None, 'p0': round(c[0] / len(v), 3) if v else None}
S['ident_overall'] = {m: idstat(D, m) for m in ('A8', 'C1', 'B8')}
S['ident_by_tech'] = {t: {m: idstat([d for d in D if d['meta'] == t], m) for m in ('A8', 'C1', 'B8')} for t in T7}
S['ident_by_side'] = {s: {m: idstat([d for d in D if d['side'] == s], m) for m in ('A8', 'C1', 'B8')} for s in ('위쪽', '아래쪽')}
S['ident_by_capture'] = {m: {str(cap): idstat([d for d in D if d['cap012'][m] == cap], m) for cap in (True, False)} for m in ('A8', 'C1')}
pair = {}
for a, b in (('C1', 'A8'), ('B8', 'C1'), ('B8', 'A8')):
    v = [(d['scores'][a], d['scores'][b]) for d in D if d['scores'][a] is not None and d['scores'][b] is not None]
    w = sum(x > y for x, y in v); l = sum(x < y for x, y in v)
    pair[f'{a}_vs_{b}'] = {'n': len(v), f'{a}_higher': w, f'{b}_higher': l, 'tie': len(v) - w - l, 'sign_test_p': sign_p(w, l)}
S['ident_paired'] = pair
S['any_method_score2'] = sum(any(v == 2 for v in d['scores'].values()) for d in D)
S['all_methods_score0'] = sum(all(v == 0 for v in d['scores'].values() if v is not None) for d in D)
# ---- 6. 유효 학습 데이터(실험 학습 경기 125, 마지막 타구)
sp = json.loads((H / 'experiment_split.json').read_text()); TRM, EVM = set(sp['train_matches']), set(sp['eval_matches'])
MAN = json.loads((A / 'pool/data/frame_manifest.json').read_text())['clips']
BT = {json.loads(l)['clip_id'] for l in (A / 'B/data/train.jsonl').read_text().splitlines()}
mid = lambda k: re.sub(r'_\d+_\d+$', '', k)
def tech(s): return 'serve' if s['type'] in ('first serve', 'second serve') else s['technique']
tr_all, tr_cap, ev_avail = Counter(), Counter(), Counter(); per_m = Counter()
for line in open(X / 'tennisvl-integration-20261127/meta/rallies_train.jsonl'):
    r = json.loads(line); k = Path(r['video']).stem
    if k not in MAN or not r['meta']['rally']: continue
    t = KO.get(tech(r['meta']['rally'][-1]))
    if t is None: continue
    if mid(k) in TRM:
        tr_all[t] += 1
        if per_m[(mid(k), t)] < 5: per_m[(mid(k), t)] += 1; tr_cap[t] += 1
    elif mid(k) in EVM and k not in BT: ev_avail[t] += 1
eff = {}
for t in T7:
    p = per[t]['label_precision_proxy']; lo = per[t]['wilson95'][0]; n_use = min(150, tr_cap[t])
    eff[t] = {'train_last_shot_all': tr_all[t], 'train_cap5_per_match': tr_cap[t], 'planned_n': n_use, 'eval_available_nonBtrain': ev_avail[t],
              'expected_correct_at_proxy': round(n_use * p) if p is not None else None, 'expected_correct_at_wilson_low': round(n_use * lo) if lo is not None else None}
S['effective_training_data'] = eff
# ---- 7. 메모
S['memos'] = [{'item': d['item'], 'meta': d['meta'], 'seen': d['seen'], 'side': d['side'], 'memo': d['memo']} for d in D if d['memo']]
S['disagreements'] = [{'item': d['item'], 'meta': d['meta'], 'seen': d['seen'], 'side': d['side'], 'type': d['type'], 'wing': d['wing'],
                       'scores': d['scores'], 'memo': d['memo']} for d in D if d['seen'] != d['meta']]
OUT.mkdir(); (OUT / 'audit_summary.json').write_text(json.dumps(S, ensure_ascii=False, indent=1))
with open(OUT / 'audit_rows_with_key.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f, lineterminator='\r\n'); w.writerow(['item', 'meta', 'seen', 'agree', 'hitter_side', 'type', 'wing', 'A8', 'C1', 'B8', 'A8_cap012', 'C1_cap012', 'memo'])
    for d in D: w.writerow([d['item'], d['meta'], d['seen'], int(d['seen'] == d['meta']), d['side'], d['type'], d['wing'], d['scores']['A8'], d['scores']['C1'], d['scores']['B8'],
                            int(d['cap012']['A8']), int(d['cap012']['C1']), d['memo']])
# ---- 10. 그래프(발표용)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
for p in ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',):
    fm.fontManager.addfont(p)
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.edgecolor': '#c3c2b7', 'axes.labelcolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e',
                     'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'axes.spines.top': False, 'axes.spines.right': False, 'text.color': '#0b0b0b'})
BLUE = '#2a78d6'
# (a) 기술별 블라인드 일치율 + Wilson 95% + 0.8 기준선
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=160)
xs = range(len(T7)); v = [per[t]['label_precision_proxy'] for t in T7]
lo = [v[i] - per[t]['wilson95'][0] for i, t in enumerate(T7)]; hi = [per[t]['wilson95'][1] - v[i] for i, t in enumerate(T7)]
ax.bar(xs, v, width=0.55, color=BLUE, edgecolor='#fcfcfb', linewidth=2)
ax.errorbar(xs, v, yerr=[lo, hi], fmt='none', ecolor='#52514e', elinewidth=1.2, capsize=4)
ax.axhline(0.8, color='#d03b3b', ls='--', lw=1.2); ax.text(len(T7) - 0.5, 0.81, '사전 기준 0.8', ha='right', va='bottom', fontsize=9, color='#d03b3b')
for i, t in enumerate(T7): ax.text(i, 0.02, f"{per[t]['agree']}/{per[t]['n_meta']}", ha='center', va='bottom', fontsize=9, color='#ffffff')
ax.set_xticks(list(xs), T7); ax.set_ylim(0, 1.05); ax.set_ylabel('메타 라벨 = 블라인드 판정 비율')
ax.set_title('기술별 라벨 일치율(대체 지표, 검수자 1명, 막대 = Wilson 95% CI)', fontsize=11, loc='left')
ax.yaxis.grid(True, color='#e1e0d9', lw=0.6); ax.set_axisbelow(True); fig.tight_layout(); fig.savefig(OUT / 'fig1_label_agreement_by_technique.png'); plt.close(fig)
# (b) 혼동행렬
fig, ax = plt.subplots(figsize=(7, 5.6), dpi=160); cols = T7
mat = [[CM[t][s] for s in cols] for t in T7]; mx = max(max(r) for r in mat)
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list('b', ['#fcfcfb', '#cde2fb', '#86b6ef', '#2a78d6', '#104281'])
ax.imshow(mat, cmap=cmap, vmin=0, vmax=mx)
for i in range(len(T7)):
    for j in range(len(cols)):
        if mat[i][j]: ax.text(j, i, mat[i][j], ha='center', va='center', fontsize=10, color='#ffffff' if mat[i][j] > mx * 0.55 else '#0b0b0b')
ax.set_xticks(range(len(cols)), cols); ax.set_yticks(range(len(T7)), T7); ax.set_xlabel('검수자 블라인드 판정(보이는 기술)'); ax.set_ylabel('메타데이터 라벨')
ax.spines[:].set_visible(False); ax.set_title('혼동행렬: 메타 라벨 × 블라인드 판정 (117)', fontsize=11, loc='left'); fig.tight_layout(); fig.savefig(OUT / 'fig2_confusion_meta_vs_seen.png'); plt.close(fig)
# (c) 방식별 식별 가능성 0/1/2 (전체·아래쪽·위쪽)
SEQ = {0: '#cde2fb', 1: '#6da7ec', 2: '#1c5cab'}; groups = [('전체', D), ('아래쪽(가까운) 타구자', [d for d in D if d['side'] == '아래쪽']), ('위쪽(먼) 타구자', [d for d in D if d['side'] == '위쪽'])]
fig, axs = plt.subplots(1, 3, figsize=(10, 3.8), dpi=160, sharey=True)
for ax, (name, ds) in zip(axs, groups):
    for j, m in enumerate(('A8', 'C1', 'B8')):
        st_ = idstat(ds, m); b = 0
        for s, p_ in ((0, st_['p0']), (1, st_['p1']), (2, st_['p2'])):
            ax.bar(j, p_, bottom=b, color=SEQ[s], edgecolor='#fcfcfb', linewidth=2, width=0.6, label={0: '0 불가', 1: '1 애매', 2: '2 가능'}[s] if j == 0 else None)
            if p_ >= 0.08: ax.text(j, b + p_ / 2, f'{p_:.0%}', ha='center', va='center', fontsize=8, color='#0b0b0b' if s == 0 else '#ffffff')
            b += p_
    ax.set_xticks(range(3), ['A8 균등', 'C1 끝−2s', 'B8 정답시각\n(진단용)']); ax.set_title(f'{name} (n={len(ds)})', fontsize=10, loc='left')
axs[0].set_ylabel('항목 비율'); axs[0].set_ylim(0, 1.0)
axs[-1].legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9, reverse=True)
fig.suptitle('프레임 묶음 8장만 보고 기술 식별 가능성 (검수자 판정)', fontsize=11, x=0.01, ha='left'); fig.tight_layout(); fig.savefig(OUT / 'fig3_identifiability_by_method.png'); plt.close(fig)
print(json.dumps({k: S[k] for k in ('filled', 'step2_complete', 'missing_cells', 'blind_agreement_overall', 'agreement_rare5', 'agreement_by_side', 'ident_overall', 'ident_paired',
                                     'any_method_score2', 'all_methods_score0', 'review_window')}, ensure_ascii=False))
for t in T7: print(t, per[t], S['ident_by_tech'][t], eff[t])
print('CM', json.dumps(S['confusion_meta_x_seen'], ensure_ascii=False)); print('side', json.dumps(S['ident_by_side'], ensure_ascii=False)); print('cap', json.dumps(S['ident_by_capture'], ensure_ascii=False))
print('disagree', json.dumps(S['disagreements'], ensure_ascii=False)); print('log_n', len(log))
