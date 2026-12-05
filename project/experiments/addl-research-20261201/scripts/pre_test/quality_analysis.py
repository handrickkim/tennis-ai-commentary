"""데이터 품질·전처리 분석(CPU, 읽기 전용). 프레임 재추출·데이터 수정 없음. test-B 미사용.
입력: 원본 TennisVL 주석(tennisvl-integration-20261127/meta/rallies_train.jsonl), D 학습·val-B 정답, 기존 frame_manifest(time_seconds),
      완료된 val-B 예측(valB/results/eval/tvl_val__*.jsonl).
출력: results/pre_test/quality/ (QUALITY_REPORT.md, *.csv, quality.json)"""
import csv, json, re, statistics as st
from collections import Counter, defaultdict
from pathlib import Path
A = Path(__file__).resolve().parents[2]; X = A.parent; OUT = A / 'results/pre_test/quality'; OUT.mkdir(parents=True, exist_ok=True)
rd = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
raw = {}
for l in open(X / 'tennisvl-integration-20261127/meta/rallies_train.jsonl'):
    j = json.loads(l); raw[j['video'].split('/')[-1][:-4]] = j['meta']
D = rd(A / 'D/data/train.jsonl'); V = rd(A / 'protocol/val_B.jsonl')
manD = json.loads((A / 'D/data/frame_manifest.json').read_text())['clips']; manV = json.loads((A / 'valB/data/frame_manifest.json').read_text())['clips']
E = A / 'valB/results/eval'
PRED = {'A_e2': 'r1-epoch2', 'B_e1': 'B_s42-epoch1', 'B_e2': 'B_s42-epoch2', 'D_1611': 'D_s42-step1611', 'D_3222': 'D_s42-step3222', 'D_e1': 'D_s42-epoch1'}
MAIN = ['A_e2', 'B_e2', 'D_e1']
pct = lambda a, b: round(100 * a / b, 1) if b else None
NEAR = 0.20   # 타구 '보임' 기준: ±0.20 s 안에 추출 프레임(25 fps 기준 ±5프레임)


def geom(r, man):
    """클립 하나의 프레임·타구 시각 관계."""
    c = r['clip_id']; m = raw[c]; mf = man[c]; fps = mf['source_fps']; T = mf['source_frames'] / fps
    t0 = int(re.findall(r'_(\d+)_(\d+)$', c)[0][0]) / fps
    fr = sorted(f['time_seconds'] for f in mf['frames']); gaps = [b - a for a, b in zip(fr, fr[1:])]
    hits = [h['hit_timestamp_second'] - t0 for h in m['rally']]
    near = [min(abs(f - h) for f in fr) for h in hits]
    lh = hits[-1]; last = m['rally'][-1]
    # 연속 두 타구 사이에 프레임이 하나도 없는 구간 수(그 사이 타구 동작을 구분할 단서가 없음)
    empty = sum(not any(a < f < b for f in fr) for a, b in zip(hits, hits[1:]))
    return {'T': T, 'N': len(fr), 'mean_gap': T / (len(fr) - 1), 'max_gap': max(gaps), 'hits_in_clip': sum(0 <= h <= T for h in hits), 'n_hits': len(hits),
            'near_all': near, 'vis_frac': sum(d <= NEAR for d in near) / len(near), 'last_d': near[-1],
            'before_last': any(lh - 0.5 <= f <= lh for f in fr), 'after_last': any(lh < f <= lh + 0.5 for f in fr),
            'frames_after_last': sum(f > lh for f in fr), 'tail_after_last_s': T - lh, 'last_frame_after_last_s': fr[-1] - lh,
            'empty_intervals': empty, 'last_type': last['type'], 'last_wing': last['wing'], 'last_tech': last['technique'], 'last_outcome': last['shot_outcome'],
            'last_hitter': last['hitter'], 'rally_len_raw': len(m['rally'])}


def bin_(x, edges, labs):
    for e, l in zip(edges, labs):
        if x < e: return l
    return labs[-1]


GAPB = ([0.5, 0.8, 1.2], ['<0.5s', '0.5–0.8s', '0.8–1.2s', '≥1.2s']); DURB = ([6, 10, 15], ['<6s', '6–10s', '10–15s', '≥15s'])
SHOTB = ([3, 5, 9], ['1–2', '3–4', '5–8', '9+']); LDB = ([0.05, 0.2, 0.5], ['≤0.05s', '0.05–0.2s', '0.2–0.5s', '>0.5s']); VISB = ([0.5, 0.8, 1.01], ['<50%', '50–80%', '≥80%', '≥80%'])
res = {}
# ---------- (2) 학습 D 전체 + val-B: 프레임 타임스탬프 ----------
for name, rows, man in (('D_train', D, manD), ('val-B', V, manV)):
    G = [geom(r, man) for r in rows]; n = len(G)
    by = defaultdict(list)
    for g in G: by[g['N']].append(g)
    res[f'frames_{name}'] = {
        'n': n,
        'by_N': {N: {'clips': len(L), 'T_range_s': [round(min(g['T'] for g in L), 2), round(max(g['T'] for g in L), 2)], 'mean_gap_s': round(st.mean(g['mean_gap'] for g in L), 3),
                     'max_gap_median_s': round(st.median(g['max_gap'] for g in L), 3), 'max_gap_max_s': round(max(g['max_gap'] for g in L), 2)} for N, L in sorted(by.items())},
        'by_duration': {lab: (lambda L: {'clips': len(L), 'mean_gap_s': round(st.mean(g['mean_gap'] for g in L), 3), 'max_gap_median_s': round(st.median(g['max_gap'] for g in L), 3),
                                          'hit_nearest_median_s': round(st.median(d for g in L for d in g['near_all']), 3), 'hit_visible_pct': pct(sum(d <= NEAR for g in L for d in g['near_all']), sum(len(g['near_all']) for g in L)),
                                          'clips_with_empty_interval_pct': pct(sum(g['empty_intervals'] > 0 for g in L), len(L))})([g for g in G if bin_(g['T'], *DURB) == lab]) for lab in DURB[1]},
        'hit_nearest_frame_s': {'median': round(st.median(d for g in G for d in g['near_all']), 3), 'p90': round(sorted(d for g in G for d in g['near_all'])[int(0.9 * sum(len(g['near_all']) for g in G))], 3),
                                'visible_pct(±0.2s)': pct(sum(d <= NEAR for g in G for d in g['near_all']), sum(len(g['near_all']) for g in G))},
        'last_hit': {'nearest_median_s': round(st.median(g['last_d'] for g in G), 3), 'within_0.2s_pct': pct(sum(g['last_d'] <= NEAR for g in G), n),
                     'frame_before(−0.5s..0)_pct': pct(sum(g['before_last'] for g in G), n), 'frame_after(0..+0.5s)_pct': pct(sum(g['after_last'] for g in G), n),
                     'both_sides_pct': pct(sum(g['before_last'] and g['after_last'] for g in G), n)},
        'end_scene': {'last_frame_is_clip_end': '항상(규칙상 마지막 프레임 = 클립 끝 e−1)', 'tail_after_last_hit_median_s': round(st.median(g['tail_after_last_s'] for g in G), 2),
                      'tail_after_last_hit_lt1s_pct': pct(sum(g['tail_after_last_s'] < 1 for g in G), n), 'frames_after_last_hit_median': st.median(g['frames_after_last'] for g in G),
                      'no_frame_after_last_hit_pct': pct(sum(g['frames_after_last'] == 0 for g in G), n), 'hits_outside_clip': sum(g['n_hits'] - g['hits_in_clip'] for g in G)},
        'long_rally(9+)': (lambda L: {'clips': len(L), 'hit_visible_pct': pct(sum(d <= NEAR for g in L for d in g['near_all']), sum(len(g['near_all']) for g in L)),
                                      'clips_with_empty_interval_pct': pct(sum(g['empty_intervals'] > 0 for g in L), len(L)), 'empty_intervals_mean': round(st.mean(g['empty_intervals'] for g in L), 2),
                                      'frames_per_hit_mean': round(st.mean(g['N'] / g['n_hits'] for g in L), 2)})([g for g in G if g['n_hits'] >= 9]),
        'short(1–4)': (lambda L: {'clips': len(L), 'hit_visible_pct': pct(sum(d <= NEAR for g in L for d in g['near_all']), sum(len(g['near_all']) for g in L)),
                                  'clips_with_empty_interval_pct': pct(sum(g['empty_intervals'] > 0 for g in L), len(L))})([g for g in G if g['n_hits'] <= 4])}
    if name == 'val-B': GV = {r['clip_id']: g for r, g in zip(rows, G)}
    if name == 'D_train': GD = G
# ---------- (4) 변환 손실: D 학습 원본 주석 ----------
cnt = Counter((g['last_type'], g['last_wing'], g['last_tech'], g['last_outcome']) for g in GD)
tgt = {r['clip_id']: r['target'] for r in D}
def lab(g, r): return tgt[r['clip_id']]
loss = {'technique_to_wing': Counter(f"{g['last_tech'] or '-'}→{tgt[r['clip_id']]['last_shot']}" for g, r in zip(GD, D) if g['last_type'] in ('stroke', 'return')),
        'serve_end_composition': Counter(f"{g['last_type']}/{g['last_outcome']}" for g, r in zip(GD, D) if tgt[r['clip_id']]['end_phase'] == '서브 종료'),
        'outcome_by_last_shot_label': Counter(f"{tgt[r['clip_id']]['last_shot']}/{g['last_outcome']}" for g, r in zip(GD, D)),
        'last_hitter_is_winner_pct': pct(sum(g['last_outcome'] == 'winner' for g in GD), len(GD)),
        'rally_len_raw_ge12': Counter(min(g['rally_len_raw'], 30) for g in GD if g['rally_len_raw'] >= 12),
        'rally_len_raw_gt12_clips': sum(g['rally_len_raw'] > 12 for g in GD), 'rally_len_raw_max': max(g['rally_len_raw'] for g in GD),
        'label_shot_count_vs_raw_mismatch': sum(min(g['rally_len_raw'], 12) != tgt[r['clip_id']]['shot_count'] for g, r in zip(GD, D))}
res['conversion_loss_D'] = {k: (dict(v.most_common()) if isinstance(v, Counter) else v) for k, v in loss.items()}
# ---------- (1)(3) val-B 예측 오류 관계 ----------
P = {k: {r['id']: r for r in rd(E / f'tvl_val__{v}.jsonl')} for k, v in PRED.items()}
VR = {r['clip_id']: r for r in V}
def pos_of(name, r):   # 마지막 타구자 화면 위치(서버 이름·위치로 환산)
    return r['target']['server'] if name == r['server_name'] else ({'위쪽': '아래쪽', '아래쪽': '위쪽'}[r['target']['server']] if name == r['returner_name'] else None)
rows3 = []
for cid, r in VR.items():
    g = GV[cid]; t = r['target']
    row = {'clip_id': cid, 'T': round(g['T'], 2), 'N': g['N'], 'mean_gap': round(g['mean_gap'], 3), 'last_d': round(g['last_d'], 3), 'vis_frac': round(g['vis_frac'], 2),
           'shot': t['shot_count'], 'gold_last': t['last_shot'], 'last_pos': pos_of(g['last_hitter'], r), 'last_tech': g['last_tech'] or '-', 'last_outcome': g['last_outcome'],
           'last_is_winner_shot': g['last_outcome'] == 'winner'}
    for k in PRED:
        p = P[k][cid]['pred'] or {}
        row[f'{k}_win'] = p.get('point_winner') == t['point_winner']; row[f'{k}_last'] = p.get('last_shot') == t['last_shot']; row[f'{k}_shot'] = p.get('shot_count') == t['shot_count']
        row[f'{k}_all5'] = all(p.get(x) == t[x] for x in t); row[f'{k}_predlast'] = p.get('last_shot')
    rows3.append(row)
with open(OUT / 'valB_clip_features.csv', 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows3[0])); w.writeheader(); w.writerows(rows3)
def err_table(key, fn, labs):
    out = {}
    for lab_ in labs:
        L = [r for r in rows3 if fn(r) == lab_]
        if not L: continue
        out[lab_] = {'n': len(L), **{f'{m}_{fld}_err%': pct(sum(not r[f'{m}_{fld}'] for r in L), len(L)) for m in MAIN for fld in ('win', 'last', 'shot', 'all5')}}
    return out
res['valB_error_by'] = {'mean_gap': err_table('g', lambda r: bin_(r['mean_gap'], *GAPB), GAPB[1]), 'duration': err_table('d', lambda r: bin_(r['T'], *DURB), DURB[1]),
                        'shot_count': err_table('s', lambda r: bin_(r['shot'], *SHOTB), SHOTB[1]), 'last_hit_frame_dist': err_table('l', lambda r: bin_(r['last_d'], *LDB), LDB[1]),
                        'hit_visibility': err_table('v', lambda r: bin_(r['vis_frac'], *VISB), ['<50%', '50–80%', '≥80%']), 'frames_N': err_table('n', lambda r: r['N'], [8, 12, 16])}
# 백핸드: 체크포인트별 예측 수, 그리고 조건별 백핸드 Recall·예측률
bh = {}
for k in PRED:
    gold_bh = [r for r in rows3 if r['gold_last'] == '백핸드']
    bh[k] = {'pred_backhand_n': sum(r[f'{k}_predlast'] == '백핸드' for r in rows3), 'recall_all': pct(sum(r[f'{k}_last'] for r in gold_bh), len(gold_bh))}
    for cond, fn in [('last_pos', lambda r: r['last_pos']), ('last_tech', lambda r: r['last_tech'] if r['last_tech'] in ('-', 'ground', 'slice', 'volley') else '기타'),
                     ('last_is_winner_shot', lambda r: r['last_is_winner_shot']), ('last_hit_frame', lambda r: bin_(r['last_d'], *LDB))]:
        dd = defaultdict(lambda: [0, 0, 0])
        for r in rows3:
            c = str(fn(r)); dd[c][2] += 1
            if r['gold_last'] == '백핸드': dd[c][0] += 1; dd[c][1] += r[f'{k}_last']
        bh[k][cond] = {c: {'gold_bh': v[0], 'recall%': pct(v[1], v[0]), 'clips': v[2]} for c, v in sorted(dd.items())}
res['valB_backhand'] = bh
# 학습 D 에서 위치·기술별 백핸드 비율(정답 분포 쏠림 확인)
trpos = Counter(); trall = Counter()
for g, r in zip(GD, D):
    p = pos_of(g['last_hitter'], r); trall[p] += 1; trpos[p] += tgt[r['clip_id']]['last_shot'] == '백핸드'
res['train_backhand_by_last_pos'] = {str(p): {'clips': trall[p], 'backhand%': pct(trpos[p], trall[p])} for p in trall}
(OUT / 'quality.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
print(json.dumps(res, ensure_ascii=False, default=str)[:200], '... saved')
