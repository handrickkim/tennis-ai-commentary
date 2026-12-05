"""CPU 조사: TennisVL 학습 경기(165) × 로컬 풀 클립(18,123)의 타구 기술 분포·라벨 일관성·프레임 포착 가능성.
test 분할(rallies_test/labels_test)·test-B·val 클립은 읽지 않는다(split.json의 train_matches만 사용)."""
import json, re, statistics as st
from collections import Counter, defaultdict
from pathlib import Path
A = Path(__file__).resolve().parents[1]; X = A.parent
TR = set(json.loads((A / 'B/data/split.json').read_text())['train_matches'])
MAN = json.loads((A / 'pool/data/frame_manifest.json').read_text())['clips']
BTRAIN = {json.loads(l)['clip_id'] for l in (A / 'B/data/train.jsonl').read_text().splitlines()}
mid = lambda k: re.sub(r'_\d+_\d+$', '', k)
POOL = {k: v for k, v in MAN.items() if mid(k) in TR}
def tech(s):
    if s['type'] in ('first serve', 'second serve'): return 'serve'
    return {'volley': 'volley', 'smash': 'smash', 'drop': 'drop', 'lob': 'lob', 'slice': 'slice', 'ground': 'ground'}.get(s['technique'], 'other')
TECHS = ['serve', 'ground', 'slice', 'volley', 'smash', 'drop', 'lob']
cnt_shot, cnt_clip, cnt_last, wing = Counter(), Counter(), Counter(), defaultdict(Counter)
cnt_clip_btrain = Counter(); n = 0; matches = defaultdict(set)
gap = defaultdict(list); in_tail = Counter(); nshot_pos = Counter()
cons = defaultdict(Counter); comm = defaultdict(Counter)
CW = {'volley': r'\bvolley', 'smash': r'\bsmash|overhead', 'drop': r'drop[\s-]?shot|\bdrop\b', 'lob': r'\blob'}
outcome_last = defaultdict(Counter); dur = []
with open(X / 'tennisvl-integration-20261127/meta/rallies_train.jsonl') as f:
    for line in f:
        r = json.loads(line); k = Path(r['video']).stem
        if k not in POOL: continue
        m = POOL[k]; fps = m['source_fps']; start = int(k.rsplit('_', 2)[1]); rally = r['meta']['rally']
        if not rally: continue
        n += 1; t_frames = [fr['source_index'] / fps for fr in m['frames']]; T = m['source_frames'] / fps; dur.append(T)
        seen = set()
        for i, s in enumerate(rally):
            t = tech(s); cnt_shot[t] += 1; seen.add(t); matches[t].add(r['match_id'])
            if s['wing'] in ('forehand', 'backhand'): wing[t][s['wing']] += 1
            h = s['hit_timestamp_second'] - start / fps
            if 0 <= h <= T:
                g = min(abs(h - x) for x in t_frames); gap[t].append(g)
                if g <= 0.12: in_tail[(t, 'within_0.12s')] += 1
                if g <= 0.2: in_tail[(t, 'within_0.20s')] += 1
                nshot_pos[(t, 'timed')] += 1
            y = s['hitter_pos_xy'][1] if s.get('hitter_pos_xy') else None; by = s['bounce_pos_xy'][1] if s.get('bounce_pos_xy') else None
            if y is not None:
                d = abs(y)  # 네트(y=0)로부터 거리(m). 베이스라인 11.885 m, 서비스 라인 6.40 m
                cons[t]['n'] += 1; cons[t]['hitter_inside_service_line(<6.4m)'] += d < 6.4; cons[t]['hitter_behind_baseline(>11m)'] += d > 11
                if s['approach_net']: cons[t]['approach_net'] += 1
            if by is not None and y is not None:
                cons[t]['nb'] += 1; cons[t]['bounce_within_4m_of_net'] += abs(by) < 4; cons[t]['bounce_deep(>9m)'] += abs(by) > 9
        last = rally[-1]; lt = tech(last); cnt_last[lt] += 1; outcome_last[lt][last['shot_outcome']] += 1
        for t in seen: cnt_clip[t] += 1; cnt_clip_btrain[t] += k in BTRAIN
        c = r.get('commentary_en') or ''
        if lt in CW:
            comm[lt]['last'] += 1; comm[lt]['commentary_mentions'] += bool(re.search(CW[lt], c, re.I))
        for t, p in CW.items():
            if re.search(p, c, re.I): comm[t]['mention_total'] += 1; comm[t]['mention_and_present_anywhere'] += t in seen; comm[t]['mention_and_last'] += lt == t
out = {'clips': n, 'clip_seconds_median': round(st.median(dur), 2), 'matches_train': len(TR),
       'per_technique': {t: {'shots': cnt_shot[t], 'clips_with_any': cnt_clip[t], 'clips_with_any_in_B_train6442': cnt_clip_btrain[t], 'clips_last_shot': cnt_last[t],
                             'matches_with_any': len(matches[t]), 'wing': dict(wing[t]), 'last_shot_outcome': dict(outcome_last[t]),
                             'frame_gap_s_median': round(st.median(gap[t]), 3) if gap[t] else None,
                             'hit_within_0.12s_of_sampled_frame': f"{in_tail[(t, 'within_0.12s')]}/{nshot_pos[(t, 'timed')]}",
                             'hit_within_0.20s_of_sampled_frame': f"{in_tail[(t, 'within_0.20s')]}/{nshot_pos[(t, 'timed')]}",
                             'position_consistency': dict(cons[t]), 'commentary': dict(comm.get(t, {}))} for t in TECHS}}
(A / 'technique_1205/technique_stats.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out, ensure_ascii=False, indent=1)[:6000])
