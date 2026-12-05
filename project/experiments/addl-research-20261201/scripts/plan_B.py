"""Experiment B data composition (CPU, read-only, NO download): keep r1's 3,113 clips and add new eligible clips from the same
165 training matches up to 40 per match (no duplication, natural distribution, seed 42). Compares A vs B distributions and
estimates download size. Writes B/plan/train_B_candidate.jsonl (not used for training until download is approved)."""
import collections as C, json, random, statistics as st, sys
from pathlib import Path
X = Path(__file__).resolve().parents[2]; O = X / 'addl-research-20261201/B/plan'; O.mkdir(parents=True, exist_ok=True)
QL = X / 'tennisvl-qlora-20261128'; INT = X / 'tennisvl-integration-20261127'; P = X / 'addl-research-20261201/protocol'
sys.path.insert(0, str(QL / 'scripts')); import labels as L  # noqa: E402
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
SEED, CAP = 42, 40
split = json.load(open(QL / 'data/split.json')); trainM = set(split['train_matches'])
A = rd(QL / 'data/train.jsonl'); Aid = {r['clip_id'] for r in A}
refs = json.load(open(P / 'referenced_clip_ids.json'))['ids']
evalB = {r['clip_id'] for r in rd(P / 'val_B_ids.jsonl')} | {r['clip_id'] for r in rd(P / 'test_B_ids.jsonl')}
zi = {Path(e['name']).stem: e for e in json.load(open(INT / 'meta/clips_zip_index.json'))['entries'] if e['name'].endswith('.mp4')}
pool = C.defaultdict(list); fps = {}
for r in rd(INT / 'meta/rallies_train.jsonl'):
    if r['match_id'] not in trainM: continue
    t, w = L.target(r['meta']); cid = Path(r['video']).stem
    if t:
        ss = r['meta']['score_state']
        pool[r['match_id']].append({'clip_id': cid, 'video': r['video'], 'match_id': r['match_id'], 'target': t, 'server_name': ss['server'],
                                    'returner_name': ss['returner'], 'winner_name': ss['server'] if t['point_winner'] == t['server'] else ss['returner'],
                                    'commentary_en': r['commentary_en']})
man = json.load(open(QL / 'data/frame_manifest.json'))['clips']
for c, m in man.items(): fps[c.rsplit('_', 2)[0]] = m['source_fps']           # match fps from already-downloaded clips
rng = random.Random(SEED); B = list(A); added = []
for m in sorted(pool):
    have = [r for r in A if r['match_id'] == m]
    cand = sorted([r for r in pool[m] if r['clip_id'] not in Aid and r['clip_id'] not in evalB], key=lambda r: r['clip_id']); rng.shuffle(cand)
    add = cand[:max(0, CAP - len(have))]; added += add; B += add
assert len({r['clip_id'] for r in B}) == len(B) and not ({r['clip_id'] for r in B} & evalB)
refd = sum(1 for r in added if r['clip_id'] in refs)
def dur(r):
    a, b = map(int, r['clip_id'].rsplit('_', 2)[1:]); f = fps.get(r['match_id'], 29.97); return (b - a) / f
def nframes(T): return min(8 if T <= 5 else 12 if T <= 10 else 16 if T <= 20 else 24 if T <= 25 else 32, 16)
def dist(rows):
    t = [r['target'] for r in rows]; n = len(rows); d = [dur(r) for r in rows]
    return {'n': n, 'matches': len({r['match_id'] for r in rows}),
            'per_match': {'min': min(C.Counter(r['match_id'] for r in rows).values()), 'median': st.median(C.Counter(r['match_id'] for r in rows).values()), 'max': max(C.Counter(r['match_id'] for r in rows).values())},
            'tournament_share': {k: round(v / n, 4) for k, v in sorted(C.Counter(r['match_id'].split('-')[2] for r in rows).items())},
            'gender_share': {k: round(v / n, 4) for k, v in sorted(C.Counter(r['match_id'].split('-')[1] for r in rows).items())},
            'server_win_rate': round(sum(x['point_winner'] == x['server'] for x in t) / n, 4),
            'last_shot_share': {k: round(v / n, 4) for k, v in sorted(C.Counter(x['last_shot'] for x in t).items())},
            'end_phase_share': {k: round(v / n, 4) for k, v in sorted(C.Counter(x['end_phase'] for x in t).items())},
            'shot_count_share': {b: round(sum(lo <= x['shot_count'] <= hi for x in t) / n, 4) for b, (lo, hi) in {'1': (1, 1), '2': (2, 2), '3-4': (3, 4), '5-8': (5, 8), '9-11': (9, 11), '12+': (12, 12)}.items()},
            'duration_s': {'median': round(st.median(d), 2), 'p90': round(sorted(d)[int(.9 * n)], 2)},
            'frames_share(variable16 rule)': {k: round(v / n, 4) for k, v in sorted(C.Counter(nframes(x) for x in d).items())}}
res = {'A_r1': dist(A), 'B': dist(B), 'B_added_only': dist(added), 'n_added': len(added), 'added_referenced_in_past_files(annotation-only)': refd,
       'matches_below_cap_40': sum(1 for m in pool if sum(r['match_id'] == m for r in B) < CAP),
       'download': {'clips': len(added), 'GB': round(sum(zi[r['clip_id']]['csize'] for r in added) / 1e9, 2)},
       'optimizer_steps_2ep': {'A': 2 * -(-len(A) // 4), 'B': 2 * -(-len(B) // 4)},
       'est_train_hours_2ep(1.80s/clip/epoch, r1 measured)': round(2 * len(B) * 11237.3 / (2 * len(A)) / 3600, 2)}
(O / 'train_B_candidate.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in sorted(B, key=lambda r: r['clip_id'])))
(O / 'B_distribution_vs_A.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
vb = rd(P / 'val_B_ids.jsonl'); tb = rd(P / 'test_B_ids.jsonl')
dl = {'val_B': [len(vb), round(sum(r['zip_csize'] for r in vb) / 1e9, 2)], 'test_B': [len(tb), round(sum(r['zip_csize'] for r in tb) / 1e9, 2)], 'B_added': [len(added), res['download']['GB']]}
dl['total'] = [sum(v[0] for v in dl.values()), round(sum(v[1] for v in dl.values()), 2)]
(O / 'download_plan.json').write_text(json.dumps(dl, indent=1))
print(json.dumps({k: res[k] for k in ('A_r1', 'B', 'n_added', 'matches_below_cap_40', 'download', 'optimizer_steps_2ep', 'est_train_hours_2ep(1.80s/clip/epoch, r1 measured)', 'added_referenced_in_past_files(annotation-only)')}, ensure_ascii=False, indent=1)); print('download plan', dl)
