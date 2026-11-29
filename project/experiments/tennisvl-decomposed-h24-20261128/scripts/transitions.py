"""AD·듀스 점수 전이 유형별 A–C 불일치율 + 인접 클립 연결(같은 원본 영상 시간 순서·간격) 점검. 학습 경기만."""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; DEC = ROOT.parent / 'tennisvl-decomposed-20261128'
sys.path.insert(0, str(DEC / 'scripts')); import decompose as D  # noqa: E402
sp = json.loads((D.R1 / 'data/split.json').read_text()); TR = set(sp['train_matches'])
bym = defaultdict(dict); raw = {}
for l in open(D.INT / 'meta/rallies_train.jsonl'):
    r = json.loads(l)
    if r['match_id'] in TR: bym[r['match_id']][r['turn']] = r; raw[Path(r['video']).stem] = r
O = {json.loads(l)['clip_id']: json.loads(l) for l in open(DEC / 'results/intermediate_train.jsonl')}
def pcat(st):
    if st['S'][1] == st['R'][1] >= 6: return 'TB'
    p = (st['S'][2], st['R'][2])
    return 'deuce' if p == ('40', '40') else 'AD' if 'AD' in p else 'other'
def trans(a, b):
    ca, cb = pcat(a), pcat(b)
    if (a['S'][1] + a['R'][1], a['S'][0] + a['R'][0]) != (b['S'][1] + b['R'][1], b['S'][0] + b['R'][0]): cb = 'game_end'
    return f'{ca}→{cb}'
T = Counter(); M = Counter(); dirn = Counter(); ex = defaultdict(list)
for o in O.values():
    if o['A_rule'] not in ('server', 'returner') or not o['C_score']: continue
    r = raw[o['clip_id']]; nx = bym[o['match_id']][o['turn'] + 1]; a, b = D.state(r['meta']), D.state(nx['meta'])
    k = trans(a, b)
    if not k.startswith(('deuce', 'AD')): k = 'other_states'
    for scope in ('all', 'r1') if o['in_r1_train'] else ('all',):
        T[(scope, k)] += 1; M[(scope, k)] += o['A_rule'] != o['C_score']
res = {'A_vs_C_by_transition': {f'{s}|{k}': {'n': T[(s, k)], 'mismatch': M[(s, k)], 'rate': round(M[(s, k)] / T[(s, k)], 4)} for (s, k) in sorted(T)}}
# AD 출발 → 듀스 복귀 시, A 가 'AD 보유자 득점'이라고 하는 비율(=AD 보유자가 졌는데 이겼다고 적힘)
ad = Counter()
for o in O.values():
    if o['A_rule'] not in ('server', 'returner') or not o['C_score']: continue
    r = raw[o['clip_id']]; nx = bym[o['match_id']][o['turn'] + 1]; a, b = D.state(r['meta']), D.state(nx['meta'])
    if pcat(a) != 'AD' or trans(a, b) != 'AD→deuce': continue
    owner = 'server' if a['S'][2] == 'AD' else 'returner'
    ad['A_says_AD_owner_won' if o['A_rule'] == owner else 'A_says_AD_owner_lost'] += 1
res['AD_to_deuce_A_claims'] = dict(ad)
# 인접 클립 연결: 같은 경기 turn t, t+1 의 원본 프레임 구간(클립 이름 _start_end) 순서·간격
gap = Counter(); order = Counter(); gsec = []
for mid, d in bym.items():
    for t in sorted(d):
        if t + 1 not in d: continue
        s0, e0 = map(int, re.findall(r'_(\d+)_(\d+)$', Path(d[t]['video']).stem)[0]); s1, e1 = map(int, re.findall(r'_(\d+)_(\d+)$', Path(d[t + 1]['video']).stem)[0])
        order['next_starts_after_current_end' if s1 >= e0 else 'overlap_or_reversed'] += 1
        o = O[Path(d[t]['video']).stem]
        if o['A_rule'] != 'not_point': gsec.append((s1 - e0) / 25.0); gap[o['C_status'].split('_tiebreak')[0]] += 0
res['adjacent_order'] = dict(order)
# 간격(초, 25fps 가정 근사)과 C 상태: 사이 포인트 누락이면 간격이 길 것
byst = defaultdict(list)
for mid, d in bym.items():
    for t in sorted(d):
        if t + 1 not in d: continue
        o = O[Path(d[t]['video']).stem]
        if o['A_rule'] == 'not_point': continue
        s0, e0 = map(int, re.findall(r'_(\d+)_(\d+)$', Path(d[t]['video']).stem)[0]); s1 = int(re.findall(r'_(\d+)_(\d+)$', Path(d[t + 1]['video']).stem)[0][0])
        st = o['C_status'] if o['C_status'] != 'decided' else ('decided_A_unknown' if o['A_rule'] not in ('server', 'returner') else 'decided_A=C' if o['A_rule'] == o['C_score'] else 'decided_A≠C')
        byst[st].append(s1 - e0)
def q(v):
    v = sorted(v); return {'n': len(v), 'median_frames': v[len(v) // 2], 'p90_frames': v[int(len(v) * .9)]}
res['gap_frames_to_next_clip_by_C_status'] = {k: q(v) for k, v in byst.items() if v}
(ROOT / 'results/transition_analysis.json').write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False, indent=1))
