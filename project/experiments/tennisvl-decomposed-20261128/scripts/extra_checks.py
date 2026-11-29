"""추가 점검(학습 경기만): (1) 점수 상황별 A≠C 비율 (2) AD 소유 신뢰도(직전 40-40 포인트의 A 승자와 AD 표시 선수 일치) → results/score_situation.json"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE)); import decompose as D  # noqa: E402
sp = json.loads((D.R1 / 'data/split.json').read_text()); TR = set(sp['train_matches']); bym = defaultdict(dict); raw = {}
for l in open(D.INT / 'meta/rallies_train.jsonl'):
    r = json.loads(l)
    if r['match_id'] in TR: bym[r['match_id']][r['turn']] = r; raw[Path(r['video']).stem] = r
O = {json.loads(l)['clip_id']: json.loads(l) for l in open(ROOT / 'results/intermediate_train.jsonl')}
def cat(m):
    st = D.state(m); p = {st['S'][2], st['R'][2]}
    if st['S'][1] == st['R'][1] >= 6: return 'tiebreak'
    return 'deuce(40-40)' if p == {'40'} else 'AD' if 'AD' in p else 'game_point(40-x)' if '40' in p else 'other'
out = {}
for scope, f in (('all_train_matches', lambda o: True), ('r1_train_3113', lambda o: o['in_r1_train'])):
    t, b = Counter(), Counter()
    for o in O.values():
        if f(o) and o['A_rule'] in ('server', 'returner') and o['C_score']:
            k = cat(raw[o['clip_id']]['meta']); t[k] += 1; b[k] += o['A_rule'] != o['C_score']
    out[scope] = {k: {'n': t[k], 'mismatch': b[k], 'rate': round(b[k] / t[k], 4)} for k in t}
    nonad = [k for k in t if k != 'AD']; out[scope]['excluding_AD_rate'] = round(sum(b[k] for k in nonad) / sum(t[k] for k in nonad), 4)
ad = Counter()
for mid, d in bym.items():
    for tt, r in d.items():
        st = D.state(r['meta']); pv = d.get(tt - 1)
        if not st or not pv or 'AD' not in (st['S'][2], st['R'][2]): continue
        ps = D.state(pv['meta'])
        if not ps or (ps['S'][2], ps['R'][2]) != ('40', '40') or sorted((ps['S'][1], ps['R'][1])) != sorted((st['S'][1], st['R'][1])): continue
        po = O[Path(pv['video']).stem]
        if po['A_rule'] not in ('server', 'returner'): continue
        owner = st['names'][0] if st['S'][2] == 'AD' else st['names'][1]
        ad['AD_owner_matches_prev_point_A_winner' if pv['meta']['score_state'][po['A_rule']] == owner else 'AD_owner_differs'] += 1
out['AD_owner_check'] = dict(ad)
(ROOT / 'results/score_situation.json').write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False, indent=1))
