"""1구 클립(더블폴트·서브 득점)의 서브 순서 맥락: 같은 경기 직전 turn 이 같은 점수의 첫 서브 폴트 클립인가(주석 기준). 검증 340 중 1구만. 출력: serve_context.csv
학습 3,113 의 1구 클립 구성(참고)도 함께 기록."""
import csv, json, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent; R1 = EXP / 'tennisvl-qlora-20261128'
sys.path.insert(0, str(EXP / 'tennisvl-decomposed-20261128/scripts')); import decompose as D  # noqa: E402
T = list(csv.DictReader(open(ROOT / 'point_table.csv', encoding='utf-8-sig'))); one = {r['clip_id']: r for r in T if r['shot_count'] == '1'}
need = {r['match_id'] for r in one.values()}; bym = {}
for l in open(D.INT / 'meta/rallies_train.jsonl'):
    r = json.loads(l)
    if r['match_id'] in need: bym.setdefault(r['match_id'], {})[r['turn']] = r
out = []
for mid, d in bym.items():
    for t, r in d.items():
        c = Path(r['video']).stem
        if c not in one: continue
        pv = d.get(t - 1); m = r['meta']
        prev_fault = bool(pv and len(pv['meta']['rally']) == 1 and pv['meta']['rally'][0]['type'] == 'first serve' and pv['meta']['rally'][0]['shot_outcome'] != 'winner'
                          and pv['meta']['score_state'] == m['score_state'])
        out.append({'clip_id': c, 'end_type': one[c]['end_type'], 'serve_type(주석)': m['rally'][0]['type'], 'gold_role': one[c]['gold_role'], 'pred_role': one[c]['pred_role'],
                    'prev_clip_is_first_serve_fault_same_score': prev_fault, 'prev_clip_id': Path(pv['video']).stem if pv else ''})
with open(ROOT / 'serve_context.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print(Counter((o['end_type'][:6], o['serve_type(주석)'], o['prev_clip_is_first_serve_fault_same_score'], o['pred_role']) for o in out))
tr = [json.loads(l) for l in open(R1 / 'data/train.jsonl')]
print('train 1-shot:', Counter((r['target']['point_winner'] == r['target']['server']) for r in tr if r['target']['shot_count'] == 1))
