"""보조 분석(검증 340, 평가 전용 — 학습 규칙·체크포인트 선택에 쓰지 않음):
(1) 점수 전이 C 를 검증 클립에도 계산(같은 decompose 함수) → 원본 라벨 = C 인 '일치 부분집합'에서 지표
(2) 포인트 전 점수 상황(일반/게임포인트/듀스/AD/타이브레이크)별 정확도 — 일치 부분집합 안에서만
(3) s2/epoch1·2 vs r1/epoch2 쌍대 부트스트랩(10,000, seed 0) + McNemar (전체·일치 부분집합)
출력: results/compare/val_subsets.json"""
import json, math, random, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent; R1 = EXP / 'tennisvl-qlora-20261128'
sys.path.insert(0, str(EXP / 'tennisvl-decomposed-20261128/scripts')); import decompose as D  # noqa: E402
SYS = ['r1/epoch2', 's2/epoch1', 's2/epoch2']
def f(s): return (ROOT if s.startswith('s2') else R1) / f"results/eval/tvl_val__{s.replace('/', '-')}.jsonl"
P = {s: {json.loads(l)['id']: json.loads(l) for l in open(f(s))} for s in SYS}
val = {json.loads(l)['clip_id']: json.loads(l) for l in open(R1 / 'data/val.jsonl')}
sp = json.loads((R1 / 'data/split.json').read_text()); VA = set(sp['val_matches']); bym = defaultdict(dict); raw = {}
for l in open(D.INT / 'meta/rallies_train.jsonl'):
    r = json.loads(l)
    if r['match_id'] in VA: bym[r['match_id']][r['turn']] = r; raw[Path(r['video']).stem] = r
info = {}
for c, v in val.items():
    r = raw[c]; nx = bym[r['match_id']].get(r['turn'] + 1)
    w, st = D.score_winner(r['meta'], nx['meta']) if nx else (None, 'last_turn')
    Cr = None if w is None else ('server' if w == r['meta']['score_state']['server'] else 'returner')
    g = v['target']; gr = 'server' if g['point_winner'] == g['server'] else 'returner'
    s = D.state(r['meta']); p = {s['S'][2], s['R'][2]}
    sit = 'tiebreak' if s['S'][1] == s['R'][1] >= 6 else 'deuce' if p == {'40'} else 'AD' if 'AD' in p else 'game_point' if '40' in p else 'other'
    info[c] = {'C': Cr, 'C_status': st, 'gold_role': gr, 'agree': Cr == gr if Cr else None, 'sit': sit}
res = {'C_status': dict(Counter(i['C_status'] for i in info.values())), 'gold_vs_C': dict(Counter(str(i['agree']) for i in info.values())),
       'gold_vs_C_by_situation': {k: dict(Counter(str(i['agree']) for i in info.values() if i['sit'] == k)) for k in ('other', 'game_point', 'deuce', 'AD', 'tiebreak')}}
rel = lambda r, w: None if w not in ('위쪽', '아래쪽') else ('server' if w == r['gold']['server'] else 'returner')
def metrics(s, ids):
    g = [info[i]['gold_role'] for i in ids]; p = [rel(P[s][i], (P[s][i].get('pred') or {}).get('point_winner')) for i in ids]
    out = {'n': len(ids), 'acc': round(sum(a == b for a, b in zip(g, p)) / len(ids), 4)}; f1 = []
    for l in ('server', 'returner'):
        tp = sum(a == l and b == l for a, b in zip(g, p)); fp = sum(a != l and b == l for a, b in zip(g, p)); fn = sum(a == l and b != l for a, b in zip(g, p))
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0; f1.append(2 * pr * rc / (pr + rc) if pr + rc else 0); out[f'{l}_recall'] = round(rc, 4)
    out['macro_f1'] = round(sum(f1) / 2, 4); out['pred_server_rate'] = round(sum(x == 'server' for x in p) / len(ids), 4); return out
ALL = sorted(val); CLEAN = [i for i in ALL if info[i]['agree']]
res['subset_sizes'] = {'all': len(ALL), 'gold_eq_C(일치 부분집합)': len(CLEAN), 'gold_ne_C': sum(info[i]['agree'] is False for i in ALL), 'C_undecided': sum(info[i]['agree'] is None for i in ALL)}
res['metrics_all'] = {s: metrics(s, ALL) for s in SYS}; res['metrics_clean'] = {s: metrics(s, CLEAN) for s in SYS}
res['by_situation_clean'] = {k: {s: metrics(s, [i for i in CLEAN if info[i]['sit'] == k]) for s in SYS} for k in ('other', 'game_point', 'deuce', 'AD') if any(info[i]['sit'] == k for i in CLEAN)}
res['by_situation_all_gold'] = {k: {s: metrics(s, [i for i in ALL if info[i]['sit'] == k])['acc'] for s in SYS} for k in ('other', 'game_point', 'deuce', 'AD') if any(info[i]['sit'] == k for i in ALL)}
def paired(a, b, ids, B=10000):
    rng = random.Random(0); d = {'macro_f1': [], 'acc': [], 'returner_recall': []}
    for _ in range(B):
        s = [rng.choice(ids) for _ in ids]; ma, mb = metrics(a, s), metrics(b, s)
        for k in d: d[k].append(mb[k] - ma[k])
    pt_a, pt_b = metrics(a, ids), metrics(b, ids); out = {}
    for k, v in d.items():
        v.sort(); out[k] = {'diff': round(pt_b[k] - pt_a[k], 4), 'ci95': [round(v[int(B * .025)], 4), round(v[int(B * .975)], 4)], 'P(diff>0)': round(sum(x > 0 for x in v) / B, 3)}
    ok = lambda s, i: rel(P[s][i], (P[s][i].get('pred') or {}).get('point_winner')) == info[i]['gold_role']
    b01 = sum(ok(a, i) and not ok(b, i) for i in ids); b10 = sum(ok(b, i) and not ok(a, i) for i in ids); n = b01 + b10
    out['mcnemar'] = {'base_only_correct': b01, 'new_only_correct': b10, 'exact_p': round(min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b01, b10) + 1)) / 2 ** n), 4) if n else 1.0}
    return out
res['paired_vs_r1e2'] = {f'{s}|{scope}': paired('r1/epoch2', s, ids) for s in ('s2/epoch1', 's2/epoch2') for scope, ids in (('all', ALL), ('clean', CLEAN))}
(ROOT / 'results/compare').mkdir(parents=True, exist_ok=True)
(ROOT / 'results/compare/val_subsets.json').write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False, indent=1))
