"""데이터 선정·경기 단위 분할 → data/{train,val,test}.jsonl, data/split.json, data/distribution.json, data/download_list.txt
- train JSON 182경기 → val 18경기(대회×성별 층화, seed 42) / train 164경기
- train: 경기당 최대 19개(일관성 검사 통과 랠리 중 무작위) ≈ 3,000
- val: 경기당 20개, test(공식 20경기): 경기당 20개 = 400 (최종 1회 평가용, 모델 선택 금지)
원본 파일은 읽기만 한다."""
import ast, collections as C, json, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
INT = ROOT.parent / 'tennisvl-integration-20261127'
sys.path.insert(0, str(HERE)); import labels as L  # noqa: E402
SEED = 42; N_VAL_MATCH = 18; CAP_TRAIN = 19; CAP_EVAL = 20


def tour(mid): return mid.split('-')[2]
def gender(mid): return mid.split('-')[1]


def load(split):
    out = C.defaultdict(list); why = C.Counter()
    for line in open(INT / f'meta/rallies_{split}.jsonl'):
        r = json.loads(line); t, w = L.target(r['meta']); why[w or 'kept'] += 1
        if t:
            ss = r['meta']['score_state']
            out[r['match_id']].append({'clip_id': Path(r['video']).stem, 'video': r['video'], 'match_id': r['match_id'], 'target': t,
                                       'server_name': ss['server'], 'returner_name': ss['returner'],
                                       'winner_name': ss['server'] if t['point_winner'] == t['server'] else ss['returner'],
                                       'commentary_en': r['commentary_en']})
    return out, why


def main():
    rng = random.Random(SEED)
    tr, why_tr = load('train'); te, why_te = load('test')
    matches = sorted(tr)
    strata = C.defaultdict(list)
    for m in matches: strata[(tour(m), gender(m))].append(m)
    # 층화: 각 층에서 비율대로(최소 1, 층이 2경기 이상일 때) 검증 경기 선택
    val = []
    for k in sorted(strata):
        ms = strata[k][:]; rng.shuffle(ms); q = round(len(ms) * N_VAL_MATCH / len(matches))
        if q == 0 and len(ms) >= 4: q = 1
        val += ms[:q]
    val = sorted(val); train_m = [m for m in matches if m not in val]
    assert not set(val) & set(train_m)

    def pick(pool, ms, cap):
        rows = []
        for m in ms:
            rs = pool[m][:]; rng.shuffle(rs); rows += rs[:cap]
        rng.shuffle(rows); return rows
    sets = {'train': pick(tr, train_m, CAP_TRAIN), 'val': pick(tr, val, CAP_EVAL), 'test': pick(te, sorted(te), CAP_EVAL)}
    # test 는 독립 기술형 주석도 붙인다(평가 전용)
    ts = json.load(open(INT / 'downloads/github/data/tennis_data_test_stats_.json')); desc = {}
    for item in ts:
        gs = [t['value'] for t in item['conversations'] if t['from'] == 'gpt']
        for v, g in zip(item['videos'], gs):
            if 'Metadata:' in g: desc[v] = ast.literal_eval(g.split('Metadata: ', 1)[1])
    raw_te = {json.loads(l)['video']: json.loads(l)['meta'] for l in open(INT / 'meta/rallies_test.jsonl')}
    for r in sets['test']:
        d = desc.get(r['video']); r['target_desc'] = L.desc_truth(d, raw_te[r['video']]) if d else None
    (ROOT / 'data').mkdir(exist_ok=True)
    for k, rows in sets.items():
        (ROOT / f'data/{k}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    (ROOT / 'data/download_list.txt').write_text('\n'.join(r['video'] for k in sets for r in sets[k]))

    def dist(rows):
        t = [r['target'] for r in rows]
        return {'n': len(rows), 'matches': len({r['match_id'] for r in rows}),
                'tournament': dict(C.Counter(tour(r['match_id']) for r in rows)), 'gender': dict(C.Counter(gender(r['match_id']) for r in rows)),
                **{k: dict(sorted(C.Counter(x[k] for x in t).items(), key=lambda kv: str(kv[0]))) for k in L.KEYS},
                'server_wins': sum(x['point_winner'] == x['server'] for x in t),
                'top_players': C.Counter(p for r in rows for p in (r['server_name'], r['returner_name'])).most_common(10)}
    info = {'seed': SEED, 'val_matches': val, 'train_matches': train_m, 'test_matches': sorted(te), 'caps': {'train': CAP_TRAIN, 'eval': CAP_EVAL},
            'exclusion_reasons_train_all': dict(why_tr), 'exclusion_reasons_test_all': dict(why_te),
            'match_overlap': {'train_val': len(set(train_m) & set(val)), 'train_test': len(set(train_m) & set(te)), 'val_test': len(set(val) & set(te))},
            'af_za_overlap': 'TennisVL 202경기 모두 그랜드슬램 — ATP Finals(AF·ZA) 0경기',
            'label_reliability_on_test_vs_desc': 'server 1.000 · shot_count 0.894(MAE 0.14) · last_shot 0.927 · end_phase 0.981 · point_winner 0.930 (n=3,125, 일관성 필터 후)'}
    (ROOT / 'data/split.json').write_text(json.dumps(info, ensure_ascii=False, indent=1))
    (ROOT / 'data/distribution.json').write_text(json.dumps({k: dist(v) for k, v in sets.items()}, ensure_ascii=False, indent=1))
    print(json.dumps({k: dist(v) for k, v in sets.items()}, ensure_ascii=False, indent=1)); print(info['match_overlap'], len(val), len(train_m))


if __name__ == '__main__':
    main()
