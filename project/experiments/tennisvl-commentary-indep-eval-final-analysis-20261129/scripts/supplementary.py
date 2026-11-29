"""보조(사전 등록 외, 기술·탐색) 분석. 원본 로그·manifest 읽기 전용. 사전 등록 판정은 prereg_output/analysis.json 만 사용.
- 1단계: (평가자, 항목) version 1 — 사전 등록과 같음. 2단계: 최신 저장본 — 사전 등록과 같음.
- 모든 CI는 항목 단위 부트스트랩(B=20000, seed 7, 평가자 평균 후 재표집) → 324 응답을 독립 표본으로 취급하지 않음.
- 개발용 검증 340 결과는 읽지 않음."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import csv, json, math, random, sys
from collections import Counter, defaultdict
from pathlib import Path
E = Path((_WS + '/tennis-commentary/experiments/tennisvl-commentary-bridge-v3_1-20261128/independent_eval'))
O = Path(__file__).resolve().parent.parent; T = O / 'tables'
M = json.loads((E / 'manifest.json').read_text()); IT = {e['item_id']: e for e in M['items']}; ITEMS = list(IT)
RATERS = ['R1', 'R2', 'R3']; V = ('v2', 'v3_1')
SHORT = {'n1', 'n2', 'n2s'}
grp = lambda i: '1–2구' if IT[i]['stratum'].split('/')[0] in SHORT else '3구 이상'

def load(rid):
    first1, last1, last2 = {}, {}, {}
    for l in open(E / 'results' / f'{rid}_log.jsonl'):
        j = json.loads(l)
        if j['stage'] == 1:
            if j['version'] == 1: first1[j['item_id']] = j
            last1[j['item_id']] = j
        else: last2[j['item_id']] = j
    return first1, last1, last2

def tov(rid, iid, j, keys):
    a = M['assignment'][rid]['A_is'][iid]; b = 'v3_1' if a == 'v2' else 'v2'; o = {}
    for k in keys: o[(a, k)] = j[f'A_{k}']; o[(b, k)] = j[f'B_{k}']
    if 'preference' in j: o['pref'] = {'A': a, 'B': b}.get(j['preference'], '동률')
    o['memo'] = j.get('memo', ''); o['A_is'] = a
    return o

L = {r: load(r) for r in RATERS}
D1 = {r: {i: tov(r, i, L[r][0][i], ('natural', 'broadcast')) for i in ITEMS} for r in RATERS}
D1last = {r: {i: tov(r, i, L[r][1][i], ('natural', 'broadcast')) for i in ITEMS} for r in RATERS}
D2 = {r: {i: tov(r, i, L[r][2][i], ('winner', 'server', 'count', 'misleading')) for i in ITEMS} for r in RATERS}

def boot(d, B=20000, seed=7):
    rg = random.Random(seed); n = len(d)
    ms = sorted(sum(d[rg.randrange(n)] for _ in range(n)) / n for _ in range(B)); return (round(ms[int(.025 * B)], 3), round(ms[int(.975 * B) - 1], 3))

def binom_two(k, n):
    if n == 0: return 1.0
    lp = lambda i: math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)
    pk = lp(k); return min(1.0, sum(math.exp(lp(i)) for i in range(n + 1) if lp(i) <= pk + 1e-9))

PS = {'v3_1': 1, 'v2': -1, '동률': 0}
def summarize(items, raters, D=D1, label=''):
    out = {'label': label, 'n_items': len(items), 'n_raters': len(raters)}
    for m in ('natural', 'broadcast'):
        d = [sum(int(D[r][i][('v3_1', m)]) - int(D[r][i][('v2', m)]) for r in raters) / len(raters) for i in items]
        out[f'{m}_v2'] = round(sum(int(D[r][i][('v2', m)]) for r in raters for i in items) / (len(items) * len(raters)), 3)
        out[f'{m}_v3_1'] = round(sum(int(D[r][i][('v3_1', m)]) for r in raters for i in items) / (len(items) * len(raters)), 3)
        out[f'{m}_diff'] = round(sum(d) / len(d), 3); out[f'{m}_ci95'] = boot(d)
    pc = Counter(D[r][i]['pref'] for r in raters for i in items)
    out['pref_v3_1'], out['pref_v2'], out['pref_tie'] = pc['v3_1'], pc['v2'], pc['동률']
    ps = [sum(PS[D[r][i]['pref']] for r in raters) / len(raters) for i in items]
    out['pref_score_item_mean(+1=v3.1,-1=v2)'] = round(sum(ps) / len(ps), 3); out['pref_score_ci95'] = boot(ps)
    out['pref_sign_test_p_pooled(사전등록식)'] = float(f"{binom_two(min(pc['v3_1'], pc['v2']), pc['v3_1'] + pc['v2']):.3g}")
    md = [sum((D2[r][i][('v3_1', 'misleading')] == '있음') - (D2[r][i][('v2', 'misleading')] == '있음') for r in raters) / len(raters) for i in items]
    for v in V: out[f'misleading_rate_{v}'] = round(sum(D2[r][i][(v, 'misleading')] == '있음' for r in raters for i in items) / (len(items) * len(raters)), 3)
    out['misleading_diff(v3_1-v2)'] = round(sum(md) / len(md), 3); out['misleading_diff_ci95'] = boot(md)
    for k in ('winner', 'server', 'count'):
        for v in V: out[f'{k}_틀림_{v}'] = sum(D2[r][i][(v, k)] == '틀림' for r in raters for i in items)
    return out

R = {}
R['all'] = summarize(ITEMS, RATERS, label='전체')
R['by_rater'] = [summarize(ITEMS, [r], label=r) for r in RATERS]
R['by_length'] = [summarize([i for i in ITEMS if grp(i) == g], RATERS, label=g) for g in ('1–2구', '3구 이상')]
strata = sorted({IT[i]['stratum'] for i in ITEMS})
R['by_stratum'] = [summarize([i for i in ITEMS if IT[i]['stratum'] == s], RATERS, label=s) for s in strata]
# 민감도
R['sensitivity'] = [summarize(ITEMS, RATERS, D=D1last, label='1단계 최종 저장본 사용(E103 등 재저장 반영)'),
                    summarize([i for i in ITEMS if i != 'E103'], RATERS, label='E103 제외'),
                    summarize(ITEMS, ['R2', 'R3'], label='R1 제외(저장 버그 영향 평가자)')]
# 일치도 보조
def kripp(units):
    vals = [v for u in units.values() if len(u) >= 2 for v in u]; n = len(vals)
    Do = sum(sum((a - b) ** 2 for x, a in enumerate(u) for y, b in enumerate(u) if x != y) / (len(u) - 1) for u in units.values() if len(u) >= 2) / n
    De = sum((a - b) ** 2 for x, a in enumerate(vals) for y, b in enumerate(vals) if x != y) / (n * (n - 1)); return round(1 - Do / De, 3)
def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y); sx = math.sqrt(sum((a - mx) ** 2 for a in x)); sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return round(sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy), 3) if sx and sy else None
AG = {}
for m in ('natural', 'broadcast'):
    AG[f'{m}_score_distribution'] = {r: dict(sorted(Counter(D1[r][i][(v, m)] for i in ITEMS for v in V).items())) for r in RATERS}
    AG[f'{m}_alpha_per_version'] = {v: kripp({i: [int(D1[r][i][(v, m)]) for r in RATERS] for i in ITEMS}) for v in V}
    AG[f'{m}_alpha_on_item_diff(v3_1-v2)'] = kripp({i: [int(D1[r][i][('v3_1', m)]) - int(D1[r][i][('v2', m)]) for r in RATERS] for i in ITEMS})
    AG[f'{m}_pairwise_pearson_item_diff'] = {f'{a}-{b}': pearson([int(D1[a][i][('v3_1', m)]) - int(D1[a][i][('v2', m)]) for i in ITEMS], [int(D1[b][i][('v3_1', m)]) - int(D1[b][i][('v2', m)]) for i in ITEMS]) for a, b in (('R1', 'R2'), ('R1', 'R3'), ('R2', 'R3'))}
AG['pref_exact_agreement_all3'] = sum(len({D1[r][i]['pref'] for r in RATERS}) == 1 for i in ITEMS)
AG['pref_majority_by_item'] = dict(Counter((lambda c: c.most_common(1)[0][0] if c.most_common(1)[0][1] >= 2 else '불일치')(Counter(D1[r][i]['pref'] for r in RATERS)) for i in ITEMS))
AG['natural_ceiling_share_5'] = {v: round(sum(D1[r][i][(v, 'natural')] == '5' for r in RATERS for i in ITEMS) / 324, 3) for v in V}
AG['stage2_AB_same_judgment_share'] = {k: round(sum(D2[r][i][('v2', k)] == D2[r][i][('v3_1', k)] for r in RATERS for i in ITEMS) / 324, 3) for k in ('winner', 'server', 'count', 'misleading')}
R['agreement_supplementary'] = AG
# 템플릿별(탐색)
tb = defaultdict(list)
for i in ITEMS: tb[(IT[i]['v2_template'], IT[i]['v3_1_template'])].append(i)
rows = []
for (t2, t3), its in sorted(tb.items(), key=lambda x: -len(x[1])):
    d = [sum(int(D1[r][i][('v3_1', 'natural')]) - int(D1[r][i][('v2', 'natural')]) for r in RATERS) / 3 for i in its]
    rows.append({'n_items': len(its), 'natural_diff(v3_1-v2)': round(sum(d) / len(d), 3), 'v2_template': t2, 'v3_1_template': t3, 'strata': ' '.join(sorted({IT[i]['stratum'] for i in its}))})
with open(T / 'template_breakdown_exploratory.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
# 사례(사실 '틀림' / 오해 소지 '있음')
cases = []
for i in ITEMS:
    for r in RATERS:
        j = D2[r][i]
        for v in V:
            flags = [k for k in ('winner', 'server', 'count') if j[(v, k)] == '틀림'] + (['misleading'] if j[(v, 'misleading')] == '있음' else [])
            unk = [k for k in ('winner', 'server', 'count') if j[(v, k)] == '확인 불가']
            if flags or unk:
                cases.append({'item_id': i, 'stratum': IT[i]['stratum'], 'rater': r, 'version': v, '틀림/오해': ' '.join(flags), '확인불가': ' '.join(unk),
                              'text': IT[i]['texts'][v], 'input_label': json.dumps(IT[i]['input_label'], ensure_ascii=False), 'memo(2단계)': j['memo'].replace('\n', ' / ')})
with open(T / 'factual_and_misleading_cases.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, cases[0].keys()); w.writeheader(); w.writerows(cases)
# 항목별 오해 소지 차이(한 버전만 '있음' 인 경우)
mis = []
for i in ITEMS:
    a = sum(D2[r][i][('v2', 'misleading')] == '있음' for r in RATERS); b = sum(D2[r][i][('v3_1', 'misleading')] == '있음' for r in RATERS)
    if a != b: mis.append({'item_id': i, 'stratum': IT[i]['stratum'], 'v2_있음(평가자수)': a, 'v3_1_있음(평가자수)': b, 'v2_text': IT[i]['texts']['v2'], 'v3_1_text': IT[i]['texts']['v3_1'],
                           'memos': ' | '.join(f"{r}: {D2[r][i]['memo']}" for r in RATERS if D2[r][i]['memo']).replace('\n', ' / ')})
with open(T / 'misleading_discordant_items.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, mis[0].keys()); w.writeheader(); w.writerows(mis)
R['n_case_rows'] = len(cases); R['n_misleading_discordant_items'] = len(mis)
# 항목별 1단계(평가자 평균) — 비교표 원자료
with open(T / 'item_level_stage1.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['item_id', 'stratum', 'group', 'v2_natural_mean', 'v3_1_natural_mean', 'natural_diff', 'v2_broadcast_mean', 'v3_1_broadcast_mean', 'pref_v2', 'pref_v3_1', 'pref_tie', 'v2_text', 'v3_1_text'])
    for i in ITEMS:
        g = lambda v, m: round(sum(int(D1[r][i][(v, m)]) for r in RATERS) / 3, 3); pc = Counter(D1[r][i]['pref'] for r in RATERS)
        w.writerow([i, IT[i]['stratum'], grp(i), g('v2', 'natural'), g('v3_1', 'natural'), round(g('v3_1', 'natural') - g('v2', 'natural'), 3), g('v2', 'broadcast'), g('v3_1', 'broadcast'), pc['v2'], pc['v3_1'], pc['동률'], IT[i]['texts']['v2'], IT[i]['texts']['v3_1']])
# 1단계 메모는 없음(1단계 폼에 메모 없음). 2단계 메모 키워드(탐색)
memos = [(r, i, D2[r][i]['memo']) for r in RATERS for i in ITEMS if D2[r][i]['memo'].strip()]
KW = ['선수', '입니다', '가져갑니다', '더블폴트', '위너', '아웃', '네트', '에이스', '리턴', '서브 포인트', '구 만에', '랠리', '어색', '자연스러']
R['memo_stage2'] = {'n_memos': len(memos), 'by_rater': dict(Counter(r for r, _, _ in memos)), 'keyword_counts': {k: sum(k in m for _, _, m in memos) for k in KW}}
with open(T / 'stage2_memos.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['rater', 'item_id', 'stratum', 'memo', 'v2_text', 'v3_1_text'])
    for r, i, m in memos: w.writerow([r, i, IT[i]['stratum'], m.replace('\n', ' / '), IT[i]['texts']['v2'], IT[i]['texts']['v3_1']])
def flat(rows, name):
    keys = list(rows[0].keys())
    with open(T / name, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(keys); [w.writerow([json.dumps(x[k], ensure_ascii=False) if isinstance(x[k], (list, tuple)) else x[k] for k in keys]) for x in rows]
flat([R['all']] + R['by_length'], 'v2_vs_v3_1_comparison.csv'); flat(R['by_rater'], 'per_rater.csv'); flat(R['by_length'] + R['by_stratum'], 'by_length_and_stratum.csv'); flat([R['all']] + R['sensitivity'], 'sensitivity.csv')
(O / 'supplementary_results.json').write_text(json.dumps(R, ensure_ascii=False, indent=1)); print(json.dumps({k: R[k] for k in ('all', 'by_rater', 'by_length', 'sensitivity', 'agreement_supplementary', 'memo_stage2', 'n_case_rows', 'n_misleading_discordant_items')}, ensure_ascii=False, indent=0))
