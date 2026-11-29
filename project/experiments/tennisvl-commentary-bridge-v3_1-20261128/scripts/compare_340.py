"""검증 340 저장 예측(r1/epoch2)에서 v2 / v3 / v3.1 표현 변화·사실 보존 확인 (CPU). **개발용 점검 — 독립 평가 아님**(검증 340은 v3 개발에 사용됨).
입력 구성·경기 내 순서는 ../tennisvl-commentary-bridge-v3-20261128/compare_v2_v3.py 와 동일(그 파일은 실행 시 결과를 덮어쓰므로 import 하지 않고 같은 함수를 복사).
출력: results/compare_340.json, results/outputs_340.jsonl, results/changed_examples.csv"""
import csv, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent
sys.path.insert(0, str(ROOT)); import bridge_v3_1 as M31  # noqa: E402
sys.path.insert(0, str(EXP / 'tennisvl-commentary-bridge-v3-20261128')); import bridge_v3 as M3  # noqa: E402
V2, BR = M3.V2, M3.BR
PRED = EXP / 'tennisvl-qlora-20261128/results/eval/tvl_val__r1-epoch2.jsonl'
META = {json.loads(l)['clip_id']: json.loads(l) for l in open(EXP / 'tennisvl-qlora-20261128/data/val.jsonl')}
OLD = {(j['id'], j['variant']): j for j in map(json.loads, open(EXP / 'tennisvl-commentary-bridge-v3-20261128/results/v2_v3_outputs.jsonl'))}
OTHER = M3.OTHER


def players_map(cid, gs):
    m = META[cid]; sn = lambda f: (' '.join(f.split()[-2:]) if len(f.split()) > 2 and f.split()[-2].lower() in ('de', 'van', 'von', 'del', 'da', 'di', 'le') else f.split()[-1]) + ' 선수'
    return {gs: sn(m['server_name']), OTHER[gs]: sn(m['returner_name'])}


def make_input(p, players):
    inp = {'server': p.get('server'), 'point_winner': p.get('point_winner'), 'rally_count': p.get('shot_count'), 'last_shot': p.get('last_shot'),
           'serve_or_rally': p.get('end_phase'), 'players': players}
    if p.get('last_shot') in ('포핸드', '백핸드'): inp['uncertain'] = ['last_shot']
    return inp


R = [json.loads(l) for l in open(PRED)]; bym = defaultdict(list)
for r in R: bym[r['match_id']].append(r)
for k in bym: bym[k].sort(key=lambda r: int(r['id'].rsplit('_', 2)[-2]))
rows = []
for var in ('pos', 'name'):
    for mid in sorted(bym):
        prev3 = prev31 = None
        for r in bym[mid]:
            p = r['pred']; pl = {} if var == 'pos' else players_map(r['id'], r['gold']['server']); inp = make_input(p, pl)
            b2 = V2.bridge_v2(inp, seed_key=r['id'])
            b3 = M3.bridge_v3(inp, seed_key=r['id'], prev_template=prev3); prev3 = b3.get('template')
            b31 = M31.bridge_v3_1(inp, seed_key=r['id'], prev_template=prev31); prev31 = b31.get('template')
            o = OLD[(r['id'], var)]
            assert b2['text'] == o['v2']['text'] and b3['text'] == o['v3']['text'], 'v2/v3 재현 실패'
            forms = M3.name_forms(M3.display_names(pl, p['server']))
            rows.append({'id': r['id'], 'match_id': mid, 'variant': var, 'pred': p, 'gold': r['gold'], 'clean': b2['clean'],
                         'v2': b2['text'], 'v3': b3['text'], 'v3_1': b31['text'], 'v3_tmpl': b3.get('template'), 'v3_1_tmpl': b31.get('template'),
                         'v3_1_verdict': b31['check']['verdict'], 'v3_1_fallback': 'replaced_after' in b31['check'],
                         'c3': M3.read_claims_v3(b3['text'], forms), 'c31': M3.read_claims_v3(b31['text'], forms), 'sit': b31.get('situation')})


def lint(t):
    return M31.style_lint(t)


S = {'note': '검증 340은 v3 개발에 쓰인 자료 — 표현 변화·사실 보존 점검용이며 독립 성능 평가가 아님.'}
for var in ('pos', 'name'):
    rs = [x for x in rows if x['variant'] == var]; N = len(rs); d = {}
    fact = lambda c: (c['server'], c['winner'], c['count'])
    d['v3_1_check_pass'] = sum(x['v3_1_verdict'] == 'pass' for x in rs); d['v3_1_fallback'] = sum(x['v3_1_fallback'] for x in rs)
    d['facts_v3_1_eq_pred'] = sum(fact(x['c31']) == (x['clean']['server'], x['clean']['point_winner'], (x['clean']['rally_count'], x['clean']['rally_count'] == 12)) for x in rs)
    d['facts_v3_1_eq_v3'] = sum(fact(x['c31']) == fact(x['c3']) for x in rs)
    d['phase_conflict_v3_1'] = sum(1 for x in rs if x['c31']['phase'] and x['clean'].get('serve_or_rally') and x['c31']['phase'] != x['clean']['serve_or_rally'])
    d['winner_ok_vs_gold'] = {k: round(sum(x[c]['winner'] == x['gold']['point_winner'] for x in rs) / N, 3) for k, c in (('v3', 'c3'), ('v3_1', 'c31'))}
    for v in ('v2', 'v3', 'v3_1'):
        L = [lint(x[v]) for x in rs]
        d[v] = {'sentences_with_>1_comma': sum(l['max_commas_per_sentence'] > 1 for l in L), 'mean_commas': round(sum(l['total_commas'] for l in L) / N, 2),
                'power_words': dict(Counter(w for l in L for w in l['power_words'])), 'past_tense': sum(l['past_tense'] for l in L),
                'progress_verbs': sum(bool(l['progress_verbs']) for l in L), 'mean_chars': round(sum(len(x[v]) for x in rs) / N, 1),
                'distinct_texts': len({x[v] for x in rs}), 'seonsu_per_sentence': round(sum(x[v].count('선수') for x in rs) / N, 2),
                'rally_word_when_n>=3': f"{sum(l['rally_word'] for l, x in zip(L, rs) if (x['clean'].get('rally_count') or 0) >= 3)}/{sum((x['clean'].get('rally_count') or 0) >= 3 for x in rs)}",
                'implied_words(IMPLY+FINISH)': sum(any(w in x[v] for w in (*M3.IMPLY, *BR.FINISH_WORDS)) for x in rs)}
    pairs = [(a, b) for a, b in zip(rs, rs[1:]) if a['match_id'] == b['match_id']]
    d['consecutive_same_template'] = {'v3': sum(a['v3_tmpl'] == b['v3_tmpl'] for a, b in pairs), 'v3_1': sum(a['v3_1_tmpl'] == b['v3_1_tmpl'] for a, b in pairs), 'pairs': len(pairs)}
    d['v3_1_templates_used'] = len({x['v3_1_tmpl'] for x in rs}); d['changed_v3_to_v3_1'] = sum(x['v3'] != x['v3_1'] for x in rs)
    # 정보 전달(요구 5): 3구 이상에서 '랠리/공방' 미명시 문장이 정보(국면)를 잃는가 — 문장 속 타구 수로 국면이 결정되는지
    miss = [x for x in rs if (x['clean'].get('rally_count') or 0) >= 3 and not lint(x['v3_1'])['rally_word']]
    d['n>=3_without_rally_word_v3_1'] = {'count': len(miss), 'count_stated_in_all': all(x['c31']['count'] for x in miss),
                                         'phase_derivable_from_count': all(x['c31']['count'][0] >= 3 for x in miss),
                                         'rule': 'BR.validate 는 3구 이상 + 서브 종료를 충돌로 버림 → 3구 이상이면 항상 랠리 종료(정보 손실 없음)'}
    S[var] = d
(ROOT / 'results/compare_340.json').write_text(json.dumps(S, ensure_ascii=False, indent=1))
with open(ROOT / 'results/outputs_340.jsonl', 'w') as f:
    for x in rows: f.write(json.dumps(x, ensure_ascii=False) + '\n')
# 바뀐 예(name 변형): 상황별 2개씩
nm = [x for x in rows if x['variant'] == 'name' and x['v3'] != x['v3_1']]; g = defaultdict(list)
for x in nm: g[x['sit']].append(x)
with open(ROOT / 'results/changed_examples.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['situation', 'clip_id', 'v2', 'v3', 'v3_1', '사실(v3=v3.1)'])
    for s in sorted(g):
        for x in g[s][:2]: w.writerow([s, x['id'], x['v2'], x['v3'], x['v3_1'], (x['c3']['server'], x['c3']['winner'], x['c3']['count']) == (x['c31']['server'], x['c31']['winner'], x['c31']['count'])])
print(json.dumps(S, ensure_ascii=False, indent=1))
