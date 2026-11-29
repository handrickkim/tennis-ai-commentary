"""탐색(사전 등록 외): (1) 사실 '틀림' 항목 요약 (2) v3.1 문장 형식 특징별 자연스러움 차이. 원본 읽기 전용."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import csv, json, re
from collections import Counter, defaultdict
from pathlib import Path
O = Path(__file__).resolve().parent.parent; T = O / 'tables'
E = Path((_WS + '/tennis-commentary/experiments/tennisvl-commentary-bridge-v3_1-20261128/independent_eval'))
IT = {e['item_id']: e for e in json.loads((E / 'manifest.json').read_text())['items']}
rows = list(csv.DictReader(open(T / 'factual_and_misleading_cases.csv')))
fx = defaultdict(lambda: defaultdict(set)); memo = defaultdict(dict)
for r in rows:
    if r['version'] != 'v2': continue          # 사실 판단은 A/B 동일 → v2 행만 세면 항목·평가자 단위
    for k in r['틀림/오해'].split():
        if k != 'misleading': fx[r['item_id']][k].add(r['rater'])
    if r['memo(2단계)']: memo[r['item_id']][r['rater']] = r['memo(2단계)']
out = []
for i, d in sorted(fx.items(), key=lambda x: -max(len(s) for s in x[1].values())):
    out.append({'item_id': i, 'stratum': IT[i]['stratum'], **{f'{k}_틀림_평가자': ' '.join(sorted(d.get(k, set()))) for k in ('winner', 'server', 'count')},
                'max_raters_agree': max(len(s) for s in d.values()), 'input_label': json.dumps(IT[i]['input_label'], ensure_ascii=False), 'players': json.dumps(IT[i]['players'], ensure_ascii=False),
                'v2_text': IT[i]['texts']['v2'], 'v3_1_text': IT[i]['texts']['v3_1'], 'memos': ' | '.join(f'{a}: {b}' for a, b in memo[i].items())})
with open(T / 'factual_wrong_items_summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, out[0].keys()); w.writeheader(); w.writerows(out)
print('items with any 틀림:', len(out), '| agree>=2:', sum(o['max_raters_agree'] >= 2 for o in out), '| agree=3:', sum(o['max_raters_agree'] == 3 for o in out))
for o in out[:12]: print(o['item_id'], o['stratum'], o['winner_틀림_평가자'] or '-', o['server_틀림_평가자'] or '-', o['count_틀림_평가자'] or '-', '|', o['v2_text'], '|', o['memos'][:160])
# 형식 특징
il = {r['item_id']: float(r['natural_diff']) for r in csv.DictReader(open(T / 'item_level_stage1.csv'))}
F = {'느낌표(!)': lambda t: '!' in t, '문장 시작이 이름+쉼표': lambda t: bool(re.match(r'^[A-Z][^ ,]*(?: [A-Z][^ ,]*)*, ', t)), "'승부가 납니다' 포함": lambda t: '승부가 납니다' in t, '두 문장 이상': lambda t: t.count('. ') + t.count('! ') >= 1}
fr = []
for name, fn in F.items():
    a = [il[i] for i in IT if fn(IT[i]['texts']['v3_1'])]; b = [il[i] for i in IT if not fn(IT[i]['texts']['v3_1'])]
    fr.append({'v3_1 특징': name, 'n_있음': len(a), 'diff_있음': round(sum(a) / len(a), 3) if a else None, 'n_없음': len(b), 'diff_없음': round(sum(b) / len(b), 3) if b else None})
with open(T / 'v3_1_surface_features_exploratory.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fr[0].keys()); w.writeheader(); w.writerows(fr)
for x in fr: print(x)
