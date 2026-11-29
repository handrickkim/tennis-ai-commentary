"""E1 채점 — 예측(results/e1_za_predictions.json, 해시 확인) 저장 후 실행. 정답 = 육안 서브 표시등 줄 + ZA 라벨 server_position."""
import csv, hashlib, json
from pathlib import Path
HERE = Path(__file__).resolve().parent; EXP = HERE.parent
OPP = {'위쪽': '아래쪽', '아래쪽': '위쪽'}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
pred = HERE / 'results/e1_za_predictions.json'; assert sha(pred) == (HERE / 'results/e1_za_predictions.sha256').read_text().strip()
P = json.loads(pred.read_text())['points']; names = json.loads((HERE / 'config/za_match.json').read_text())['row_names']
truth = json.loads((HERE / 'results/e1_truth_visual.json').read_text())['serve_row']
G = {json.loads(l)['clip_id']: json.loads(l) for l in (EXP / 'za-adapt-20261125/data/view_za_split.jsonl').read_text().splitlines() if l.strip()}
rows = []
for r in P:
    g = G[r['point_id']]; tr = truth[r['point_id']]; srv = names[str(tr)]; oth = names['2' if tr == 1 else '1']
    gold = {g['server_position']: srv, OPP[g['server_position']]: oth}
    rows.append({'point_id': r['point_id'], 'dot_pred': r['serve_row'], 'dot_truth': tr, 'v3_server': r['v3_server'], 'v3_p_max': r['v3_p_max'],
                 'gold_server_pos': g['server_position'], 'pred_mapping': json.dumps(r['mapping'], ensure_ascii=False) if r['mapping'] else '판단불가',
                 'gold_mapping': json.dumps(gold, ensure_ascii=False), 'reasons': ';'.join(r['undecided_reasons']),
                 'correct': '' if not r['mapping'] else int(r['mapping'] == gold)})
with open(HERE / 'results/e1_za_vs_truth.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
dec = [x for x in rows if x['correct'] != '']
dots = [x for x in rows if x['dot_pred']]
s = {'n': len(rows), 'mapped(coverage)': len(dec), 'undecided': len(rows) - len(dec), 'undecided_rate': round(1 - len(dec) / len(rows), 4),
     'mapped_correct': sum(x['correct'] for x in dec), 'mapping_accuracy_on_mapped': round(sum(x['correct'] for x in dec) / len(dec), 4),
     'correct_over_all': round(sum(x['correct'] for x in dec) / len(rows), 4), 'wrong': [x['point_id'] for x in dec if x['correct'] == 0],
     'undecided_points': {x['point_id']: x['reasons'] for x in rows if x['correct'] == ''},
     'component': {'dot_read': len(dots), 'dot_correct': sum(x['dot_pred'] == x['dot_truth'] for x in dots),
                   'v3_server_correct': sum(x['v3_server'] == x['gold_server_pos'] for x in rows), 'v3_below_0.90': [x['point_id'] for x in rows if x['v3_p_max'] < 0.9]}}
(HERE / 'results/e1_summary.json').write_text(json.dumps(s, ensure_ascii=False, indent=1) + '\n'); print(json.dumps(s, ensure_ascii=False, indent=1))
for x in rows:
    if x['correct'] == '': print(x['point_id'], x['dot_truth'], x['v3_server'], x['gold_server_pos'], x['v3_p_max'], x['reasons'])
