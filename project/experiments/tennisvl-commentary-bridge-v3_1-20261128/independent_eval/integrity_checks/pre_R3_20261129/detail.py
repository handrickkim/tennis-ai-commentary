_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import json
from collections import defaultdict
from pathlib import Path
H = Path((_WS + '/tennis-commentary/experiments/tennisvl-commentary-bridge-v3_1-20261128/independent_eval'))
M = json.loads((H/'manifest.json').read_text())
print('assignment keys:', list(M['assignment']['R1'].keys()))
K = ['A_natural','B_natural','A_broadcast','B_broadcast','preference','A_winner','A_server','A_count','B_winner','B_server','B_count','A_misleading','B_misleading','memo']
for rid, targets in (('R1', [('E039',1),('E103',1),('E038',2),('E008',2),('E045',2),('E008',1),('E045',1)]), ('R2', [('E044',1),('E102',1),('E086',2),('E108',2)])):
    recs = [json.loads(l) for l in open(H/'results'/f'{rid}_log.jsonl')]
    order = M['assignment'][rid].get('order')
    by = defaultdict(list)
    for n, j in enumerate(recs): by[(j['item_id'], j['stage'])].append((n, j))
    for t in targets:
        L = by.get(t, []); pos = order.index(t[0]) + 1 if order else None
        print(rid, t, 'pos', pos, 'n', len(L))
        prev = None; seen = []
        for n, j in L:
            c = {k: j.get(k) for k in K if k in j}
            if c != prev:
                diff = {k: (prev.get(k), v) for k, v in c.items() if prev and prev.get(k) != v} if prev else 'first'
                print('   line', n+1, 'v', j['version'], j['saved_at'], 'after_video', j['after_video'], diff if prev else ('v1', {k:v for k,v in c.items() if k!='memo'}) if False else diff)
            prev = c
    if rid == 'R1':
        for a, b in zip(recs, recs[1:]):
            if a['saved_at'] > b['saved_at']: print('nonmono:', a['item_id'], a['stage'], a['version'], a['saved_at'], '->', b['item_id'], b['stage'], b['version'], b['saved_at'])
        # 수정(07:25) 이후 중복 저장
        post = [j for j in recs if j['saved_at'] >= '2026-11-28 07:25:03']
        d = defaultdict(int)
        for j in post: d[(j['item_id'], j['stage'])] += 1
        print('R1 records after fix:', len(post), 'items>1 after fix:', {k: v for k, v in d.items() if v > 1}, 'first post-fix', min((j['saved_at'] for j in post), default=None))
        same_sec = defaultdict(int)
        for j in post: same_sec[(j['item_id'], j['stage'], j['saved_at'])] += 1
        print('post-fix same-second multi:', {k:v for k,v in same_sec.items() if v>1})
