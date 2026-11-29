_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import json, hashlib, sys
from collections import Counter, defaultdict
from pathlib import Path
H = Path((_WS + '/tennis-commentary/experiments/tennisvl-commentary-bridge-v3_1-20261128/independent_eval'))
M = json.loads((H/'manifest.json').read_text()); FZ = json.loads((H/'FROZEN.json').read_text())
ITEMS = [e['item_id'] for e in M['items']]; IS = set(ITEMS)
SC = {'1','2','3','4','5'}; F3 = {'맞음','틀림','확인 불가'}; YN = {'있음','없음'}
K1 = ['A_natural','B_natural','A_broadcast','B_broadcast','preference']
K2 = ['A_winner','A_server','A_count','B_winner','B_server','B_count','A_misleading','B_misleading']
def content(j, st): return tuple(j.get(k) for k in (K1 if st == 1 else K2)) + (j.get('memo',''),)
out = {'manifest_sha_ok': hashlib.sha256((H/'manifest.json').read_bytes()).hexdigest() == FZ['manifest_sha256'], 'n_items': len(ITEMS)}
for rid in ('R1', 'R2', 'R3'):
    p = H/'results'/f'{rid}_log.jsonl'
    if not p.exists(): out[rid] = {'log_exists': False}; continue
    recs = [json.loads(l) for l in open(p)]
    R = {'records': len(recs), 'bad_rater': sum(j['rater'] != rid for j in recs),
         'bad_manifest_sha': sum(j['manifest_sha256'] != FZ['manifest_sha256'] for j in recs),
         'unknown_item': sum(j['item_id'] not in IS for j in recs),
         'A_is_hidden_nonnull': sum(j.get('A_is_hidden') is not None for j in recs)}
    by = defaultdict(list)
    for j in recs: by[(j['item_id'], j['stage'])].append(j)
    for st in (1, 2):
        keys = K1 if st == 1 else K2
        have = [i for i in ITEMS if (i, st) in by]
        R[f's{st}_items'] = len(have); R[f's{st}_missing'] = [ (ITEMS.index(i), i) for i in ITEMS if (i, st) not in by]
        bad_val = 0; ver_gap = 0; conflict = []; dup = 0; v1n = Counter()
        for i in have:
            L = by[(i, st)]
            for j in L:
                for k in keys:
                    v = j.get(k); ok = (v in SC if 'natural' in k or 'broadcast' in k else v in {'A','B','동률'} if k == 'preference' else v in F3 if k[2:] in ('winner','server','count') else v in YN)
                    bad_val += not ok
            vs = [j['version'] for j in L]
            v1n[sum(v == 1 for v in vs)] += 1
            if vs != list(range(1, len(vs)+1)): ver_gap += 1
            cs = {content(j, st) for j in L}
            if len(cs) > 1: conflict.append((i, len(L), len(cs)))
            dup += len(L) - 1
        R[f's{st}_invalid_values'] = bad_val; R[f's{st}_items_by_v1count'] = dict(v1n)
        R[f's{st}_version_seq_irregular'] = ver_gap; R[f's{st}_dup_records'] = dup
        R[f's{st}_items_with_dup'] = sum(len(by[(i, st)]) > 1 for i in have)
        R[f's{st}_items_conflicting_content'] = len(conflict); R[f's{st}_conflict_detail'] = conflict[:15]
    R['s1_after_video_records'] = sum(j['stage'] == 1 and j['after_video'] for j in recs)
    R['s1_v1_after_video'] = sum(j['stage'] == 1 and j['version'] == 1 and j['after_video'] for j in recs)
    # stage2 저장이 그 항목 1단계 v1 이후인가(서버 강제 확인)
    s1t = {i: by[(i,1)][0]['saved_at'] for i in ITEMS if (i,1) in by}
    R['s2_before_s1'] = sum(1 for i in ITEMS if (i,2) in by and (i not in s1t or by[(i,2)][0]['saved_at'] < s1t[i]))
    R['saved_at_range'] = [min(j['saved_at'] for j in recs), max(j['saved_at'] for j in recs)]
    R['time_nonmonotonic'] = sum(a['saved_at'] > b['saved_at'] for a, b in zip(recs, recs[1:]))
    out[rid] = R
print(json.dumps(out, ensure_ascii=False, indent=1))
