"""Pre-run checks for the official test (CPU, read-only on existing files).
Writes: data/test.jsonl (380 = official 400 minus the pre-registered excluded match), runs/r1 symlink, results/precheck.json"""
import hashlib, json, os, re, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
X = HERE.parent; R1 = X / 'tennisvl-qlora-20261128'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
out = {'at_kst': os.popen("TZ=Asia/Seoul date '+%F %T'").read().strip()}

split = json.load(open(R1 / 'data/split.json'))
excl = split['final_test_exclusions']; out['final_test_exclusions'] = excl
test400 = rd(R1 / 'data/test.jsonl'); train = rd(R1 / 'data/train.jsonl'); val = rd(R1 / 'data/val.jsonl')
test380 = [r for r in test400 if r['match_id'] not in excl['matches']]
out['counts'] = {'test_jsonl_rows': len(test400), 'excluded_rows': len(test400) - len(test380), 'test_final': len(test380),
                 'test_matches_400': len({r['match_id'] for r in test400}), 'test_matches_380': len({r['match_id'] for r in test380}),
                 'train': len(train), 'val': len(val)}

# alignment problems must be exactly the excluded match
al = json.load(open(R1 / 'results/alignment_check.json'))
prob = [p for p in al.get('problems_first20', []) if p[0] == 'test']
out['alignment'] = {'test_stats': al['test'], 'test_problem_examples': len(prob),
                    'test_problem_matches': sorted(Counter(p[1].rsplit('_', 2)[0] for p in prob).items())}

# overlaps
man = json.load(open(R1 / 'data/frame_manifest.json'))['clips']
ids = {s: {r['clip_id'] for r in rows} for s, rows in (('train', train), ('val', val), ('test', test380))}
mids = {s: {r['match_id'] for r in rows} for s, rows in (('train', train), ('val', val), ('test', test380))}
vsha = {s: {man[c].get('video_sha256') or man[c].get('sha256') for c in ids[s]} - {None} for s in ids}
players = lambda m: set(re.sub(r'^\d{8}-[MW]-[^-]+-[^-]+-', '', m).split('-'))
pl = {s: set().union(*(players(m) for m in mids[s])) for s in mids}
out['overlap'] = {
    'clip_id': {'test_train': len(ids['test'] & ids['train']), 'test_val': len(ids['test'] & ids['val'])},
    'match_id': {'test_train': len(mids['test'] & mids['train']), 'test_val': len(mids['test'] & mids['val'])},
    'video_sha256': {'test_train': len(vsha['test'] & vsha['train']), 'test_val': len(vsha['test'] & vsha['val']),
                     'hashes_available': {s: len(v) for s, v in vsha.items()}},
    'players': {'test_players': len(pl['test']), 'also_in_train': len(pl['test'] & pl['train']), 'also_in_val': len(pl['test'] & pl['val']),
                'in_train_or_val': len(pl['test'] & (pl['train'] | pl['val'])),
                'test_only_players': sorted(pl['test'] - pl['train'] - pl['val'])},
    'test_clip_ids_unique': len(ids['test']) == len(test380),
    'all_test_clips_in_frame_manifest': all(c in man for c in ids['test']),
}
gold = Counter((r['target']['point_winner'] == r['target']['server']) for r in test380)
out['test_label_distribution'] = {'server_wins': gold[True], 'receiver_wins': gold[False],
                                  'end_phase': dict(Counter(r['target']['end_phase'] for r in test380)),
                                  'last_shot': dict(Counter(r['target']['last_shot'] for r in test380)),
                                  'has_gold_desc': sum(bool(r.get('target_desc')) for r in test380)}

# write the 380 input file (new file; original test.jsonl untouched) + read-only links
(HERE / 'data').mkdir(exist_ok=True); (HERE / 'runs').mkdir(exist_ok=True)
(HERE / 'data/test.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in test380))
for name in ('frame_manifest.json',):
    l = HERE / 'data' / name
    if not l.exists(): l.symlink_to(R1 / 'data' / name)
if not (HERE / 'runs/r1').exists(): (HERE / 'runs/r1').symlink_to(R1 / 'runs/r1')

files = {'evaluate.py': R1 / 'scripts/evaluate.py', 'train.py': R1 / 'scripts/train.py', 'labels.py': R1 / 'scripts/labels.py',
         'core3_fold.py': X / 'multimodal-core3-20261122/core3_fold.py', 'common.py': X / 'finetune-20261121-d9de859ba5/common.py',
         'bridge.py (v1, imported by v2)': X / 'commentary-bridge-tvl-20261128/bridge.py', 'bridge_v2.py': X / 'tennisvl-commentary-bridge-v2-20261128/bridge_v2.py',
         'adapter_model.safetensors (r1 epoch2)': R1 / 'runs/r1/adapters/epoch2/adapter_model.safetensors',
         'adapter_config.json (r1 epoch2)': R1 / 'runs/r1/adapters/epoch2/adapter_config.json', 'runs/r1/config.json': R1 / 'runs/r1/config.json',
         'data/test.jsonl (original 400)': R1 / 'data/test.jsonl', 'data/test.jsonl (this run, 380)': HERE / 'data/test.jsonl',
         'data/frame_manifest.json': R1 / 'data/frame_manifest.json', 'data/split.json': R1 / 'data/split.json',
         'val summary (reference)': R1 / 'results/eval/tvl_val__summary__base_f42_r1-epoch1_r1-epoch2.json',
         'val predictions r1 epoch2 (reference)': R1 / 'results/eval/tvl_val__r1-epoch2.jsonl'}
out['checksums'] = {k: {'path': str(v), 'sha256': sha(v)} for k, v in files.items()}
rep = json.load(open(R1 / 'runs/r1/training_report.json'))
exp_sha = [e['adapter']['sha256'] for e in rep['epochs'] if e['epoch'] == 2][0]
out['adapter_matches_training_report'] = exp_sha == out['checksums']['adapter_model.safetensors (r1 epoch2)']['sha256']
out['adapter_sha_in_training_report'] = exp_sha
(HERE / 'results').mkdir(exist_ok=True)
(HERE / 'results/precheck.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps({k: out[k] for k in ('counts', 'alignment', 'overlap', 'test_label_distribution', 'adapter_matches_training_report')}, ensure_ascii=False, indent=1))
