"""Collect every TennisVL clip ID referenced anywhere in past experiment files (read-only).
Raw metadata / zip index / this folder are excluded (they list all clips, not 'used' ones)."""
import json, re, os, collections as C
from pathlib import Path
X = Path(__file__).resolve().parents[2]
PAT = re.compile(rb'(20[12]\d{5}-[MW]-[A-Za-z_]+-[A-Za-z0-9]+-[A-Za-z_]+-[A-Za-z_]+?_\d+_\d+)')
SKIP_DIRS = {'addl-research-20261201', 'research-plan-20261201'}
SKIP_FILES = {'clips_zip_index.json', 'rallies_train.jsonl', 'rallies_test.jsonl', 'labels_train.jsonl', 'labels_test.jsonl', 'download.jsonl',
              'tennis_vl_test.json', 'tennis_data_test_stats_.json', 'tennis_data_train_stats_.json', 'match_list.json'}
ids = C.defaultdict(set); scanned = 0
for root, dirs, files in os.walk(X):
    dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith('frames') and d not in ('clips', 'adapters', '__pycache__', 'meta', 'downloads')]
    for f in files:
        if f in SKIP_FILES or not f.endswith(('.json', '.jsonl', '.csv', '.md', '.txt', '.py', '.html', '.log', '.js')): continue
        p = Path(root) / f
        try: b = p.read_bytes()
        except OSError: continue
        if len(b) > 60_000_000: continue
        scanned += 1
        for m in set(PAT.findall(b)):
            ids[m.decode()].add(str(p.relative_to(X)).split('/')[0])
out = {'scanned_files': scanned, 'n_ids': len(ids), 'by_top_folder': C.Counter(t for v in ids.values() for t in v).most_common(),
       'ids': {k: sorted(v) for k, v in sorted(ids.items())}}
Path(X / 'addl-research-20261201/protocol/referenced_clip_ids.json').write_text(json.dumps(out, ensure_ascii=False, indent=0))
print(out['scanned_files'], out['n_ids']); print(out['by_top_folder'][:40])
