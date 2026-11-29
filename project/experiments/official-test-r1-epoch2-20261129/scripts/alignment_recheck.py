"""Re-run the original alignment test (same rule as tennisvl-qlora-20261128/scripts/check_alignment.py) per test clip, read-only."""
import json, re
from collections import Counter
from pathlib import Path
X = Path(__file__).resolve().parents[2]; R1 = X / 'tennisvl-qlora-20261128'; INT = X / 'tennisvl-integration-20261127'
man = json.loads((R1 / 'data/frame_manifest.json').read_text())['clips']
raw = {}
for l in open(INT / 'meta/rallies_test.jsonl'):
    r = json.loads(l); raw[Path(r['video']).stem] = r['meta']
bad = Counter(); per = Counter()
for l in open(R1 / 'data/test.jsonl'):
    r = json.loads(l); cid = r['clip_id']; m = man[cid]; per[r['match_id']] += 1
    a, b = map(int, re.findall(r'_(\d+)_(\d+)$', cid)[0]); fps = m['source_fps']; n = m['source_frames']
    hits = [s['hit_timestamp_second'] - a / fps for s in raw[cid]['rally']]
    if min(hits) < 0 or max(hits) > n / fps or m['frames'][-1]['source_index'] / fps < max(hits): bad[r['match_id']] += 1
res = {'problem_clips_by_match': dict(bad), 'clips_per_problem_match': {k: per[k] for k in bad}}
Path(__file__).resolve().parents[1].joinpath('results/alignment_recheck.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(res)
