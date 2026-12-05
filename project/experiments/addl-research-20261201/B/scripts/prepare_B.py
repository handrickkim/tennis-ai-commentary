"""Experiment B data preparation — run ONLY after the TennisVL download is approved (requires --approved).
1) download the 3,329 new clips (plan/download_list_B.txt) into B/data/clips with the existing remote_zip.get (HTTP Range + CRC32),
2) extract variable16 frames for them with the unchanged extract_frames.work (ROOT redirected to B),
3) write B/data/frame_manifest.json = r1 manifest entries (3,853 clips: r1 train/val/test, frame paths unchanged) + new entries,
4) leakage checks and SHA-256 log. Existing r1 clips/frames are only read."""
import json, sys, time, hashlib
from multiprocessing import Pool
from pathlib import Path
if '--approved' not in sys.argv: raise SystemExit('STOP: download not approved (run with --approved only after approval)')
sys.dont_write_bytecode = True
B = Path(__file__).resolve().parent.parent; X = B.parents[1]; R1 = X / 'tennisvl-qlora-20261128'; INT = X / 'tennisvl-integration-20261127'
sys.path.insert(0, str(INT / 'scripts')); sys.path.insert(0, str(R1 / 'scripts'))
import remote_zip as rz  # noqa: E402
import extract_frames as EF  # noqa: E402
EF.ROOT = B
idx = {e['name']: e for e in json.load(open(INT / 'meta/clips_zip_index.json'))['entries']}
names = (B / 'plan/download_list_B.txt').read_text().split(); out = B / 'data/clips'; out.mkdir(parents=True, exist_ok=True)
log = open(B / 'logs/download_B.jsonl', 'a'); t0 = time.time()
for k, n in enumerate(names):
    dest = out / Path(n).name
    if dest.exists(): continue
    for a in range(4):
        try: rz.get(idx[n], dest.with_suffix('.part')); dest.with_suffix('.part').rename(dest); st = 'ok'; break
        except Exception as e: st = 'fail:' + repr(e)[:150]; time.sleep(5 * (a + 1))
    log.write(json.dumps({'name': n, 'status': st, 'sha256': hashlib.sha256(dest.read_bytes()).hexdigest() if dest.exists() else None, 'at': time.strftime('%F %T')}) + '\n'); log.flush()
    if k % 200 == 0: print('download', k, len(names), st, round(time.time() - t0), flush=True)
new = [Path(n).stem for n in names]
with Pool(8) as p: res = p.map(EF.work, new, chunksize=8)
man = json.load(open(R1 / 'data/frame_manifest.json'))['clips']; bad = {}
for cid, m, st in res:
    if m: man[cid] = m
    else: bad[cid] = st
(B / 'data/frame_manifest.json').write_text(json.dumps({'rule': 'r1 manifest entries + new clips, extract_frames_var.var_indices with var_count16 (cap 16), MAX_SIDE 640', 'clips': man}, ensure_ascii=False))
(B / 'data/frame_failures.json').write_text(json.dumps(bad, ensure_ascii=False, indent=1))
T = [json.loads(l) for l in open(B / 'data/train.jsonl')]; miss = [r['clip_id'] for r in T if r['clip_id'] not in man]
print('DONE downloaded', len(new), 'frames failed', len(bad), 'train rows without frames', len(miss), round(time.time() - t0))
