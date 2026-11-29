"""data/{train,val,test}.jsonl 클립 → 기존 variable16 규칙(extract_frames_var.var_indices + var_count16 = 16장 상한, MAX_SIDE 640)으로 PNG 추출.
→ data/frames_variable16/<clip_id>/, data/frame_manifest.json (clip_id → frames, source_frames, source_fps, rule, video sha256)
기존 manifest·프레임은 건드리지 않는다. 이미 추출된 클립은 건너뛴다."""
import hashlib, json, sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent
sys.path.insert(0, str(EXP / 'fullmatch-zverev-alcaraz-20261123'))


def var_count16(T):  # mm-retrain-prep-20261124/prepare_v3.var_count16 과 동일
    return min(8 if T <= 5 else 12 if T <= 10 else 16 if T <= 20 else 24 if T <= 25 else 32, 16)


def work(cid):
    import cv2
    import extract_frames_var as xf
    xf.var_count = var_count16
    f = ROOT / 'data/clips' / f'{cid}.mp4'
    if not f.exists(): return cid, None, 'missing_clip'
    d = ROOT / 'data/frames_variable16' / cid; done = d / 'meta.json'
    if done.exists(): return cid, json.loads(done.read_text()), 'cached'
    cap = cv2.VideoCapture(str(f)); fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n < 8 or fps <= 0: return cid, None, f'bad_video n={n} fps={fps}'
    idx, info = xf.var_indices(0, n, fps); d.mkdir(parents=True, exist_ok=True)
    try:
        frames = [xf.save(cap, i, d / f'f{k:02d}_{i:05d}.png', fps)[0] for k, i in enumerate(idx)]
    except RuntimeError as e:
        return cid, None, f'decode_error {e}'
    m = {'frames': frames, 'source_frames': n, 'source_fps': fps, 'rule': {k: (round(v, 2) if isinstance(v, float) else v) for k, v in info.items()},
         'video_sha256': hashlib.sha256(f.read_bytes()).hexdigest()}
    done.write_text(json.dumps(m, ensure_ascii=False)); return cid, m, 'ok'


if __name__ == '__main__':
    ids = [json.loads(l)['clip_id'] for s in ('train', 'val', 'test') for l in open(ROOT / f'data/{s}.jsonl')]
    man, bad = {}, {}
    with Pool(16) as p:
        for i, (cid, m, st) in enumerate(p.imap_unordered(work, ids, chunksize=8)):
            if m: man[cid] = m
            else: bad[cid] = st
            if i % 500 == 0: print(i, len(ids), st, flush=True)
    (ROOT / 'data/frame_manifest.json').write_text(json.dumps({'rule': 'extract_frames_var.var_indices(0, n, fps) with var_count16 (cap 16), MAX_SIDE 640', 'clips': man}, ensure_ascii=False))
    (ROOT / 'data/frame_failures.json').write_text(json.dumps(bad, ensure_ascii=False, indent=1))
    print('DONE', len(man), 'failed', len(bad))
