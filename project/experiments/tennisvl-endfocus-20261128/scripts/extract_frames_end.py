"""종료 직전 집중(end-focused) 프레임 규칙 — 학습 전 고정(2026-11-27 16:55, 라벨 미사용·학습 세트 시간 통계로만 상수 결정).

장 수 N: r1 과 동일(var_count16: T≤5초 8, ≤10초 12, 그 외 16 — 최대 16). 해상도·저장: r1 과 동일(extract_frames_var.save, 긴 변 640).
배치:
  T ≤ 5초  : r1 과 동일한 균등 배치 → r1 프레임 파일을 그대로 참조(새로 뽑지 않음)
  T > 5초  : 시작 Hh=min(2.5, T/4)초 안에 N/4장(r1 과 동일, 서브 장면)
             끝 Ht=min(3.0, T/2)초 안에 N/2장(r1 은 끝 min(2.5,T/4)초에 N/4장)
             나머지 N/4장은 두 구간 사이 균등. 첫·마지막 프레임 항상 포함.
근거(학습 3,113 클립 원시 타구 시각): 클립 끝 − 마지막 타구 중앙값 1.96초(5–95%: 0.90–4.35초) → 끝 3초 = 마지막 타구 직전~종료.
대상: train + val 만(공식 테스트 미추출). 출력: data/frames_endfocus/<clip>/, data/frame_manifest.json"""
import hashlib, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent; R1 = EXP / 'tennisvl-qlora-20261128'
sys.path.insert(0, str(EXP / 'fullmatch-zverev-alcaraz-20261123'))


def var_count16(T):
    return min(8 if T <= 5 else 12 if T <= 10 else 16 if T <= 20 else 24 if T <= 25 else 32, 16)


def end_indices(n_src, fps):
    a, e = 0, n_src; T = (e - a) / fps; n = var_count16(T)
    if T <= 5: return None, {'T': T, 'N': n, 'layout': 'uniform (r1 동일)'}
    q = n // 4; t = n // 2; m = n - q - t
    Hh = int(min(2.5, T / 4) * fps); Ht = int(min(3.0, T / 2) * fps)
    head = np.linspace(a, a + Hh, q, endpoint=False)
    tail = np.linspace(e - 1 - Ht, e - 1, t)
    mid = np.linspace(a + Hh, e - 1 - Ht, m + 2)[1:-1]
    idx = sorted(set(np.concatenate([head, mid, tail]).round().astype(int).tolist()))
    assert idx[0] == a and idx[-1] == e - 1 and len(idx) == n, (n_src, fps, n, len(idx))
    return idx, {'T': T, 'N': n, 'layout': f'head {q} in {Hh / fps:.2f}s / mid {m} / tail {t} in {Ht / fps:.2f}s'}


def work(args):
    cid, r1m = args
    import cv2
    import extract_frames_var as xf
    n, fps = r1m['source_frames'], r1m['source_fps']
    idx, info = end_indices(n, fps)
    if idx is None: return cid, {**r1m, 'rule': {k: (round(v, 2) if isinstance(v, float) else v) for k, v in info.items()}, 'reused_r1_frames': True}, 'reused'
    d = ROOT / 'data/frames_endfocus' / cid; done = d / 'meta.json'
    if done.exists(): return cid, json.loads(done.read_text()), 'cached'
    f = R1 / 'data/clips' / f'{cid}.mp4'; cap = cv2.VideoCapture(str(f))
    if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != n: return cid, None, 'frame_count_mismatch'
    d.mkdir(parents=True, exist_ok=True)
    try: frames = [xf.save(cap, i, d / f'f{k:02d}_{i:05d}.png', fps)[0] for k, i in enumerate(idx)]
    except RuntimeError as e: return cid, None, f'decode_error {e}'
    m = {'frames': frames, 'source_frames': n, 'source_fps': fps, 'rule': {k: (round(v, 2) if isinstance(v, float) else v) for k, v in info.items()},
         'video_sha256': r1m.get('video_sha256'), 'reused_r1_frames': False}
    done.write_text(json.dumps(m, ensure_ascii=False)); return cid, m, 'ok'


if __name__ == '__main__':
    out = ROOT / 'data/frame_manifest.json'
    if out.exists(): raise FileExistsError('기존 결과 보존')
    r1 = json.loads((R1 / 'data/frame_manifest.json').read_text())['clips']
    ids = [json.loads(l)['clip_id'] for s in ('train', 'val') for l in open(ROOT / f'data/{s}.jsonl')]
    man, bad = {}, {}
    with Pool(12) as p:
        for i, (cid, m, st) in enumerate(p.imap_unordered(work, [(c, r1[c]) for c in ids], chunksize=8)):
            if m: man[cid] = m
            else: bad[cid] = st
            if i % 500 == 0: print(i, len(ids), st, flush=True)
    assert all(len(man[c]['frames']) == len(r1[c]['frames']) for c in man), '장 수가 r1 과 다름'
    out.write_text(json.dumps({'rule': __doc__, 'clips': man}, ensure_ascii=False))
    (ROOT / 'data/frame_failures.json').write_text(json.dumps(bad, ensure_ascii=False, indent=1))
    print('DONE', len(man), 'failed', len(bad))
