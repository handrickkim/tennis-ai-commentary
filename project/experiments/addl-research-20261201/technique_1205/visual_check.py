"""CPU 육안 점검용 격자: 기술별 마지막 타구 클립(학습 경기, B 학습 6,442 밖)에서
(1) 기존 입력(variable16, 640px) 중 타구 시각에 가장 가까운 프레임, (2) 원본 1280×720의 타구 시각 프레임을 640으로 축소, (3) 원본 타구 시각 프레임의 타구자 쪽 절반(원해상도).
출력: technique_1205/visual_check.png(내부 확인용, 외부 반출 금지)."""
import json, random, re, sys
from pathlib import Path
import cv2, numpy as np
A = Path(__file__).resolve().parents[1]; X = A.parent
TR = set(json.loads((A / 'B/data/split.json').read_text())['train_matches'])
MAN = json.loads((A / 'pool/data/frame_manifest.json').read_text())['clips']
BT = {json.loads(l)['clip_id'] for l in (A / 'B/data/train.jsonl').read_text().splitlines()}
mid = lambda k: re.sub(r'_\d+_\d+$', '', k)
want = {'volley': [], 'smash': [], 'drop': [], 'lob': [], 'slice': []}
for line in open(X / 'tennisvl-integration-20261127/meta/rallies_train.jsonl'):
    r = json.loads(line); k = Path(r['video']).stem
    if k not in MAN or mid(k) not in TR or k in BT or not r['meta']['rally']: continue
    s = r['meta']['rally'][-1]; t = s['technique']
    if t in want and s['type'] not in ('first serve', 'second serve'): want[t].append((k, s))
rng = random.Random(1205); rows = []
for t, lst in want.items():
    for k, s in rng.sample(lst, 2):
        m = MAN[k]; fps = m['source_fps']; start = int(k.rsplit('_', 2)[1]); h = s['hit_timestamp_second'] - start / fps
        fr = min(m['frames'], key=lambda f: abs(f['time_seconds'] - h)); a = cv2.imread(fr['file'])
        cap = cv2.VideoCapture(str(A / 'pool/data/clips' / (k + '.mp4'))); cap.set(cv2.CAP_PROP_POS_FRAMES, round(h * fps)); ok, b = cap.read(); cap.release()
        if not ok: continue
        H, W = b.shape[:2]; near = s['hitter_pos_xy'][1] > 0
        half = b[H // 2:, :] if near else b[:H // 2, :]
        def lab(img, txt):
            img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1); cv2.putText(img, txt, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1); return img
        a = cv2.resize(a, (640, 360)); b6 = cv2.resize(b, (640, 360)); hc = cv2.resize(half, (1280, 360 * 1280 // W * H // 2 // 360 if False else 360)) if False else cv2.resize(half, (1280, int(half.shape[0] * 1280 / W)))
        top = np.hstack([lab(a, f'{t} | input640 gap {abs(fr["time_seconds"]-h):.2f}s'), lab(b6, f'orig@hit -> 640 ({W}x{H})')])
        rows.append(np.vstack([top, lab(hc, f'orig@hit {"near" if near else "far"} half, full res, {s["wing"]} {s["shot_outcome"]}')]))
        print(t, k, f'gap={abs(fr["time_seconds"]-h):.2f}', W, H, 'near' if near else 'far', s['wing'], s['shot_outcome'])
img = np.vstack(rows); scale = 0.5; cv2.imwrite(str(A / 'technique_1205/visual_check.png'), cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
