"""CPU 육안 점검 2: 3개 클립의 타구 시각 원본 프레임(1280×720)과 기존 입력 640 최근접 프레임을 같은 배율로 나란히(내부 확인용)."""
import json, sys
from pathlib import Path
import cv2, numpy as np
A = Path(__file__).resolve().parents[1]; X = A.parent
MAN = json.loads((A / 'pool/data/frame_manifest.json').read_text())['clips']
K = sys.argv[1:]; rows = []
R = {}
for line in open(X / 'tennisvl-integration-20261127/meta/rallies_train.jsonl'):
    r = json.loads(line); k = Path(r['video']).stem
    if k in K: R[k] = r['meta']['rally'][-1]
for k in K:
    s = R[k]; m = MAN[k]; fps = m['source_fps']; h = s['hit_timestamp_second'] - int(k.rsplit('_', 2)[1]) / fps
    cap = cv2.VideoCapture(str(A / 'pool/data/clips' / (k + '.mp4'))); fr = []
    for dt in (-0.2, 0.0, 0.2):
        cap.set(cv2.CAP_PROP_POS_FRAMES, round((h + dt) * fps)); ok, b = cap.read(); fr.append(cv2.putText(b[120:600, 160:1120].copy(), f'{s["technique"]} orig t{dt:+.1f}s', (8, 30), 0, 1, (0, 255, 255), 2))
    near = min(m['frames'], key=lambda f: abs(f['time_seconds'] - h)); a = cv2.resize(cv2.imread(near['file']), (1280, 720))[120:600, 160:1120]
    fr.append(cv2.putText(a.copy(), f'input640 upscaled gap {abs(near["time_seconds"]-h):.2f}s', (8, 30), 0, 1, (0, 255, 255), 2))
    rows.append(np.hstack([cv2.resize(x, (480, 240)) for x in fr]))
cv2.imwrite(str(A / 'technique_1205/visual_zoom.png'), np.vstack(rows))
