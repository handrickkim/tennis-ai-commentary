"""프레임 차이(MAD) 측정 — 같은 카메라 점프 컷 탐지용. 점수판·방송 그래픽 영역(왼쪽 아래, 오른쪽 위 로고)은 제외. 출력: results/motion_<set>.npz"""
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parent; PROJECT = ROOT.parents[1]
VIDEOS = {'set_01': PROJECT / 'full-match-videos/zverev-alcaraz/즈베알카1SET.mp4', 'set_02': PROJECT / 'full-match-videos/zverev-alcaraz/즈베알카2SET.mp4'}
mask = np.ones((72, 128), bool); mask[int(72 * .77):, :int(128 * .40)] = False; mask[:int(72 * .2), int(128 * .8):] = False
for sid, p in VIDEOS.items():
    cap = cv2.VideoCapture(str(p)); prev = None; M = [0.0]
    while True:
        ok, f = cap.read()
        if not ok: break
        g = cv2.cvtColor(cv2.resize(f, (128, 72), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None: M.append(float(np.abs(g - prev)[mask].mean()))
        prev = g
    np.savez_compressed(ROOT / f'results/motion_{sid}.npz', mad=np.array(M)); print(sid, len(M), flush=True)
