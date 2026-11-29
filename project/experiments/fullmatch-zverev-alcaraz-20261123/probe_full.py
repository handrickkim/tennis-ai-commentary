"""원본 경기 영상 전체 프레임 측정 (읽기 전용). 기존 probe_videos.hist / extract_frames.court_score 재사용.
매 프레임: 평균 밝기, HSV 히스토그램(장면 전환), 코트 화면 점수. 출력: results/probe_<set>.npz
"""
import sys, json
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parent; PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / 'experiments/multimodal-smoke-20261122-1160ee81'))
from probe_videos import hist, CUT_DIST  # noqa
from extract_frames import court_score  # noqa
VIDEOS = {'set_01': PROJECT / 'full-match-videos/zverev-alcaraz/즈베알카1SET.mp4',
          'set_02': PROJECT / 'full-match-videos/zverev-alcaraz/즈베알카2SET.mp4'}
for sid, p in VIDEOS.items():
    cap = cv2.VideoCapture(str(p)); fps = cap.get(5); L, H, C = [], [], []
    while True:
        ok, f = cap.read()
        if not ok: break
        s = cv2.resize(f, (64, 36), interpolation=cv2.INTER_AREA)
        L.append(float(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY).mean())); H.append(hist(s)); C.append(court_score(f))
    cap.release(); H = np.stack(H)
    d = np.r_[0, [cv2.compareHist(H[i-1], H[i], cv2.HISTCMP_BHATTACHARYYA) for i in range(1, len(H))]]
    np.savez_compressed(ROOT / f'results/probe_{sid}.npz', luma=np.array(L), dist=d, court=np.array(C), fps=fps)
    print(sid, len(L), 'frames', fps, 'cuts', int((d > CUT_DIST).sum()), flush=True)
