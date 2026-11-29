"""알카라스–프리츠 세트 영상 전체 프레임 측정 (읽기 전용, CPU). fullmatch-zverev-alcaraz probe_full.py 와 같은 측정
(probe_videos.hist, extract_frames.court_score 재사용) + 프레임별 실제 재생 시각(CAP_PROP_POS_MSEC, 1세트 가변 프레임률 대비).
출력: results/probe_S{1,2,3}.npz (luma, dist, court, t_ms, mad)"""
import sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]; PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / 'experiments/multimodal-smoke-20261122-1160ee81'))
from probe_videos import hist  # noqa
from extract_frames import court_score  # noqa
VID = PROJECT / 'match-videos/alcaraz-fritz'
for s in sys.argv[1:] or ['1', '2', '3']:
    p = VID / f'알카프리츠{s}SET.mp4'
    cap = cv2.VideoCapture(str(p)); L, H, C, T, M = [], [], [], [], []; prev = None
    while True:
        ok, f = cap.read()
        if not ok: break
        T.append(cap.get(cv2.CAP_PROP_POS_MSEC))
        sm = cv2.resize(f, (64, 36), interpolation=cv2.INTER_AREA); g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32)
        L.append(float(g.mean())); H.append(hist(sm)); C.append(court_score(f)); M.append(0.0 if prev is None else float(np.abs(g - prev).mean())); prev = g
    cap.release(); H = np.stack(H)
    d = np.r_[0, [cv2.compareHist(H[i-1], H[i], cv2.HISTCMP_BHATTACHARYYA) for i in range(1, len(H))]]
    np.savez_compressed(ROOT / f'results/probe_S{s}.npz', luma=np.array(L), dist=d, court=np.array(C), t_ms=np.array(T), mad=np.array(M))
    print(f'S{s}', len(L), 'frames', 'last t', T[-1] / 1000, 'cuts', int((d > 0.35).sum()), flush=True)
