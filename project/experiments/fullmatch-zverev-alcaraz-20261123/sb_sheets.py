"""사람 판독용 점수판 확대 시트 (기존 scoreboard.crop 그대로 사용). 각 포인트 후보: 시작+0.3초 / 끝-0.2초 / 종료 후 구간 끝-1프레임."""
import json, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parent; PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / 'experiments/multimodal-varframes-scoreboard-20261122'))
import scoreboard as sb  # noqa
pts = json.loads((ROOT / 'results/points.json').read_text())['points']
caps = {}; rows = []
for p in pts:
    cap = caps.setdefault(p['video_path'], cv2.VideoCapture(p['video_path'])); a, e = p['window']; pe = p['post'][1]
    tiles = []
    for i in (a + 9, e - 6, pe - 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read(); c = cv2.cvtColor(sb.crop(f), cv2.COLOR_RGB2BGR)
        c = cv2.resize(c, (384, round(c.shape[0] * 384 / c.shape[1])))[c.shape[0] // 4:] if False else cv2.resize(c, (384, round(c.shape[0] * 384 / c.shape[1])))
        tiles.append(c[int(c.shape[0] * 0.35):])
    lab = np.full((tiles[0].shape[0], 130, 3), 255, np.uint8); cv2.putText(lab, p['point_id'][3:], (4, 30), 0, 0.6, (0, 0, 0), 2)
    rows.append(np.hstack([lab] + tiles))
for k in range(0, len(rows), 14):
    cv2.imwrite(str(ROOT / f'sheets/sb_{k // 14:02d}.png'), np.vstack(rows[k:k + 14]))
print(len(rows), rows[0].shape)
