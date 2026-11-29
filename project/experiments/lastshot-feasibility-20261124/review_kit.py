"""사람 검수용 자료(자동 추정 표시 없음): 포인트별 확대 접촉 시트 + 프레임 번호가 찍힌 AVI(MJPG).
- zoom 시트: 경기 구간 끝 6초, 0.1초 간격, 코트 영역(x 150–1160, y 100–620) 크롭, 3열 640px
- MP4: 같은 구간 원본 30fps 전 프레임, 원본 해상도, 왼쪽 위에 '#프레임번호  e-초' 표시 → 플레이어에서 프레임 단위로 검수
원본 영상은 읽기만 한다. 출력: review/<point>_zoom.jpg, review/<point>.avi (MJPG)
"""
import json
from pathlib import Path
import cv2, numpy as np
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
import lastshot as ls  # noqa: E402

OUT = ls.ROOT / 'review'


def main():
    OUT.mkdir(exist_ok=True)
    est = json.loads((ls.ROOT / 'results/auto_estimates.json').read_text())
    pts = {p['point_id']: p for p in json.loads(ls.POINTS.read_text())['points']}
    for q in est['points']:
        p = pts[q['point_id']]; a, e = p['window']; fps = p['source_fps']; d0 = q['dense_from']
        cap = cv2.VideoCapture(p['video_path']); size = (int(cap.get(3)), int(cap.get(4))); cap.release()   # set_02 는 1320x740
        vw = cv2.VideoWriter(str(OUT / f"{q['point_id']}.avi"), cv2.VideoWriter_fourcc(*'MJPG'), fps, size); ims = []
        for i, f in ls.read_range(p['video_path'], d0, e):
            lab = f"#{i}  e{(i - e) / fps:+.2f}s"
            g = f.copy(); cv2.putText(g, lab, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA); vw.write(g)
            if (i - d0) % ls.DENSE_STEP == 0:
                c = f[100:620, 150:1160].copy(); cv2.putText(c, lab, (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
                ims.append(cv2.resize(c, (640, 330), interpolation=cv2.INTER_AREA))
        vw.release()
        while len(ims) % 3: ims.append(np.full_like(ims[0], 255))
        cv2.imwrite(str(OUT / f"{q['point_id']}_zoom.jpg"), np.vstack([np.hstack(ims[k:k + 3]) for k in range(0, len(ims), 3)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(q['point_id'], flush=True)


if __name__ == '__main__':
    main()
