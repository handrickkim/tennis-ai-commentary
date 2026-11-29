"""AF 점수판 시간축 스캔 (CPU, OpenCV 만, 원본 MP4 읽기만, 정답·모델 예측 미사용).

0.25초마다(재생 시각 PTS 기준, 순차 디코딩) 왼쪽 아래 점수판 영역에서
  - 게임 칸: 파란 칸(B>170, G<90, R<90) 두 줄
  - 포인트 칸: 파란 칸 오른쪽 어두운 칸(없으면 '빈칸' = 게임 시작)
  - 서브 표시: 이름 왼쪽 노란-초록 점(G>170, R>130, B<110)
을 찾고, 각 칸의 흰 글자 모양을 24×16 이진 배열로 정규화해 저장한다(값 판독은 sb_read.py 에서 템플릿으로).
출력: scan/<set>.npz (t, present, dot_row, glyph[4] 등), scan/<set>_meta.json
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
AF = HERE.parent / 'af-independent-eval-20261125'
STEP = 0.25
GH, GW = 24, 48
REG = (0.80, 0.985, 0.0, 0.32)   # y0, y1, x0, x1 (화면 비율)


def norm_glyph(mask):
    ys, xs = np.nonzero(mask)
    if len(ys) < 6:
        return None
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255
    h, w = m.shape; nw = max(1, min(GW, round(w * GH / h)))      # 높이 24 로 맞추고 가로 비율 유지, 가운데 정렬
    small = cv2.resize(m, (nw, GH), interpolation=cv2.INTER_AREA) > 100
    out = np.zeros((GH, GW), bool); o = (GW - nw) // 2; out[:, o:o + nw] = small
    return out


def analyse(frame):
    h, w = frame.shape[:2]
    y0, y1, x0, x1 = int(REG[0] * h), int(REG[1] * h), int(REG[2] * w), int(REG[3] * w)
    r = frame[y0:y1, x0:x1].astype(np.int16); B, G, R = r[..., 0], r[..., 1], r[..., 2]
    blue = (B > 170) & (G < 90) & (R < 90)
    out = {'present': False}
    if blue.sum() < 600:
        return out
    cols = np.nonzero(blue.sum(0) > 0.3 * blue.sum(0).max())[0]; bx0, bx1 = cols.min(), cols.max()
    rows = np.nonzero(blue[:, bx0:bx1 + 1].sum(1) > 0.5 * (bx1 - bx0 + 1))[0]
    if len(rows) < 30 or not (25 <= bx1 - bx0 <= 70):
        return out
    by0, by1 = rows.min(), rows.max(); mid = (by0 + by1) // 2
    white = (B > 170) & (G > 170) & (R > 170)
    cw = bx1 - bx0
    res = {'present': True, 'blue': [int(bx0 + x0), int(by0 + y0), int(bx1 + x0), int(by1 + y0)]}
    g = []
    for (ya, yb) in ((by0, mid), (mid, by1)):
        game = white[ya + 3:yb - 3, bx0 + 3:bx1 - 2]
        px0, px1 = bx1 + 3, min(r.shape[1], bx1 + 3 + int(1.25 * cw))
        cell = r[ya + 3:yb - 3, px0:px1]
        dark = float(np.mean(cell.max(-1) < 70)) if cell.size else 0.0
        pts = white[ya + 3:yb - 3, px0:px1] if dark > 0.35 else None
        g += [norm_glyph(game), None if pts is None else norm_glyph(pts)]
        res.setdefault('point_cell_dark', []).append(round(dark, 2))
    res['glyphs'] = g
    # 서브 표시: 파란 칸 왼쪽 끝에서 박스 왼쪽까지 중 왼쪽 18% 영역
    # 점은 박스 왼쪽 끝 근처 고정 위치(화면 x 4.5–6.7%). 스페인 국기 노랑(R>G)과 구분: 점은 연두(G>R)
    dot = (G > 170) & (R > 120) & (B < 120) & (G > R)
    dx0, dx1 = int(0.045 * w) - x0, int(0.067 * w) - x0
    dz = [int(dot[ya:yb, dx0:dx1].sum()) for ya, yb in ((by0, mid), (mid, by1))]
    res['dot_px'] = dz
    res['dot_row'] = (1 if dz[0] > dz[1] else 2) if max(dz) >= 8 and min(dz) <= 2 else None
    return res


def main(sets):
    vm = json.loads((AF / 'results/videos_manifest.json').read_text())
    (HERE / 'scan').mkdir(exist_ok=True)
    for s in sets:
        cap = cv2.VideoCapture(vm[s]['path']); nxt = 0.0; T, P, D, DP, GL, BL = [], [], [], [], [], []
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if t + 1e-6 < nxt:
                continue
            ok, f = cap.retrieve(); nxt += STEP
            a = analyse(f); T.append(t); P.append(a['present'])
            D.append(a.get('dot_row') or 0); DP.append(a.get('dot_px', [0, 0])); BL.append(a.get('blue', [0, 0, 0, 0]))
            gl = a.get('glyphs', [None] * 4)
            GL.append(np.stack([x if x is not None else np.zeros((GH, GW), bool) for x in gl]))
            GL[-1] = np.concatenate([GL[-1].reshape(4, -1), np.array([[x is not None] for x in gl])], 1)
        np.savez_compressed(HERE / 'scan' / f'{s}.npz', t=np.array(T), present=np.array(P), dot_row=np.array(D), dot_px=np.array(DP),
                            blue=np.array(BL), glyph=np.array(GL))
        print(s, len(T), 'samples, present', int(np.sum(P)), flush=True)


if __name__ == '__main__':
    main(sys.argv[1:] or ['S1', 'S2', 'S3'])
