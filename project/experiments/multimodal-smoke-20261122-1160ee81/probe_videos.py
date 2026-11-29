"""46개 영상의 검은 화면·장면 전환을 라벨 없이 측정한다(읽기 전용, 영상 수정 없음).
출력: results/video_probe.json
- 매 프레임 64x36 축소 → 평균 밝기(Y), HSV 색 히스토그램
- 검은 프레임: 평균 밝기 < BLACK_LUMA
- 장면 전환(cut): 인접 프레임 히스토그램 Bhattacharyya 거리 > CUT_DIST
- 각 구간(segment)이 '주 화면(기준 장면)'과 얼마나 비슷한지: 영상 전체 프레임의 중앙값 히스토그램과의 거리
정답 이벤트·파일명 후보는 전혀 사용하지 않는다.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parents[1] / 'datasets/gold-combined-20261122-012046-1160ee81/tennis_commentary_combined_reviewed.jsonl'
BLACK_LUMA = 16.0
CUT_DIST = 0.35


def hist(small_bgr):
    hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(h, None, 1.0, 0.0, cv2.NORM_L1).flatten()


def probe(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS); n_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    luma, hists = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        luma.append(float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean()))
        hists.append(hist(small))
    cap.release()
    n = len(luma)
    H = np.stack(hists)
    dist = [0.0] + [float(cv2.compareHist(H[i - 1], H[i], cv2.HISTCMP_BHATTACHARYYA)) for i in range(1, n)]
    cuts = [i for i in range(1, n) if dist[i] > CUT_DIST]
    bounds = [0] + cuts + [n]
    ref = np.median(H, axis=0).astype(np.float32); ref /= ref.sum()
    segs = []
    for a, b in zip(bounds, bounds[1:]):
        seg_h = H[a:b].mean(axis=0).astype(np.float32)
        segs.append({'start': a, 'end': b, 'seconds': round((b - a) / fps, 2),
                     'mean_luma': round(float(np.mean(luma[a:b])), 1),
                     'black_fraction': round(float(np.mean([l < BLACK_LUMA for l in luma[a:b]])), 3),
                     'dist_to_median_view': round(float(cv2.compareHist(ref, seg_h, cv2.HISTCMP_BHATTACHARYYA)), 3)})
    return {'fps': fps, 'frames_meta': n_meta, 'frames_decoded': n, 'width': w, 'height': h, 'seconds': round(n / fps, 2),
            'black_frames': int(sum(l < BLACK_LUMA for l in luma)),
            'leading_black': next((i for i, l in enumerate(luma) if l >= BLACK_LUMA), n),
            'trailing_black': next((i for i, l in enumerate(reversed(luma)) if l >= BLACK_LUMA), n),
            'cuts': cuts, 'max_adjacent_dist': round(max(dist), 3), 'segments': segs}


def main():
    rows = [json.loads(l) for l in DATASET.read_text().splitlines() if l.strip()]
    out = {'settings': {'downscale': [64, 36], 'black_luma_lt': BLACK_LUMA, 'cut_bhattacharyya_gt': CUT_DIST,
                        'hist': 'HSV H16xS8, L1 normalized'}, 'videos': {}}
    for r in rows:
        p = probe(r['video_path'])
        out['videos'][r['clip_id']] = p
        print(r['clip_id'], f"{p['seconds']}s {p['width']}x{p['height']}@{p['fps']:.2f} frames={p['frames_decoded']}/{p['frames_meta']}",
              f"black={p['black_frames']} lead={p['leading_black']} trail={p['trailing_black']} cuts={p['cuts']}",
              'segs=' + ' '.join(f"[{s['start']}-{s['end']} {s['seconds']}s d={s['dist_to_median_view']} L={s['mean_luma']}]" for s in p['segments']),
              flush=True)
    (ROOT / 'results/video_probe.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    main()
