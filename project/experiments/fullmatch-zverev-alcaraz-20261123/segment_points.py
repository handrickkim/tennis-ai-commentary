"""원본 경기 영상 → 포인트 후보 자동 분할 (라벨·점수판 미사용, 사전 고정 규칙). 원본 MP4 는 읽기만.

규칙(실행 전 고정):
 1) 장면 전환 = 인접 프레임 HSV 히스토그램 Bhattacharyya > 0.35 (기존 probe_videos 와 동일)
 2) 코트 전체 화면 구간 = 장면 전환 사이 구간 중 court_score 중앙값 ≥ 0.90 (기존 extract_frames.court_score)
    - 0.1초 미만 짧은 깜빡임으로 끊긴 코트 구간은 하나로 잇지 않는다(별도 포인트 후보로 둔다)
 3) 포인트 후보 = 길이 ≥ 2.5초인 코트 전체 화면 구간. 경기 구간 = 그 구간 전체(방송 컷 기준)
 4) 종료 후 구간 = 경기 구간 끝 ~ min(+5초, 다음 포인트 후보 시작). 3초 미만이면 post_short 표시
출력: results/points.json, sheets/points_<set>_NN.jpg (확인용 접촉 시트)
"""
import json, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parent; PROJECT = ROOT.parents[1]
VIDEOS = {'set_01': PROJECT / 'full-match-videos/zverev-alcaraz/즈베알카1SET.mp4',
          'set_02': PROJECT / 'full-match-videos/zverev-alcaraz/즈베알카2SET.mp4'}
CUT, COURT, MIN_SEC, POST_MAX, POST_MIN = 0.35, 0.90, 2.5, 5.0, 3.0


def main():
    out = {'settings': {'cut_bhattacharyya_gt': CUT, 'court_median_ge': COURT, 'min_seconds': MIN_SEC,
                        'post_seconds_max': POST_MAX, 'post_short_lt': POST_MIN, 'labels_used': False, 'scoreboard_used': False},
           'session_id': 'zverev_alcaraz_match_01', 'points': []}
    for sid, path in VIDEOS.items():
        z = np.load(ROOT / f'results/probe_{sid}.npz'); d, c, fps = z['dist'], z['court'], float(z['fps']); n = len(d)
        b = [0] + [int(i) for i in np.where(d > CUT)[0]] + [n]
        segs = [(a, e) for a, e in zip(b, b[1:]) if e > a]
        court = [(a, e) for a, e in segs if np.median(c[a:e]) >= COURT and (e - a) / fps >= MIN_SEC]
        for k, (a, e) in enumerate(court):
            nxt = court[k + 1][0] if k + 1 < len(court) else n
            pe = min(e + int(POST_MAX * fps), nxt)
            pid = f'ZA_S{sid[-1]}_P{k + 1:02d}'
            out['points'].append({'point_id': pid, 'set_id': sid, 'video_path': str(path), 'source_fps': fps, 'source_frames': n,
                                  'window': [a, e], 'window_seconds': [round(a / fps, 2), round(e / fps, 2)],
                                  'play_seconds': round((e - a) / fps, 2), 'post': [e, pe], 'post_seconds': round((pe - e) / fps, 2),
                                  'post_short': (pe - e) / fps < POST_MIN,
                                  'post_court_fraction': round(float(np.mean(c[e:pe] >= COURT)), 2) if pe > e else None})
        print(sid, len(segs), 'shots', len(court), 'point candidates', flush=True)
    (ROOT / 'results/points.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
    # 접촉 시트: 시작, 25/50/75%, 끝-1, 종료 후 +1/+3초, 각 행 1포인트
    caps = {s: cv2.VideoCapture(str(p)) for s, p in VIDEOS.items()}
    rows = []
    for p in out['points']:
        cap = caps[p['set_id']]; a, e = p['window']; pe = p['post'][1]; fps = p['source_fps']
        idx = [a, a + (e - a) // 4, a + (e - a) // 2, a + 3 * (e - a) // 4, e - 1] + [min(e + int(t * fps), pe - 1) for t in (1, 3) if pe > e]
        tiles = []
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read(); t = cv2.resize(f, (288, 162))
            cv2.putText(t, f'{i / fps:.1f}', (4, 18), 0, 0.55, (0, 0, 255), 2); tiles.append(t)
        tiles += [np.zeros((162, 288, 3), np.uint8)] * (7 - len(tiles))
        lab = np.full((162, 150, 3), 255, np.uint8); cv2.putText(lab, p['point_id'][3:], (4, 40), 0, 0.6, (0, 0, 0), 2)
        cv2.putText(lab, f"{p['play_seconds']}s", (4, 80), 0, 0.5, (0, 0, 0), 1); cv2.putText(lab, f"post {p['post_seconds']}s", (4, 110), 0, 0.5, (0, 0, 0), 1)
        rows.append(np.hstack([lab] + tiles))
    for k in range(0, len(rows), 8):
        cv2.imwrite(str(ROOT / f'sheets/points_{k // 8:02d}.jpg'), np.vstack(rows[k:k + 8]), [cv2.IMWRITE_JPEG_QUALITY, 75])


if __name__ == '__main__':
    main()
