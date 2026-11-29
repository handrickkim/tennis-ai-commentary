"""고정된 MAD 자동 추정(A/B)의 오탐 유형 정리 — 라벨 없이 영상 픽셀만 사용. 사람 검수 정확도 계산이 아님.

유형(사전 정의):
  cut_adjacent  : 추정 시각이 경기 구간 끝(방송 컷) 0.3초 이내
  board_driven  : 추정 프레임에서 광고판 띠(y 90–135) 프레임 차이 > 코트 위쪽(y 135–330) 의 2배
  large_global  : 추정 프레임에서 코트 위·아래 모두 프레임 차이가 그 포인트 중앙값의 10배 이상(카메라 이동·장면 전환 의심)
보조 정보(모델 입력 아님): 경기 구간 마지막 1초 동안 광고판 띠 변화가 큰 프레임 수(LED 표시 전환 의심).
출력: results/mad_failure_analysis.json (기존 auto_estimates.json 은 읽기만)
"""
import hashlib, json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lastshot as ls  # noqa: E402


def bands(f):
    g = cv2.cvtColor(cv2.resize(f, (ls.W, ls.H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return g


def main():
    p_est = ls.ROOT / 'results/auto_estimates.json'
    assert hashlib.sha256(p_est.read_bytes()).hexdigest() == (ls.ROOT / 'results/auto_estimates.sha256').read_text().strip()
    est = json.loads(p_est.read_text()); pts = {p['point_id']: p for p in json.loads(ls.POINTS.read_text())['points']}
    rows = []
    for q in est['points']:
        p = pts[q['point_id']]; a, e = p['window']; fps = p['source_fps']
        frames = {i: bands(f) for i, f in ls.read_range(p['video_path'], max(a, e - int(1.2 * fps)), e)}
        mot = np.load(ls.ROOT / f"results/motion_{q['point_id']}.npz")
        med_t, med_b = float(np.median(mot['top'])), float(np.median(mot['bottom']))
        r = {'point_id': q['point_id'], 'A_before_cut_s': None if q['A_time_s'] is None else round(e / fps - q['A_time_s'], 2),
             'B_before_cut_s': round(e / fps - q['B_time_s'], 2), 'A_side': q['A_side'], 'types': []}
        if q['A_time_s'] is not None:
            i = round(q['A_time_s'] * fps)
            cap = cv2.VideoCapture(p['video_path']); cap.set(cv2.CAP_PROP_POS_FRAMES, i - 1); f0 = bands(cap.read()[1]); f1 = bands(cap.read()[1]); cap.release()
            d = np.abs(f1 - f0); board = float(d[90:135, 150:1100].mean()); top = float(d[135:330, 150:1100].mean()); bot = float(d[330:, 150:1100].mean())
            k = i - a
            r.update(A_board=round(board, 2), A_court_top=round(top, 2), A_bottom=round(bot, 2))
            if r['A_before_cut_s'] <= 0.3: r['types'].append('cut_adjacent')
            if board > 2 * top: r['types'].append('board_driven')
            if 0 < k < len(mot['top']) and mot['top'][k] >= 10 * med_t and mot['bottom'][k] >= 10 * med_b: r['types'].append('large_global')
        ks = sorted(frames)
        bd = [float(np.abs(frames[j] - frames[i])[90:135, 150:1100].mean()) for i, j in zip(ks, ks[1:])][-int(fps):]
        r['aux_board_change_frames_last1s'] = int(sum(x > 3.0 for x in bd))
        rows.append(r); print(r, flush=True)
    summary = {t: sum(t in r['types'] for r in rows) for t in ('cut_adjacent', 'board_driven', 'large_global')}
    summary['none_of_above'] = sum(not r['types'] for r in rows)
    summary['A_side_top'] = sum(r['A_side'] == '위쪽' for r in rows)
    summary['aux_points_with_board_change_last1s'] = sum(r['aux_board_change_frames_last1s'] > 0 for r in rows)
    out = {'note': '라벨 없이 픽셀만으로 정리한 오탐 유형. 자동 탐지 정확도가 아님(사람 검수 전). 광고판 변화는 보조 정보로만 기록',
           'summary': summary, 'points': rows}
    (ls.ROOT / 'results/mad_failure_analysis.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
