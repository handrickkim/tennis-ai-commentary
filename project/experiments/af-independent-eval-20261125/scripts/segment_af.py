"""알카라스–프리츠 세트 영상 → 포인트 후보 자동 분할 (CPU, 라벨·모델·점수판 미사용, 원본 MP4 읽기만).

기존 fullmatch-zverev-alcaraz-20261123/segment_points.py · validate_boundaries.py 규칙을 따르되, 코트 화면 판정만 바꿈:
 1) 장면 전환 = 인접 프레임 HSV 히스토그램 Bhattacharyya > 0.35 (기존과 동일, results/probe_S*.npz)
 2) 코트 화면: 기존 court_score(채도 > 50 기준)는 이 대회의 회녹색 코트(채도 20–60)에서 모든 장면이 0.1 안팎이라 사용 불가
    → court_af = 화면 중앙(기존과 같은 영역) 중 코트색(H 60–85, S 20–100, V ≥ 90) 화소 비율.
      표본 확인: 코트 전경 0.44–0.55, 선수 확대·관중·벤치 ≤ 0.05 → 임계 0.30
    장면 전환 사이 구간에서 5프레임마다 court_af 측정, 중앙값 ≥ 0.30 이면 코트 구간
 3) 포인트 후보 = 길이 ≥ 2.5초 코트 구간(기존과 동일). 앞·뒤의 코트 아닌 프레임은 잘라냄(기존 trim 과 같은 취지)
 4) 종료 후 구간 = 끝 ~ min(+5초, 다음 후보 시작)
검토 필요(review) 표시 — 점수판 판독기는 ZA 중계 전용이라 쓰지 않고, 영상 신호만 사용:
 R1 경기 구간 < 3.0초 (포인트가 아닐 수 있음)
 R2 경기 구간 > 40초 (여러 포인트 의심)
 R3 앞·뒤 코트 후보와 1.0초 이내로 이어짐 (한 포인트가 장면 전환으로 나뉘었거나 점프 컷 의심)
 R4 구간 안 코트 아닌 표본 비율 > 15% (다른 화면 섞임)
 R5 점수판 표시 없음 비율 > 50% (리플레이 화면 의심: 이 중계는 실시간 화면 왼쪽 아래에 점수판이 항상 있음)
 신뢰도: high = 표시 없음 / review = R1–R4 중 하나 이상(목록에 포함, 사람이 '영상 구간 문제'로 판정, 임의로 나누거나 합치지 않음)
        / excluded = R5(리플레이·소개 화면 의심) — 진행률 분모에서 빼고 '자동 제외' 필터로만 표시(사람이 보고 포인트면 라벨 가능)
 자동 제외: 코트 화면이 아닌 구간(광고·확대·관중·벤치·그래픽)은 후보가 되지 않음
출력: results/points_af.json, results/points_af.sha256, results/videos_manifest.json, sheets/points_S*_NN.jpg
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]; PROJECT = ROOT.parents[1]
VID = PROJECT / 'match-videos/alcaraz-fritz'
SETS = {'S1': VID / '알카프리츠1SET.mp4', 'S2': VID / '알카프리츠2SET.mp4', 'S3': VID / '알카프리츠3SET.mp4'}
CUT, COURT, MIN_SEC, POST_MAX, STEP = 0.35, 0.30, 2.5, 5.0, 5
SHORT, LONG, ADJ, MIXED, NOSB = 3.0, 40.0, 1.0, 0.15, 0.5


def court_af(frame):
    s = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)[27:81, 16:144]
    h, sat, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return float(((h >= 60) & (h <= 85) & (sat >= 20) & (sat <= 100) & (v >= 90)).mean())


def sb_crop(frame):
    """왼쪽 아래 점수판 영역(1830×1032 기준 x 40–300, y 880–990 비율) → 회색 64×24"""
    H, W = frame.shape[:2]
    c = frame[int(H * 0.853):int(H * 0.96), int(W * 0.022):int(W * 0.165)]
    return cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (64, 24), interpolation=cv2.INTER_AREA).astype(np.float32)


def sha256(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def main():
    videos = {k: {'path': str(p), 'filename': p.name, 'size': p.stat().st_size, 'sha256': sha256(p)} for k, p in SETS.items()}
    out = {'settings': __doc__, 'session_id': 'alcaraz_fritz_match_01', 'match_note': '1–3세트는 같은 경기(하나의 독립 경기로 관리)',
           'labels_used': False, 'model_used': False, 'scoreboard_values_used': False, 'videos': videos, 'points': []}
    summary = {}
    for key, path in SETS.items():
        z = np.load(ROOT / f'results/probe_{key}.npz'); d, t = z['dist'], z['t_ms'] / 1000.0; n = len(d)
        fps_nominal = float(np.median(np.diff(t))) and 1.0 / float(np.median(np.diff(t)))
        cap = cv2.VideoCapture(str(path))
        b = [0] + [int(i) for i in np.where(d > CUT)[0]] + [n]
        segs = [(a, e) for a, e in zip(b, b[1:]) if e > a]
        sb_ref = []; cand = []
        for a, e in segs:
            if t[e - 1] - t[a] < MIN_SEC:
                continue
            idx = list(range(a, e, STEP)); sc, crops = [], []
            for i in idx:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read()
                if not ok:
                    sc.append(0.0); crops.append(None); continue
                sc.append(court_af(f)); crops.append(sb_crop(f))
            sc = np.array(sc)
            if np.median(sc) < COURT:
                continue
            on = np.where(sc >= COURT)[0]
            a2, e2 = idx[on[0]], min(e, idx[on[-1]] + STEP)
            if t[e2 - 1] - t[a2] < MIN_SEC:
                continue
            inside = [k for k in range(len(idx)) if a2 <= idx[k] < e2]
            cand.append({'a': a2, 'e': e2, 'a0': a, 'e0': e, 'court_median': float(np.median(sc[inside])),
                         'noncourt_frac': float(np.mean(sc[inside] < COURT)), 'crops': [crops[k] for k in inside if sc[k] >= COURT and crops[k] is not None]})
            sb_ref += cand[-1]['crops'][:3]
        # 점수판 기준 모양: 코트 후보 표본 점수판 영역의 중앙값(점수 숫자는 바뀌어도 상자·국기 모양은 같음)
        ref = np.median(np.stack(sb_ref), axis=0)
        def sb_present(c):
            x = (c - c.mean()) / (c.std() + 1e-6); r = (ref - ref.mean()) / (ref.std() + 1e-6)
            return float((x * r).mean()) > 0.5
        pts = []
        for k, c in enumerate(cand):
            nxt = cand[k + 1]['a'] if k + 1 < len(cand) else n
            prv = cand[k - 1]['e'] if k > 0 else None
            a, e = c['a'], c['e']; pe = min(e + int(POST_MAX * fps_nominal), nxt)
            play = round(float(t[e - 1] - t[a] + 1.0 / fps_nominal), 2)
            nosb = float(np.mean([not sb_present(x) for x in c['crops']])) if c['crops'] else 1.0
            reasons = []
            if play < SHORT: reasons.append(f'R1 짧은 코트 구간 {play}초(포인트 아닐 수 있음)')
            if play > LONG: reasons.append(f'R2 긴 구간 {play}초(여러 포인트 의심)')
            if k + 1 < len(cand) and (t[cand[k + 1]['a']] - t[e - 1]) < ADJ: reasons.append('R3 다음 코트 후보와 1초 안에 이어짐(분할·점프 컷 의심)')
            if prv is not None and (t[a] - t[prv - 1]) < ADJ: reasons.append('R3 직전 코트 후보와 1초 안에 이어짐(분할·점프 컷 의심)')
            if c['noncourt_frac'] > MIXED: reasons.append(f'R4 구간 안 코트 아닌 표본 {c["noncourt_frac"]:.0%}')
            if nosb > NOSB: reasons.append(f'R5 점수판 없는 표본 {nosb:.0%}(리플레이 화면 의심)')
            pts.append({'point_id': f'AF_{key}_P{len(pts) + 1:03d}', 'set_key': key, 'frame_window': [a, e],
                        'start_seconds': round(float(t[a]), 3), 'end_seconds': round(float(t[e - 1] + 1.0 / fps_nominal), 3),
                        'play_seconds': play, 'post_end_seconds': round(float(t[pe - 1] + 1.0 / fps_nominal), 3) if pe > e else round(float(t[e - 1]), 3),
                        'trimmed_seconds': [round(float(t[a] - t[c['a0']]), 2), round(float(t[c['e0'] - 1] - t[e - 1]), 2)],
                        'court_median': round(c['court_median'], 3), 'scoreboard_absent_frac': round(nosb, 2),
                        'confidence': 'excluded' if nosb > NOSB else ('high' if not reasons else 'review'), 'reasons': reasons})
        cap.release()
        out['points'] += pts
        summary[key] = {'cut_segments': len(segs), 'candidates': len(pts), 'high': sum(p['confidence'] == 'high' for p in pts),
                        'review': sum(p['confidence'] == 'review' for p in pts), 'excluded': sum(p['confidence'] == 'excluded' for p in pts)}
        print(key, summary[key], flush=True)
    out['summary'] = summary
    pj = ROOT / 'results/points_af.json'
    pj.write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    (ROOT / 'results/points_af.sha256').write_text(f'{sha256(pj)}  results/points_af.json\n')
    (ROOT / 'results/videos_manifest.json').write_text(json.dumps(videos, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    if '--sheets' in sys.argv:
        make_sheets(out)


def make_sheets(out):
    caps = {k: cv2.VideoCapture(str(p)) for k, p in SETS.items()}
    for key in SETS:
        rows = []
        for p in [q for q in out['points'] if q['set_key'] == key]:
            cap = caps[key]; a, e = p['frame_window']
            idx = [a, a + (e - a) // 3, a + 2 * (e - a) // 3, e - 1, min(e + 45, int(cap.get(7)) - 1)]
            tiles = []
            for i in idx:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read()
                tile = cv2.resize(f, (256, 144)) if ok else np.zeros((144, 256, 3), np.uint8)
                tiles.append(tile)
            lab = np.full((144, 190, 3), 255, np.uint8)
            cv2.putText(lab, p['point_id'][3:], (4, 30), 0, 0.6, (0, 0, 0), 2)
            cv2.putText(lab, f"{p['start_seconds']:.1f}s +{p['play_seconds']}s", (4, 60), 0, 0.45, (0, 0, 0), 1)
            cv2.putText(lab, p['confidence'], (4, 90), 0, 0.55, (0, 0, 200) if p['confidence'] != 'high' else (0, 120, 0), 2)
            cv2.putText(lab, ' '.join(r[:2] for r in p['reasons']), (4, 120), 0, 0.45, (0, 0, 200), 1)
            rows.append(np.hstack([lab] + tiles))
        for k in range(0, len(rows), 10):
            cv2.imwrite(str(ROOT / f'sheets/points_{key}_{k // 10:02d}.jpg'), np.vstack(rows[k:k + 10]), [cv2.IMWRITE_JPEG_QUALITY, 70])


if __name__ == '__main__':
    main()
