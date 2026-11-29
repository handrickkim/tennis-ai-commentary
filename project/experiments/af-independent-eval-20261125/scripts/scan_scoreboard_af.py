"""AF 세트 영상 전체의 구간 경계 검사 신호 (CPU, 원본 MP4 읽기만, 모델·라벨 미사용).

포인트 구간과 무관하게 '영상 시각' 기준 신호만 만든다. 구간을 고치면 라벨 서버가 새 구간에 맞춰 다시 판정한다.
 1) 점수판 숫자 구간(score runs): 0.25초마다 왼쪽 아래 점수판의 숫자 열(x 14.8%–세트별 오른쪽 끝, y 85.2–95.2%)을
    이진화(>140)해 비교. 이웃 4표본(1초) 평균 모양이 0.8% 넘게 다르고 1–3초 뒤에도 다르면(지속) 점수 변경으로 본다.
    (표본 확인: 같은 점수 안의 잡음 ≤ 0.35%, 실제 점수 변경 ≥ 1.2%. 선수 이름 영어↔한글 전환은 이 영역 밖)
    점수판이 없는 표본(리플레이·확대 화면 그래픽)은 구간에서 뺀다 — segment_af.py 와 같은 점수판 모양 상관 판정.
    같은 숫자 모양이면 같은 run_id 를 준다(이전 구간들과 비교).
 2) 장면 전환(cut): probe 의 히스토그램 Bhattacharyya > 0.35
 3) 점프 컷(jump): 히스토그램은 비슷한데 프레임 차이(mad)가 max(8, 주변 2초 중앙값 × 6)를 넘는 순간
    (편집으로 같은 와이드 화면 두 장면을 붙인 경우)
점수 숫자를 읽지 않는다(값 판독 없음). '바뀌었는가'만 쓴다. 첫 서브 폴트 → 두 번째 서브는 점수가 바뀌지 않으므로 분리 신호가 아니다.
출력: results/segment_signals_af.json
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]
STEP, WIN, CHANGE, SAME, MIN_RUN = 0.25, 4, 0.008, 0.006, 0.75
AREA = 96 * 104   # 차이 비율의 분모: 1세트 숫자 영역 면적(세트마다 같은 기준)


# 점수판은 세트가 진행되면 지난 세트 열이 붙어 오른쪽으로 넓어진다 → 세트별 오른쪽 끝(화면 폭 비율)
RIGHT = {'S1': 0.199, 'S2': 0.223, 'S3': 0.2475}   # 점수판 상자 오른쪽 끝 실측(어두운 상자 열) 바로 안쪽 — 코트(선수 발) 제외
X0 = 0.148


def digits(frame, right):
    H, W = frame.shape[:2]
    c = frame[int(H * 0.852):int(H * 0.952), int(W * X0):int(W * right)]
    w = int(round(96 * (right - X0) / 0.054))   # 1세트 영역(폭 96)과 같은 화소 밀도 → 차이 비율을 1세트 면적 기준으로 환산
    return (cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (w, 104), interpolation=cv2.INTER_AREA) > 140)


def sb_crop(frame):   # segment_af.py 와 같은 점수판 전체 영역
    H, W = frame.shape[:2]
    c = frame[int(H * 0.853):int(H * 0.96), int(W * 0.022):int(W * 0.165)]
    return cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (64, 24), interpolation=cv2.INTER_AREA).astype(np.float32)


def zn(x):
    return (x - x.mean()) / (x.std() + 1e-6)


def scan(key, path, pts):
    cap = cv2.VideoCapture(str(path)); T, D, C = [], [], []; last = -1e9
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if t - last < STEP - 1e-3:
            continue
        ok, f = cap.retrieve()
        if not ok:
            break
        last = t; T.append(t); D.append(digits(f, RIGHT[key])); C.append(sb_crop(f))
    cap.release()
    T = np.array(T); D = np.stack(D).astype(np.float32); C = np.stack(C)
    # 점수판 기준 모양: 신뢰 높은 후보 구간 표본의 중앙값(segment_af.py 와 같은 방식)
    inside = np.zeros(len(T), bool)
    for p in pts:
        if p['confidence'] == 'high':
            inside |= (T >= p['start_seconds']) & (T <= p['end_seconds'])
    ref = zn(np.median(C[inside], axis=0))
    present = np.array([float((zn(c) * ref).mean()) > 0.5 for c in C])
    # 점수 변경: 앞 1초·뒤 1초 평균 모양 비교(둘 다 점수판이 있을 때)
    step = np.zeros(len(T))
    for i in range(WIN, len(T) - WIN + 1):
        if present[i - WIN:i + WIN].all():
            a = D[i - WIN:i].mean(0) > 0.5; b = D[i:i + WIN].mean(0) > 0.5
            d1 = float((a != b).sum()) / AREA
            # 지속 확인: 1–3초 뒤(점수판 있는 표본)도 이전과 달라야 함 — 잠깐 가렸다 돌아오는 변화(선수 발 등) 제외
            later = [k for k in range(i + WIN, min(len(T), i + 3 * WIN)) if present[k]]
            if d1 > CHANGE and len(later) >= WIN:
                c = D[later].mean(0) > 0.5
                d1 = min(d1, float((a != c).sum()) / AREA)
            step[i] = d1
    changes = []
    i = 0
    while i < len(T):
        if step[i] > CHANGE:
            j = i
            while j + 1 < len(T) and step[j + 1] > CHANGE and j + 1 - i < 2 * WIN:
                j += 1
            k = i + int(np.argmax(step[i:j + 1]))
            changes.append({'t': round(float(T[k]), 2), 'diff': round(float(step[k]), 4)}); i = j + 1
        else:
            i += 1
    # 점수 구간(run): 점수판이 있고 변경 사이의 구간, 같은 모양끼리 같은 id
    cut_idx = sorted({int(np.searchsorted(T, c['t'])) for c in changes})
    bounds = [0] + cut_idx + [len(T)]
    protos, runs = [], []
    for a, b in zip(bounds, bounds[1:]):
        idx = [k for k in range(a, b) if present[k]]
        if not idx:
            continue
        # 점수판이 끊기면(리플레이 등) 연속 부분마다 나눈다
        groups, cur = [], [idx[0]]
        for k in idx[1:]:
            if k == cur[-1] + 1:
                cur.append(k)
            else:
                groups.append(cur); cur = [k]
        groups.append(cur)
        for g in groups:
            if T[g[-1]] - T[g[0]] + STEP < MIN_RUN:
                continue
            m = D[g].mean(0) > 0.5
            rid = next((n for n, pr in enumerate(protos) if float((pr != m).sum()) / AREA <= SAME), None)
            if rid is None:
                protos.append(m); rid = len(protos) - 1
            runs.append([round(float(T[g[0]]), 2), round(float(T[g[-1]] + STEP), 2), rid])
    z = np.load(ROOT / f'results/probe_{key}.npz'); tm = z['t_ms'] / 1000.0; mad = z['mad']; dist = z['dist']
    cuts = [round(float(tm[i]), 3) for i in np.where(dist > 0.35)[0]]
    jumps = []
    fps = 1.0 / float(np.median(np.diff(tm)))
    w = int(2 * fps)
    for i in np.where((mad > 8) & (dist <= 0.35))[0]:
        loc = np.median(mad[max(1, i - w):i + w])
        if mad[i] > max(8.0, 6 * loc) and (not jumps or tm[i] - jumps[-1] > 0.5):
            jumps.append(round(float(tm[i]), 3))
    return {'duration': round(float(tm[-1]) + 1.0 / fps, 3), 'sample_step': STEP, 'present_frac': round(float(present.mean()), 3),
            'absent_spans': spans(T, ~present), 'score_changes': changes, 'score_runs': runs, 'cuts': cuts, 'jumps': jumps}


def spans(T, mask):
    out, start = [], None
    for k, m in enumerate(mask):
        if m and start is None:
            start = k
        if (not m or k == len(mask) - 1) and start is not None:
            end = k if not m else k + 1
            if T[min(end, len(T) - 1)] - T[start] >= 0.5:
                out.append([round(float(T[start]), 2), round(float(T[min(end, len(T) - 1)]), 2)])
            start = None
    return out


def main():
    doc = json.loads((ROOT / 'results/points_af.json').read_text(encoding='utf-8'))
    out = {'about': __doc__, 'labels_used': False, 'model_used': False, 'scoreboard_values_read': False,
           'thresholds': {'step': STEP, 'window': WIN, 'change': CHANGE, 'same': SAME, 'min_run': MIN_RUN}, 'sets': {}}
    for key in sys.argv[1:] or ['S1', 'S2', 'S3']:
        t0 = time.time()
        out['sets'][key] = scan(key, doc['videos'][key]['path'], [p for p in doc['points'] if p['set_key'] == key])
        s = out['sets'][key]
        print(key, f'{time.time() - t0:.0f}s', 'changes', len(s['score_changes']), 'runs', len(s['score_runs']), 'jumps', len(s['jumps']), flush=True)
    (ROOT / 'results/segment_signals_af.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
