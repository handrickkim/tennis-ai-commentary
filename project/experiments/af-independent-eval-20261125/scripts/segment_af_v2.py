"""AF 포인트 자동 분할 v2 (비교용 별도 결과, CPU, 원본 MP4 읽기만, 라벨·모델 미사용).
기존 results/points_af.json(v1, 124 후보)·라벨·화면용 구간은 바꾸지 않는다. 출력: results/points_af_v2.json, results/segmentation_v1_v2.json

v1 대비 최소 수정(ZA 규칙과의 차이를 줄이는 방향):
 M0 표본 측정을 순차 디코딩으로 — v1 은 CAP_PROP_POS_FRAMES 이동으로 표본을 읽었는데, 1세트(가변 프레임률)에서는 이동한 위치가
    실제 프레임과 어긋나 앞부분 잘라내기가 0.5–1.1초 과하게 일어났다(서브 동작이 잘림, 1세트 17개). ZA 는 probe 배열(순차)로 잘라내서 이 문제가 없었다.
 M1 와이드 화면 판정 강화 — ZA 는 court_score ≥ 0.90(코트 전경만 통과)이었으나 v1 의 court_af ≥ 0.30 은
    '코트색 배경 앞 선수 클로즈업'(S1_P007, S1_P024)도 통과시켰다. 표본마다
      wide = court_af ≥ 0.30 AND 화면 위 20% 코트색 < 0.05 AND 화면 아래 20% 코트색 < 0.15
    (실측: 와이드 화면은 위·아래 띠 코트색 0.00, 클로즈업·리플레이 0.25–0.90)
    후보 = 장면 전환 사이 구간 중 wide 표본 비율 ≥ 0.5, 앞뒤 wide 아닌 표본은 잘라냄(v1 trim 과 같은 방식)
 M2 리플레이 제외 조건 — v1 R5(점수판 없음 > 50% → 자동 제외)는 경기 시작 직후 점수판이 아직 안 뜬 실제 경기(S1_P001)도 뺐다.
    v2: 점수판 없음 > 50% 이고 (잘라내기 전) wide 아닌 표본 ≥ 30% 일 때만 리플레이로 제외.
        wide 표본이 절반 미만인 화면(클로즈업·리플레이)도 지우지 않고 '제외(M1)'로 남겨 사람이 볼 수 있게 한다.
        점수판 없음 > 50% 인데 와이드 화면이면 → 검토(실제 경기일 수 있음)
 M3 앞쪽 리플레이 붙음 — 구간 시작부의 점수판 없는 부분에 wide 아닌 표본이 30% 이상이고 그 뒤 점수판이 나타나면
    시작을 점수판 나타난 시각으로 옮기고 검토 표시(S1_P014 유형)
 M4 R3(앞뒤 후보와 1초 안) 대체 — 편집으로 포인트가 바로 붙는 것은 정상. ZA 연속성 검사(C)처럼
    '앞 구간 끝 ~ 뒤 구간 시작 점수판 같음 + 앞 구간 끝 무렵 득점 반영 없음'일 때만 병합 의심(검토)
 M5 한 구간 안 여러 포인트 의심 — ZA 검사(B: 점수 변화 후 3초 넘게 경기 지속)와 같은 취지.
    구간 시작 1.5초 뒤 ~ 끝 2.5초 전에 (a) 점수판 숫자 변경 또는 (b) 점수판이 새로 나타남 → 분리 의심(검토, 제안 시각만 기록, 자동 분리 안 함)
 유지: 장면 전환 Bhattacharyya > 0.35, 최소 길이 2.5초, 종료 후 구간 ≤ 5초, R1(< 3초), R2(> 40초)
 R4(코트 아닌 표본 > 15%)는 M1 의 앞뒤 잘라내기 후 '구간 안 wide 아닌 연속 1초 이상'(검토)으로 바꿈
신호 파일: results/probe_S*.npz(장면 전환), results/segment_signals_af.json(점수판 숫자 변경·점수판 없는 구간; 숫자 값은 읽지 않음)
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from segment_af import SETS, CUT, COURT, MIN_SEC, POST_MAX, STEP, SHORT, LONG, NOSB, court_af  # noqa: E402

TOP_MAX, BOTTOM_MAX, WIDE_FRAC, REPLAY_NONWIDE, INNER_RUN = 0.05, 0.15, 0.5, 0.30, 1.0
SPLIT_LEAD, SPLIT_TAIL, MERGE_GAP = 1.5, 2.5, 1.5


def bands(frame):
    s = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA); hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 0] >= 60) & (hsv[..., 0] <= 85) & (hsv[..., 1] >= 20) & (hsv[..., 1] <= 100) & (hsv[..., 2] >= 90)
    return float(m[0:18].mean()), float(m[72:90].mean())


def is_wide(c, top, bottom):
    return c >= COURT and top < TOP_MAX and bottom < BOTTOM_MAX


def absent_frac(spans, s, e):
    return sum(max(0.0, min(e, b) - max(s, a)) for a, b in spans) / max(1e-6, e - s)


def run_near(runs, t, direction):
    for k in range(9):
        x = t + direction * 0.25 * k
        for a, b, rid in runs:
            if a - 0.01 <= x <= b + 0.01:
                return rid
    return None


def clock(t):
    return f'{int(t // 60)}:{t - 60 * int(t // 60):04.1f}'


def segment(key, path, sig):
    z = np.load(ROOT / f'results/probe_{key}.npz'); d, t = z['dist'], z['t_ms'] / 1000.0; n = len(d)
    fps = 1.0 / float(np.median(np.diff(t)))
    # 표본은 순차 디코딩으로 측정(1세트 가변 프레임률에서 CAP_PROP_POS_FRAMES 이동이 다른 프레임을 읽는 문제 회피 — v1 은 이동 방식)
    cap = cv2.VideoCapture(str(path)); feat = {}; i = 0
    while True:
        if not cap.grab():
            break
        if i % STEP == 0:
            okr, f = cap.retrieve()
            feat[i] = (court_af(f), *bands(f)) if okr else (0.0, 1.0, 1.0)
        i += 1
    cap.release()
    b = [0] + [int(i) for i in np.where(d > CUT)[0]] + [n]
    cand, log = [], []
    for a, e in zip(b, b[1:]):
        if e <= a or t[e - 1] - t[a] < MIN_SEC:
            continue
        idx = [i for i in range(a - a % STEP + (STEP if a % STEP else 0), e, STEP)]
        if len(idx) < 2:
            continue
        smp = [feat.get(i, (0.0, 1.0, 1.0)) for i in idx]
        wide = np.array([is_wide(*x) for x in smp]); court = np.array([x[0] for x in smp])
        entry = {'shot': [round(float(t[a]), 3), round(float(t[e - 1]), 3)], 'samples': len(idx), 'wide_frac': round(float(wide.mean()), 2),
                 'court_median': round(float(np.median(court)), 3), 'v1_court_pass': bool(np.median(court) >= COURT)}
        if wide.mean() < WIDE_FRAC:
            entry['result'] = 'not_wide'; log.append(entry)
            if np.median(court) >= COURT:   # v1 이면 후보였던 화면: 지우지 않고 '제외'로 남겨 사람이 볼 수 있게
                cand.append({'a': a, 'e': e, 'a0': a, 'e0': e, 'nonwide_pre': float(1 - wide.mean()), 'inner_nonwide_runs': [],
                             'court_median': float(np.median(court)), 'not_wide': True})
            continue
        on = np.where(wide)[0]; a2 = a if on[0] == 0 else idx[on[0]]; e2 = min(e, idx[on[-1]] + STEP)
        if t[e2 - 1] - t[a2] < MIN_SEC:
            entry['result'] = 'short_after_trim'; log.append(entry); continue
        inner = [k for k in range(len(idx)) if a2 <= idx[k] < e2]
        # 구간 안 wide 아닌 연속 구간(초)
        runs, cur = [], None
        for k in inner:
            if not wide[k]:
                cur = [t[idx[k]], t[min(idx[k] + STEP, n - 1)]] if cur is None else [cur[0], t[min(idx[k] + STEP, n - 1)]]
            elif cur:
                runs.append(cur); cur = None
        if cur:
            runs.append(cur)
        entry['result'] = 'candidate'; log.append(entry)
        cand.append({'a': a2, 'e': e2, 'a0': a, 'e0': e, 'nonwide_pre': float(1 - wide.mean()), 'inner_nonwide_runs': [[round(float(x), 2), round(float(y), 2)] for x, y in runs if y - x >= INNER_RUN],
                     'court_median': float(np.median(court[inner]))})
    pts = []
    for k, c in enumerate(cand):
        a, e = c['a'], c['e']; s, en = float(t[a]), float(t[e - 1] + 1.0 / fps); reasons = []; conf = 'high'; moved = None
        ab = absent_frac(sig['absent_spans'], s, en)
        # M3: 앞쪽 리플레이(점수판 없음 + wide 아닌 표본)가 붙은 경우 → 점수판이 나타난 시각부터
        lead = next(([x, y] for x, y in sig['absent_spans'] if x <= s + 0.3 and s + 1.0 < y < en - MIN_SEC), None)
        if lead and not c.get('not_wide') and c['nonwide_pre'] >= REPLAY_NONWIDE:
            moved = round(s, 3); s = float(lead[1]); a = int(np.searchsorted(t, s))
            reasons.append(f'M3 시작부 리플레이(점수판 없음·클로즈업) 잘라냄: {clock(moved)} → {clock(s)}')
            ab = absent_frac(sig['absent_spans'], s, en)
        play = round(en - s, 2)
        if c.get('not_wide'):
            conf = 'excluded'; reasons.append(f'M1 와이드 화면 아님(클로즈업·리플레이 각도 {c["nonwide_pre"]:.0%}) — v1 은 코트색만으로 후보였음')
        elif ab > NOSB and c['nonwide_pre'] >= REPLAY_NONWIDE:
            conf = 'excluded'; reasons.append(f'M2 리플레이 의심(점수판 없음 {ab:.0%} + 클로즈업·다른 각도 {c["nonwide_pre"]:.0%})')
        elif ab > NOSB:
            reasons.append(f'M2 점수판 없는 와이드 화면 {ab:.0%} — 경기 시작 직후 등 실제 경기일 수 있음(자동 제외 안 함)')
        if play < SHORT: reasons.append(f'R1 짧은 구간 {play}초')
        if play > LONG: reasons.append(f'R2 긴 구간 {play}초')
        for x, y in c['inner_nonwide_runs']:
            reasons.append(f'R4 구간 안 클로즈업·다른 화면 {clock(x)}–{clock(y)}')
        split = []
        for ch in sig['score_changes']:
            if s + SPLIT_LEAD <= ch['t'] <= en - SPLIT_TAIL:
                split.append({'t': ch['t'], 'signal': 'score_change'})
        for x, y in sig['absent_spans']:
            if s + SPLIT_LEAD <= y <= en - SPLIT_TAIL and x < y:
                split.append({'t': y, 'signal': 'scoreboard_appears'})
        if c.get('not_wide'):
            split = []
        for sp in split:
            reasons.append(f'M5 분리 의심: {clock(sp["t"])} {"점수판 숫자 변경" if sp["signal"] == "score_change" else "점수판 새로 나타남"} 뒤 {en - sp["t"]:.1f}초 계속')
        pts.append({'point_id': f'AF2_{key}_P{len(pts) + 1:03d}', 'set_key': key, 'frame_window': [a, e],
                    'start_seconds': round(s, 3), 'end_seconds': round(en, 3), 'play_seconds': play,
                    'shot_seconds': [round(float(t[c['a0']]), 3), round(float(t[c['e0'] - 1] + 1.0 / fps), 3)],
                    'start_moved_from': moved, 'court_median': round(c['court_median'], 3), 'nonwide_frac_before_trim': round(c['nonwide_pre'], 2),
                    'scoreboard_absent_frac': round(ab, 2), 'split_suggestions': split, 'confidence': conf, 'reasons': reasons})
    # M4: 병합 의심(이웃, 1.5초 미만 간격, 점수판 같음, 앞 구간 끝 무렵 득점 반영 없음)
    act = [p for p in pts if p['confidence'] != 'excluded']
    for p, q in zip(act, act[1:]):
        t0, t1 = p['end_seconds'], q['start_seconds']
        if t1 - t0 >= MERGE_GAP:
            continue
        ra, rb = run_near(sig['score_runs'], t0 - 0.5, -1), run_near(sig['score_runs'], t1 + 0.5, +1)
        between = any(t0 - SPLIT_TAIL < ch['t'] < t1 + 0.5 for ch in sig['score_changes'])
        if ra is not None and ra == rb and not between:
            p['reasons'].append(f'M4 병합 의심: 다음 구간 {q["point_id"]}와 {max(0, t1 - t0):.1f}초 간격·점수판 같음')
            q['reasons'].append(f'M4 병합 의심: 이전 구간 {p["point_id"]}와 {max(0, t1 - t0):.1f}초 간격·점수판 같음')
    for k, p in enumerate(pts):
        nxt = pts[k + 1]['start_seconds'] if k + 1 < len(pts) else sig['duration']
        p['post_end_seconds'] = round(max(p['end_seconds'], min(p['end_seconds'] + POST_MAX, nxt)), 3)
        if p['confidence'] != 'excluded' and p['reasons']:
            p['confidence'] = 'review'
    return pts, log


def overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def main():
    v1 = json.loads((ROOT / 'results/points_af.json').read_text(encoding='utf-8'))
    sig = json.loads((ROOT / 'results/segment_signals_af.json').read_text(encoding='utf-8'))['sets']
    out = {'settings': __doc__, 'note': '비교용. 라벨링 화면·라벨·v1 구간에는 반영하지 않음', 'labels_used': False, 'model_used': False,
           'base_v1_sha256': hashlib.sha256((ROOT / 'results/points_af.json').read_bytes()).hexdigest(), 'points': [], 'shot_log': {}}
    for key, path in SETS.items():
        pts, log = segment(key, path, sig[key]); out['points'] += pts; out['shot_log'][key] = log
        print(key, len(pts), 'candidates', {c: sum(p['confidence'] == c for p in pts) for c in ('high', 'review', 'excluded')}, flush=True)
    (ROOT / 'results/points_af_v2.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    # v1 ↔ v2 대응
    v2 = out['points']; rows = []
    for p in v1['points']:
        r = (p['start_seconds'], p['end_seconds'])
        m = [q for q in v2 if q['set_key'] == p['set_key'] and overlap(r, (q['start_seconds'], q['end_seconds'])) > 0.5]
        rows.append({'v1': p['point_id'], 'v1_range': list(r), 'v1_confidence': p['confidence'], 'v1_reasons': p['reasons'],
                     'v2': [q['point_id'] for q in m], 'v2_range': [[q['start_seconds'], q['end_seconds']] for q in m],
                     'v2_confidence': [q['confidence'] for q in m], 'v2_reasons': [q['reasons'] for q in m],
                     'change': 'removed' if not m else ('split' if len(m) > 1 else ('trimmed' if abs(m[0]['start_seconds'] - r[0]) > 0.4 or abs(m[0]['end_seconds'] - r[1]) > 0.4 else 'same'))})
    new = [q['point_id'] for q in v2 if not any(q['point_id'] in r['v2'] for r in rows)]
    summ = {}
    for key in SETS:
        a = [p for p in v1['points'] if p['set_key'] == key]; b = [q for q in v2 if q['set_key'] == key]
        summ[key] = {'v1_candidates': len(a), 'v1_targets': sum(p['confidence'] != 'excluded' for p in a), 'v1_review': sum(p['confidence'] == 'review' for p in a),
                     'v1_excluded': sum(p['confidence'] == 'excluded' for p in a),
                     'v2_candidates': len(b), 'v2_targets': sum(q['confidence'] != 'excluded' for q in b), 'v2_review': sum(q['confidence'] == 'review' for q in b),
                     'v2_excluded': sum(q['confidence'] == 'excluded' for q in b),
                     'v2_split_suspect': sum(bool(q['split_suggestions']) and q['confidence'] != 'excluded' for q in b),
                     'v2_merge_suspect': sum(any(r.startswith('M4') for r in q['reasons']) for q in b)}
    (ROOT / 'results/segmentation_v1_v2.json').write_text(json.dumps({'summary': summ, 'v1_to_v2': rows, 'v2_only': new}, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(summ, ensure_ascii=False))
    print('changes', {c: sum(r['change'] == c for r in rows) for c in ('same', 'trimmed', 'split', 'removed')}, 'v2_only', new)


if __name__ == '__main__':
    main()
