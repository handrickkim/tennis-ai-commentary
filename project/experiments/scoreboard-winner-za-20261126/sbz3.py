"""v3 판독기 — sbz.py(v2) 위에 일반화 수정 2가지만 추가. 판정 규칙(엄격·완화·중간 점수 변화·코트 교대)은 sbz.py 의 것을 그대로 호출.

AF 의 정답·기존 예측·점수 판독 결과로 값을 맞추지 않았다. 모든 기준값은 ZA 화면 측정값이다.
수정 1 — 크기 정규화: 검출된 게임 칸(두 줄) 높이를 ZA 기준 CH0=73px 로 맞추도록 점수판 영역을 다시 표본화한 뒤
          (축소 INTER_AREA / 확대 INTER_CUBIC) 흰 글자를 뽑는다. 이후 24×48 정규화는 v2 와 같음.
수정 2 — 포인트 칸 경계: 게임 칸 오른쪽에서 열마다 '칸 위·아래 여백 띠'(줄 높이의 8–20%, 80–92%)의 어두운(V<120) 비율을 보고,
          둘의 평균 ≥ 0.5 인 열이 이어지는 동안만 칸으로 본다(연속 2열 실패 시 끝). 글자는 여백 띠에 닿지 않으므로 글자 열도 칸에 포함되고,
          코트(밝음)는 제외된다. 최대 폭 1.3×게임 칸 폭(v2 창 폭 — 상자가 더 일찍 끝날 때만 창을 줄임). ZA 측정: 칸 폭 ≈ 1.1×게임 칸 폭, 여백 띠 칸 안 1.0 / 밖 0.0.
임계값 TH: build_templates_v3.py 가 ZA 1·2세트 교차(한 세트로 만든 템플릿 → 다른 세트 표본) 정상·오인식 거리 분포로 정해 templates_v3.json 에 기록.
ZA 에서 검증하지 못한 값(게임 7, 타이브레이크 9 이상 등)은 템플릿이 없으므로 판독 불가 → 그 시점 상태 없음 → 판단불가.
"""
from __future__ import annotations
import json
from pathlib import Path
import cv2, numpy as np
import sbz  # v2 — 판정 규칙 재사용(수정 없음)

HERE = Path(__file__).resolve().parent
GH, GW, REG, STEP = sbz.GH, sbz.GW, sbz.REG, sbz.STEP
CH0 = 73            # ZA 게임 칸(두 줄) 높이 px — ZA 6장 측정 72–73
CELL_MAX = 1.3      # 포인트 칸 최대 폭(게임 칸 폭 배수) = v2 창 폭. 시도1(2.0)은 ZA 에서 칸 옆 어두운 배경까지 칸으로 잡아 판독 실패(results/v3_trial1)
norm_glyph = sbz.norm_glyph


def _blue_rows(r, h):
    hsv = cv2.cvtColor(r, cv2.COLOR_BGR2HSV); H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    blue = ((H >= 100) & (H <= 128) & (S > 200) & (V > 140)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(blue, 8)
    fill = lambda i: st[i, 4] > 0.6 * st[i, 2] * st[i, 3]
    one = [i for i in range(1, n) if 0.06 * h <= st[i, 3] <= 0.14 * h and 0.25 <= st[i, 2] / st[i, 3] <= 0.7 and fill(i)]
    if one:
        i = max(one, key=lambda k: st[k, 4]); bx0, by0, cw, ch = (int(v) for v in st[i, :4]); mid = by0 + ch // 2
        return bx0, by0, cw, ch, ((by0, mid), (mid, by0 + ch - 1))
    cells = [i for i in range(1, n) if 0.03 * h <= st[i, 3] <= 0.07 * h and 0.5 <= st[i, 2] / st[i, 3] <= 1.4 and fill(i)]
    pairs = [(a, b) for a in cells for b in cells if a != b and abs(st[a, 0] - st[b, 0]) <= 3 and abs(st[a, 2] - st[b, 2]) <= 4
             and 0 <= st[b, 1] - (st[a, 1] + st[a, 3]) <= 0.4 * st[a, 3]]
    if not pairs:
        return None
    a, b = max(pairs, key=lambda p: st[p[0], 4] + st[p[1], 4])
    bx0, by0, cw = int(st[a, 0]), int(st[a, 1]), int(max(st[a, 2], st[b, 2])); ch = int(st[b, 1] + st[b, 3] - by0)
    return bx0, by0, cw, ch, ((int(st[a, 1]), int(st[a, 1] + st[a, 3] - 1)), (int(st[b, 1]), int(st[b, 1] + st[b, 3] - 1)))


def cell_extent(V, ya, yb, x0, cw):
    """포인트 칸 [x0, x1) — 위·아래 여백 띠가 어두운 열이 이어지는 동안"""
    rh = yb - ya; t0, t1 = ya + int(.08 * rh), ya + max(int(.2 * rh), int(.08 * rh) + 1)
    b0, b1 = yb - max(int(.2 * rh), int(.08 * rh) + 1), yb - int(.08 * rh)
    xmax = min(V.shape[1], x0 + int(CELL_MAX * cw)); x, miss, last = x0, 0, x0
    while x < xmax:
        q = 0.5 * (np.mean(V[t0:t1, x] < 120) + np.mean(V[b0:b1, x] < 120))
        if q >= 0.5: last, miss = x + 1, 0
        else:
            miss += 1
            if miss >= 2: break
        x += 1
    return x0, last


def analyse(frame):
    h, w = frame.shape[:2]
    y0, x0 = int(REG[0] * h), int(REG[2] * w)
    r = frame[y0:int(REG[1] * h), x0:int(REG[3] * w)]
    det = _blue_rows(r, h)
    if det is None:
        return {'present': False}
    s = CH0 / det[3]
    if abs(s - 1) > 0.03:   # 수정 1: 크기 정규화 후 다시 검출(같은 규칙, 화면 높이도 같은 배율)
        r = cv2.resize(r, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        det = _blue_rows(r, h * s)
        if det is None:
            return {'present': False}
    bx0, by0, cw, ch, rows_ = det; bx1, by1 = bx0 + cw - 1, by0 + ch - 1
    hsv = cv2.cvtColor(r, cv2.COLOR_BGR2HSV); S, V = hsv[..., 1], hsv[..., 2]
    white = (S < 70) & (V > 170)
    res = {'present': True, 'scale': round(s, 3), 'blue_scaled': [bx0, by0, bx1, by1], 'glyphs': [], 'point_cell_dark': [], 'point_cell_w': []}
    m = max(2, ch // 30)
    for ya, yb in rows_:
        game = white[ya + m:yb - m, bx0 + m:bx1 - m]
        px0, px1 = cell_extent(V, ya, yb, bx1 + m + 1, cw)   # 수정 2
        cell = V[ya + m:yb - m, px0:px1]
        dark = float(np.mean(cell < 120)) if cell.size and px1 - px0 >= 0.3 * cw else 0.0
        res['glyphs'] += [norm_glyph(game), norm_glyph(white[ya + m:yb - m, px0:px1]) if dark > 0.35 else None]
        res['point_cell_dark'].append(round(dark, 2)); res['point_cell_w'].append(round((px1 - px0) / cw, 2))
    rh = ch / 2; dot = ((S > 120) & (V > 180)).astype(np.uint8); cnt = []
    for ya, yb in rows_:
        nn, _, s2, _ = cv2.connectedComponentsWithStats(dot[ya:yb + 1, :bx0], 8)
        cnt.append(sum(int(s2[k, 4]) for k in range(1, nn) if 0.6 <= s2[k, 2] / max(1, s2[k, 3]) <= 1.6
                       and 0.01 * rh * rh <= s2[k, 4] <= 0.08 * rh * rh and s2[k, 3] <= 0.4 * rh))
    res['dot_px'] = cnt
    res['dot_row'] = (1 if cnt[0] > cnt[1] else 2) if max(cnt) > 0 and min(cnt) == 0 else None
    return res


def scan(video_path):
    cap = cv2.VideoCapture(str(video_path)); nxt = 0.0; T, P, D, DP, GL = [], [], [], [], []
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t + 1e-6 < nxt:
            continue
        ok, f = cap.retrieve(); nxt += STEP
        a = analyse(f); T.append(t); P.append(a['present']); D.append(a.get('dot_row') or 0); DP.append(a.get('dot_px', [0, 0]))
        gl = a.get('glyphs', [None] * 4)
        GL.append(np.concatenate([np.stack([x if x is not None else np.zeros((GH, GW), bool) for x in gl]).reshape(4, -1),
                                  np.array([[x is not None] for x in gl])], 1))
    return {'t': np.array(T), 'present': np.array(P), 'dot_row': np.array(D), 'dot_px': np.array(DP), 'glyph': np.array(GL)}


def load_templates(path=HERE / 'templates_v3.npz'):
    z = np.load(path); meta = json.loads((HERE / 'templates_v3.json').read_text())
    T = {k: (z[k].reshape(len(z[k]), -1), z[k + '_label']) for k in ('game', 'point')}
    T['TH'] = meta['TH']
    return T


def classify(vec, kind, T):
    reps, lab = T[kind]; d = np.mean(reps != vec[None], 1); j = int(np.argmin(d))
    return str(lab[j]) if d[j] < T['TH'][kind] else None


def timeline(z, T):
    out = []
    for i, t in enumerate(z['t']):
        rec = {'t': round(float(t), 3), 'present': bool(z['present'][i]), 'dot_row': int(z['dot_row'][i]) or None, 'state': None}
        if rec['present']:
            g = z['glyph'][i]; vals = []
            for k in range(4):
                kind = 'game' if k % 2 == 0 else 'point'
                vals.append(('' if kind == 'point' else None) if not g[k, -1] else classify(g[k, :-1], kind, T))
            if None not in vals and vals[0].isdigit() and vals[2].isdigit():
                rec['state'] = (int(vals[0]), vals[1], int(vals[2]), vals[3])
        out.append(rec)
    return out


TB_MAX_VALIDATED = 8   # ZA 타이브레이크에서 검증된 최대 포인트 값(templates_v3: 0–8)
GUARD_REASON = 'ZA 미검증 숫자 범위(타이브레이크 9 이상 가능)'


def tb_guard(rec, RS, start):
    """요구 7: ZA 에서 검증하지 못한 숫자를 추정하지 않음.
    ZA 값 하나 빼기 점검(unseen_value_check_v3.py)에서 본 적 없는 한 자리 숫자는 대부분 다른 숫자로 TH 안에 들어왔다 → 판독기만으로는 '판독 불가'가 보장되지 않음.
    타이브레이크(게임 6-6)에서 시작 전·종료 후·다음 화면 중 하나라도 포인트 값 ≥ 8 이 읽히거나, 같은 세트 영상에서 이 포인트 이전 타이브레이크에
    ≥ 8 이 읽힌 적이 있으면 9 이상이 화면에 있을 수 있으므로 판단불가.
    (게임 7 은 세트 마지막 포인트 뒤에만 나오며, 7 이 다른 숫자로 읽히면 '한 포인트 변화로 설명 안 됨'이 되어 이미 판단불가)"""
    B = rec['before'] and rec['before']['state']
    if not B or not (B[0] == 6 and B[2] == 6):
        return rec
    hi = lambda st: st and st[0] == 6 and st[2] == 6 and any(str(v).isdigit() and int(v) >= TB_MAX_VALIDATED for v in (st[1], st[3]))
    now = any(hi(rec[k] and rec[k]['state']) for k in ('before', 'after', 'next'))
    past = any(hi(r['state']) for r in RS if r['t0'] < start)
    rec['tb_guard'] = bool(now or past)
    if rec['tb_guard']:
        for m in ('strict', 'relaxed'):
            if rec[m]['pred_winner_side']:
                rec[m]['pred_winner_side'] = None; rec[m]['undecided_reason'] = GUARD_REASON
    return rec
