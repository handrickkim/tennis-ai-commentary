"""점수판 기반 득점 선수 판별 — ZA(즈베레프–알카라스)로만 개발한 범용 판독기 (CPU, OpenCV, 학습·GPU 없음).

AF 예비 실험(scoreboard-winner-af-20261126)의 템플릿·좌표·색 기준·수작업 분류는 쓰지 않는다. 기준값은 모두 ZA 화면 측정값.
판독(analyse)
  영역: 화면 왼쪽 아래(y 75–100%, x 0–40%)
  게임 칸: HSV 파랑(H 100–128, S>200, V>140) — 두 줄이 붙은 한 덩어리(높이 6–14%) 또는 줄마다 따로인 칸 두 개(높이 3–7%, 위아래 인접)
           (ZA 는 코트도 파랑이지만 채도 ≈138 로 칸(≈245)과 구분)
  포인트 칸: 게임 칸 바로 오른쪽(폭 1.3배) 어두운 칸(V<120 비율>0.35, ZA 반투명 칸 V≈85). 없으면 빈칸 = 게임 시작
  글자: 흰색(S<70, V>170) → 높이 24·가로 비율 유지 24×48 이진 배열
  서브 표시: 게임 칸 왼쪽 줄 띠에서 작고 정사각형에 가까운 밝은 유채색 점(S>120, V>180, 색 무관, 국기 줄무늬는 가로로 길어 제외)
             — 한 줄에만 있을 때
값: templates.npz(ZA 칸 모양 묶음에 사람이 글자 값을 붙임) 최근접, 해밍 거리 < TH 아니면 판독 불가
판정: scoreboard.decide(기존) — 시작 전 B, 종료 직후 A(엄격), 다음 화면 N(완화, A 가 B 와 같을 때만), 한 포인트 변화일 때만
화면 위치: 서브 표시 줄 + 서브 선수 화면 위치(기존 v3 'zverev_alcaraz_match_01' fold 어댑터의 저장된 서브 예측 —
           ZA 를 학습에 쓰지 않은 fold, AF 는 학습 이후 수집) + 같은 세트 코트 교대 규칙 교차 확인
"""
from __future__ import annotations
import sys
from collections import Counter
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / 'multimodal-varframes-scoreboard-20261122'))
import scoreboard as sb  # noqa: E402

GH, GW = 24, 48
REG = (0.75, 1.0, 0.0, 0.40)
TH, MINRUN, STEP = 0.08, 3, 0.25
OPP = {'위쪽': '아래쪽', '아래쪽': '위쪽'}


def norm_glyph(mask):
    ys, xs = np.nonzero(mask)
    if len(ys) < 6:
        return None
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255
    h, w = m.shape; nw = max(1, min(GW, round(w * GH / h)))
    small = cv2.resize(m, (nw, GH), interpolation=cv2.INTER_AREA) > 100
    out = np.zeros((GH, GW), bool); o = (GW - nw) // 2; out[:, o:o + nw] = small
    return out


def analyse(frame):
    h, w = frame.shape[:2]
    y0, x0 = int(REG[0] * h), int(REG[2] * w)
    r = frame[y0:int(REG[1] * h), x0:int(REG[3] * w)]
    hsv = cv2.cvtColor(r, cv2.COLOR_BGR2HSV); H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    blue = ((H >= 100) & (H <= 128) & (S > 200) & (V > 140)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(blue, 8)
    fill = lambda i: st[i, 4] > 0.6 * st[i, 2] * st[i, 3]
    # (a) 두 줄이 붙은 한 덩어리, (b) 줄마다 따로인 칸 두 개(위·아래로 붙어 있고 x 가 같음)
    rows_ = None
    one = [i for i in range(1, n) if 0.06 * h <= st[i, 3] <= 0.14 * h and 0.25 <= st[i, 2] / st[i, 3] <= 0.7 and fill(i)]
    if one:
        i = max(one, key=lambda k: st[k, 4]); bx0, by0, cw, ch = st[i, :4]; mid = by0 + ch // 2
        rows_ = ((by0, mid), (mid, by0 + ch - 1))
    else:
        cells = [i for i in range(1, n) if 0.03 * h <= st[i, 3] <= 0.07 * h and 0.5 <= st[i, 2] / st[i, 3] <= 1.4 and fill(i)]
        pairs = [(a, b) for a in cells for b in cells if a != b and abs(st[a, 0] - st[b, 0]) <= 3 and abs(st[a, 2] - st[b, 2]) <= 4
                 and 0 <= st[b, 1] - (st[a, 1] + st[a, 3]) <= 0.4 * st[a, 3]]
        if pairs:
            a, b = max(pairs, key=lambda p: st[p[0], 4] + st[p[1], 4])
            bx0, by0, cw = st[a, 0], st[a, 1], max(st[a, 2], st[b, 2]); ch = st[b, 1] + st[b, 3] - by0
            rows_ = ((st[a, 1], st[a, 1] + st[a, 3] - 1), (st[b, 1], st[b, 1] + st[b, 3] - 1))
    if rows_ is None:
        return {'present': False}
    bx1, by1 = bx0 + cw - 1, by0 + ch - 1
    white = (S < 70) & (V > 170)
    res = {'present': True, 'blue': [int(bx0 + x0), int(by0 + y0), int(bx1 + x0), int(by1 + y0)], 'glyphs': [], 'point_cell_dark': []}
    m = max(2, ch // 30)
    for ya, yb in rows_:
        game = white[ya + m:yb - m, bx0 + m:bx1 - m]
        px0, px1 = bx1 + m + 1, min(r.shape[1], bx1 + m + 1 + int(1.3 * cw))
        cell = V[ya + m:yb - m, px0:px1]
        dark = float(np.mean(cell < 120)) if cell.size else 0.0
        res['glyphs'] += [norm_glyph(game), norm_glyph(white[ya + m:yb - m, px0:px1]) if dark > 0.35 else None]
        res['point_cell_dark'].append(round(dark, 2))
    # 서브 표시: 게임 칸 왼쪽 줄 띠에서 '작고 거의 정사각형인' 밝고 채도 높은 점(국기 줄무늬는 가로로 길어 제외), 색 무관
    rh = ch / 2; dot = ((S > 120) & (V > 180)).astype(np.uint8)
    cnt = []
    for ya, yb in rows_:
        nn, _, s2, _ = cv2.connectedComponentsWithStats(dot[ya:yb + 1, :bx0], 8)
        cnt.append(sum(int(s2[k, 4]) for k in range(1, nn) if 0.6 <= s2[k, 2] / max(1, s2[k, 3]) <= 1.6
                       and 0.01 * rh * rh <= s2[k, 4] <= 0.08 * rh * rh and s2[k, 3] <= 0.4 * rh))
    res['dot_px'] = cnt
    res['dot_row'] = (1 if cnt[0] > cnt[1] else 2) if max(cnt) > 0 and min(cnt) == 0 else None
    return res


def scan(video_path):
    """0.25초마다(재생 시각 PTS, 순차 디코딩) analyse → dict of arrays"""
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


def load_templates(path=HERE / 'templates.npz'):
    z = np.load(path)
    return {k: (z[k].reshape(len(z[k]), -1), z[k + '_label']) for k in ('game', 'point')}


def classify(vec, kind, T):
    reps, lab = T[kind]; d = np.mean(reps != vec[None], 1); j = int(np.argmin(d))
    return str(lab[j]) if d[j] < TH else None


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


def runs(tl):
    rs = []; cur = None
    for r in tl:
        if r['state'] is not None and cur and cur['state'] == r['state'] and abs(r['t'] - cur['t1'] - STEP) < 0.06:
            cur['t1'] = r['t']; cur['dots'].append(r['dot_row']); cur['n'] += 1
        else:
            if cur and cur['n'] >= MINRUN: rs.append(cur)
            cur = {'state': r['state'], 't0': r['t'], 't1': r['t'], 'dots': [r['dot_row']], 'n': 1} if r['state'] is not None else None
    if cur and cur['n'] >= MINRUN: rs.append(cur)
    return rs


def pick(rs, a, b, latest=True):
    c = [r for r in rs if r['t1'] >= a and r['t0'] < b]
    if not c: return None
    return max(c, key=lambda r: r['t0']) if latest else min(c, key=lambda r: r['t0'])


def changeovers(state):
    g1, p1, g2, p2 = state; n = (g1 + g2 + 1) // 2
    if g1 == 6 and g2 == 6 and str(p1 or '0').isdigit() and str(p2 or '0').isdigit():
        n += (int(p1 or 0) + int(p2 or 0)) // 6
    return n


def decide_point(RS, start, end, nxt, server_side):
    """한 포인트 판정. RS = 해당 세트 영상의 안정 구간 목록. server_side = 자동 서브 위치(없으면 None)."""
    B = pick(RS, start - 1.0, start + 2.0, True); A = pick(RS, end - 0.5, nxt, True)
    N = pick(RS, nxt, nxt + 2.0, False) if nxt is not None else None
    dots = Counter(d for d in (B['dots'] if B else []) if d).most_common(1)
    srow = dots[0][0] if dots and dots[0][1] >= MINRUN else None
    rec = {'before': B and {'state': B['state'], 't': [B['t0'], B['t1']]}, 'after': A and {'state': A['state'], 't': [A['t0'], A['t1']]},
           'next': N and {'state': N['state'], 't': [N['t0'], N['t1']]}, 'serve_row': srow, 'server_side_auto': server_side,
           'row1_side': None if not (srow and server_side) else (server_side if srow == 1 else OPP[server_side]),
           'changeovers': changeovers(B['state']) if B else None}
    # v2(ZA_S1_P20 확인 후 추가): 경기 구간 중간(시작+2초 ~ 끝−3초)에 점수가 바뀌면 한 구간에 여러 포인트·지연 갱신 의심 → 판단불가
    mid = [r for r in RS if B and start + 2.0 < r['t0'] < end - 3.0 and r['state'] != B['state']]
    rec['mid_play_change'] = [r['t0'] for r in mid]
    for mode, after in (('strict', A), ('relaxed', A if A and B and A['state'] != B['state'] else N)):
        if mid:
            d = {'status': 'mid_play_change', 'winner_row': None, 'reason': f'경기 구간 중간 점수 변화 {mid[0]["t0"]:.2f}s'}
        else:
            d = {'status': 'unreadable', 'winner_row': None, 'reason': '시작 전 또는 종료 후 점수판 안정 판독 없음'} if not (B and after) else sb.decide(B['state'], after['state'])
        side, why = sb.winner_side(d, srow, server_side)
        rec[mode] = {'status': d['status'], 'detail': d['reason'], 'winner_row': None if d['winner_row'] is None else d['winner_row'] + 1,
                     'pred_winner_side': side, 'undecided_reason': None if side else {'unreadable': '점수판 판독 불가', 'not_updated': '점수 미갱신',
                     'inconsistent': '한 포인트 변화로 설명 안 됨(편집 누락 등)', 'mid_play_change': '경기 구간 중간 점수 변화(여러 포인트 의심)', 'no_serve_marker': '서브 표시 없음', 'no_server_side': '자동 서브 위치 없음'}.get(why, why)}
    return rec


def parity_check(recs):
    """같은 세트 안: 1번 줄 선수의 화면 위치가 코트 교대 규칙과 맞는지(다수 기준). 어긋나면 판정을 판단불가로."""
    grp = [r for r in recs if r['row1_side'] and r['changeovers'] is not None]
    if len(grp) < 2: return
    ref = Counter(r['row1_side'] if r['changeovers'] % 2 == 0 else OPP[r['row1_side']] for r in grp)
    (base, n), = ref.most_common(1)
    for r in grp:
        exp = base if r['changeovers'] % 2 == 0 else OPP[base]
        r['parity_ok'] = (r['row1_side'] == exp) if n > len(grp) / 2 else None
        if r['parity_ok'] is False:
            for m in ('strict', 'relaxed'):
                if r[m]['pred_winner_side']:
                    r[m]['pred_winner_side'] = None; r[m]['undecided_reason'] = '선수 위치가 코트 교대 규칙과 모순'
