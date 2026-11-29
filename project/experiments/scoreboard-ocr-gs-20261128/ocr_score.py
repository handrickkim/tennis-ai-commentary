"""[v3] 그랜드슬램 점수판 RapidOCR 판독 → 기존 점수 전이 규칙(multimodal-varframes-scoreboard-20261122/scoreboard.py 의 decide·apply_point, 수정 없음)으로 득점 선수 판별.
추가한 것은 문자 인식·칸 분리뿐. 환경: $TENNIS_WORKSPACE/ocr-env(rapidocr-onnxruntime 1.4.4, CPU). GPU 미사용.

판독(read_frame):
 1) 후보 영역: 화면 왼쪽 아래(y 0.62–0.99, x 0–0.55), 왼쪽 위(y 0.0–0.30, x 0–0.55)
 2) RapidOCR(return_word_box) → 글자별 상자
 3) 줄: 알파벳 3자 이상 토큰(이름)이 있는 줄을 y 로 묶고, 세로로 인접한 두 줄만 점수판으로 인정
 4) 칸: 이름 오른쪽의 숫자·A·D 글자를 글자 간격(> 0.6×글자 높이)으로 나눔 → 두 줄의 칸을 x 중심으로 열 정렬
 5) 가장 오른쪽 열 = 포인트, 그 왼쪽 열 = 현재 세트 게임 수. 두 줄 모두 값이 있어야 함(한 줄이 AD 면 다른 줄 빈칸 허용)
 6) 값 검증: 포인트 ∈ {0,15,30,40,AD}(A→AD), 게임 0–7. 게임 6-6 이면 포인트는 타이브레이크 정수(0–30). 그 밖은 unknown
 7) 줄 이름 → 경기 선수(경기 정보의 두 이름, 점 판정 라벨 아님)와 성(surname) 유사도 매칭. 못 맞추면 unknown
상태 합의(read_clip): 클립 시작 0–0.8초의 5프레임 중 같은 상태 3개 이상 → 채택(기존 MIN_AGREE=3 방식), 아니면 unknown
판정(decide_pair): 클립 k 시작 상태(포인트 전) → 다음 클립 시작 상태(포인트 후) → scoreboard.decide. decided 일 때만 득점 줄 → 선수 이름. 그 외 unknown."""
from __future__ import annotations
import difflib, re, sys
from collections import Counter
from pathlib import Path

import cv2, numpy as np

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / 'multimodal-varframes-scoreboard-20261122'))
import scoreboard as SB  # noqa: E402  (decide·apply_point·MIN_AGREE 재사용)

REGIONS = {'bottom_left': (0.62, 0.99, 0.0, 0.55), 'top_left': (0.0, 0.30, 0.0, 0.55)}
POINT_OK = {'0', '15', '30', '40', 'AD'}
_OCR = None


def ocr():
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR()
    return _OCR


def surname_match(text, players):
    t = re.sub(r'[^A-Za-z]', '', text).lower()
    if len(t) < 3: return None
    best, bs = None, 0.0
    for p in players:
        for cand in (p.split()[-1], p.replace(' ', '')):
            c = cand.lower(); s = 1.0 if c in t or (len(t) >= 4 and t in c) else difflib.SequenceMatcher(None, t, c).ratio()
            if s > bs: best, bs = p, s
    return best if bs >= 0.7 else None


def _chars(res):
    out = []
    for item in res:
        box, text, conf = item[0], item[1], item[2]; wb = item[3] if len(item) > 3 else None
        if len(item) > 4 and item[4] and wb and len(item[4]) == len(wb): text = ''.join(item[4])   # 글자 목록과 글자 상자 짝 맞춤
        if not wb or len(wb) != len(text): wb = None
        for i, ch in enumerate(text):
            if wb: b = np.array(wb[i])
            else:
                B = np.array(box); x0, x1 = B[:, 0].min(), B[:, 0].max(); w = (x1 - x0) / max(1, len(text))
                b = np.array([[x0 + i * w, B[:, 1].min()], [x0 + (i + 1) * w, B[:, 1].max()]])
            out.append({'ch': ch, 'x0': float(b[:, 0].min()), 'x1': float(b[:, 0].max()), 'y0': float(b[:, 1].min()), 'y1': float(b[:, 1].max()), 'tok': text, 'conf': float(conf)})
    return out


def parse_region(img, players):
    res, _ = ocr()(img, return_word_box=True)
    if not res: return None, 'no_text'
    C = _chars(res)
    if not C: return None, 'no_text'
    hmed = float(np.median([c['y1'] - c['y0'] for c in C]))
    # 줄 묶기
    rows = []
    for c in sorted(C, key=lambda c: (c['y0'] + c['y1']) / 2):
        cy = (c['y0'] + c['y1']) / 2
        if rows and abs(rows[-1]['cy'] - cy) <= 0.6 * hmed: rows[-1]['chars'].append(c); rows[-1]['cy'] = np.mean([(x['y0'] + x['y1']) / 2 for x in rows[-1]['chars']])
        else: rows.append({'cy': cy, 'chars': [c]})
    named = []
    for r in rows:
        toks = {c['tok'] for c in r['chars']}
        name_tok = max(toks, key=lambda t: len(re.sub(r'[^A-Za-z]', '', t)))
        if len(re.sub(r'[^A-Za-z]', '', name_tok)) >= 3:
            r['name_text'] = name_tok; r['player'] = surname_match(name_tok, players)
            r['name_x1'] = max(c['x1'] for c in r['chars'] if c['tok'] == name_tok); named.append(r)
    pair = None
    for a, b in zip(named, named[1:]):
        if b['cy'] - a['cy'] <= 2.6 * hmed: pair = (a, b); break
    if not pair: return None, 'no_two_row_board'
    cells = []
    for ri, r in enumerate(pair):
        for c in r['chars']:   # v2: 숫자 칸 토큰(숫자·O 로만 구성)의 O/o → 0
            if c['x0'] > r['name_x1'] and c['ch'] in 'Oo' and re.fullmatch(r'[0-9Oo]+', c['tok']): c['ch'] = '0'
        ds = sorted([c for c in r['chars'] if c['x0'] > r['name_x1'] and (c['ch'].isdigit() or c['ch'] in 'AD')], key=lambda c: c['x0'])
        cur = None
        for c in ds:
            if cur and c['x0'] - cur['x1'] <= 0.6 * hmed and cur['tok'] == c['tok']:
                cur['text'] += c['ch']; cur['x1'] = c['x1']
            else:
                cur = {'row': ri, 'text': c['ch'], 'x0': c['x0'], 'x1': c['x1'], 'tok': c['tok']}; cells.append(cur)
    if not cells: return None, 'no_digits'
    cols = []
    for c in sorted(cells, key=lambda c: (c['x0'] + c['x1']) / 2):
        cx = (c['x0'] + c['x1']) / 2
        if cols and abs(cols[-1]['cx'] - cx) <= 1.0 * hmed: cols[-1]['cells'].append(c)
        else: cols.append({'cx': cx, 'cells': [c]})
    def val(col, ri):
        v = [c['text'] for c in col['cells'] if c['row'] == ri]
        return v[0] if len(v) == 1 else (None if not v else 'MULTI')
    if len(cols) == 1:   # v2: 열 하나 = 게임 수만 표시(게임 시작, 포인트 칸 숨김). 값 0–7 일 때만
        g = [val(cols[0], 0), val(cols[0], 1)]
        if None in g or 'MULTI' in g or not all(x.isdigit() and int(x) <= 7 for x in g): return None, 'single_column_not_games'
        p = ['', '']
    else:
        pc, gc = cols[-1], cols[-2]
        p = [val(pc, 0), val(pc, 1)]; g = [val(gc, 0), val(gc, 1)]
    p = ['AD' if x in ('A', 'AD') else x for x in p]
    if 'MULTI' in p + g: return None, 'ambiguous_cells'
    if 'AD' in p and None in p: p = ['' if x is None else x for x in p]
    if None in p or None in g: return None, 'missing_cell'
    if not all(x.isdigit() and 0 <= int(x) <= 7 for x in g): return None, f'bad_games {g}'
    gi = [int(x) for x in g]
    tb = gi == [6, 6]
    for x in p:
        if tb:
            if not (x.isdigit() and int(x) <= 30): return None, f'bad_tiebreak_point {p}'
        elif x not in POINT_OK and x != '': return None, f'bad_point {p}'
    if not (pair[0]['player'] and pair[1]['player']) or pair[0]['player'] == pair[1]['player']: return None, 'name_unmatched'
    state = (gi[0], p[0], gi[1], p[1])
    return {'state': state, 'row_players': [pair[0]['player'], pair[1]['player']], 'raw': [pair[0]['name_text'], pair[1]['name_text']], 'cols': [[c['text'] for c in col['cells']] for col in cols]}, 'ok'


def read_frame(bgr, players):
    h, w = bgr.shape[:2]; why = {}
    for scale in (1, 2):   # v3: 원래 해상도 먼저, 실패하면 2배 확대(v2 의 항상 확대는 AO 에서 악화)
        for name, (y0, y1, x0, x1) in REGIONS.items():
            img = bgr[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]
            if scale == 2: img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            r, st = parse_region(img, players)
            if r: r['region'] = name; r['scale'] = scale; return r, 'ok'
            why[f'{name}@{scale}'] = st
    return None, why


def read_clip(video, players, n_frames=8, span=0.4):
    """v3: 클립 앞 40% 구간(랠리 중 점수 불변)에서 고르게 8프레임 → 같은 (상태, 줄 선수) 3개 이상(기존 MIN_AGREE)이고 단독 최다일 때만 채택."""
    cap = cv2.VideoCapture(str(video)); reads = []; detail = []
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); offsets = sorted({int(round(i * max(1, n * span - 1) / (n_frames - 1))) for i in range(n_frames)})
    for o in offsets:
        cap.set(cv2.CAP_PROP_POS_FRAMES, o); ok, f = cap.read()
        if not ok: detail.append('decode_fail'); continue
        r, st = read_frame(f, players); detail.append(st if r is None else r['state'])
        if r: reads.append((r['state'], tuple(r['row_players']), r['region']))
    cnt = Counter((s, rp) for s, rp, _ in reads)
    if cnt:
        mc = cnt.most_common(2); (s, rp), n = mc[0]
        if n >= SB.MIN_AGREE and (len(mc) == 1 or mc[1][1] < n): return {'state': s, 'row_players': list(rp), 'agree': n, 'frames': len(offsets), 'detail': detail}
    return {'state': None, 'row_players': None, 'agree': max(cnt.values()) if cnt else 0, 'frames': len(offsets), 'detail': detail}


def decide_pair(before, after):
    if before['state'] is None or after['state'] is None: return {'winner': 'unknown', 'reason': '점수판 합의 실패(판독 불가)'}
    if before['row_players'] != after['row_players']: return {'winner': 'unknown', 'reason': '두 화면의 줄 순서/선수가 다름'}
    d = SB.decide(before['state'], after['state'])
    if d['status'] != 'decided': return {'winner': 'unknown', 'reason': f"{d['status']}: {d['reason']}"}
    return {'winner': before['row_players'][d['winner_row']], 'reason': d['reason']}
