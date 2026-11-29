"""[v4] 그랜드슬램 점수판 RapidOCR — v3(../scoreboard-ocr-gs-20261128/ocr_score.py, 수정 없음)의 줄·칸 판독(parse_region 로직)을 재사용하고
입력 방식만 바꾼다. 점수 전이 규칙은 기존 scoreboard.decide(듀스·AD·게임·타이브레이크) 그대로.
v4 변경(개발 22쌍만으로 결정):
 (1) 대회별 점수판 영역 우선순위: 윔블던 = 왼쪽 위 먼저, 호주·US·롤랑가로스 = 왼쪽 아래 먼저(실패 시 다른 영역) — 경기 파일명의 대회명 사용(점수 라벨 아님)
 (2) 점수판 표시 프레임 선택: 클립 전체를 0.4초 간격으로 시간순 판독 → 같은 상태가 처음으로 MIN_AGREE(3)회 나오면 그 상태 = '첫 안정 상태'
     (점수판 없는 클로즈업·리플레이 프레임은 자동으로 건너뜀. 포인트 전 = 클립 k 의 첫 안정 상태, 포인트 후 = 다음 클립의 첫 안정 상태)
 (3) 숫자 칸 OCR(옵션 cell=True): 두 줄에서 찾은 열 위치로 칸마다 잘라 3배 확대 → RapidOCR 인식 전용(use_det=False).
     빠진 칸은 칸 OCR 로 채우고(신뢰도 ≥0.5), 전체 OCR 값과 칸 OCR 값이 다르면 '모호' → unknown
모호·불일치·한 포인트로 설명 안 됨 = unknown."""
from __future__ import annotations
import re, sys
from collections import Counter
from pathlib import Path

import cv2, numpy as np
cv2.setNumThreads(2)   # OpenCV 스레드 제한(학습 자원 보호)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scoreboard-ocr-gs-20261128'))
import ocr_score as V3  # noqa: E402  (ocr(), surname_match, _chars, REGIONS, SB=scoreboard 재사용)
SB = V3.SB
from rapidocr_onnxruntime import RapidOCR  # noqa: E402
V3._OCR = RapidOCR(intra_op_num_threads=4, inter_op_num_threads=1)   # CPU 4스레드 제한(학습 자원 보호; v3 는 기본값 = 전체 코어)
POINT_OK = V3.POINT_OK
ORDER = {'Wimbledon': ('top_left', 'bottom_left')}
DEFAULT_ORDER = ('bottom_left', 'top_left')


def cell_read(img, x0, x1, y0, y1, h):
    H, W = img.shape[:2]
    a, b = max(0, int(x0 - 0.35 * h)), min(W, int(x1 + 0.35 * h)); c, d = max(0, int(y0 - 0.2 * h)), min(H, int(y1 + 0.2 * h))
    if b - a < 3 or d - c < 3: return None
    crop = cv2.resize(img[c:d, a:b], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    res, _ = V3.ocr()(crop, use_det=False, use_cls=False)
    if not res: return None
    t, s = res[0][0], float(res[0][1])
    t = re.sub(r'[oO]', '0', t); t = re.sub(r'[^0-9AD]', '', t.upper())
    if s < 0.5 or not t: return None
    return 'AD' if t in ('A', 'AD') else t


def parse_region(img, players, cell=False):
    """v3.parse_region 과 같은 규칙 + (cell=True) 칸 단위 OCR 로 빠진 칸 채우기·교차 확인."""
    res, _ = V3.ocr()(img, return_word_box=True)
    if not res: return None, 'no_text'
    C = V3._chars(res)
    if not C: return None, 'no_text'
    hmed = float(np.median([c['y1'] - c['y0'] for c in C]))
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
            r['name_text'] = name_tok; r['player'] = V3.surname_match(name_tok, players)
            r['name_x1'] = max(c['x1'] for c in r['chars'] if c['tok'] == name_tok)
            r['y0'] = min(c['y0'] for c in r['chars']); r['y1'] = max(c['y1'] for c in r['chars']); named.append(r)
    pair = None
    for a, b in zip(named, named[1:]):
        if b['cy'] - a['cy'] <= 2.6 * hmed and a['player'] and b['player'] and a['player'] != b['player']: pair = (a, b); break
    if not pair: return None, 'no_two_row_board'
    cells = []
    for ri, r in enumerate(pair):
        for c in r['chars']:
            if c['x0'] > r['name_x1'] and c['ch'] in 'Oo' and re.fullmatch(r'[0-9Oo]+', c['tok']): c['ch'] = '0'
        ds = sorted([c for c in r['chars'] if c['x0'] > r['name_x1'] and (c['ch'].isdigit() or c['ch'] in 'AD')], key=lambda c: c['x0'])
        cur = None
        for c in ds:
            if cur and c['x0'] - cur['x1'] <= 0.6 * hmed and cur['tok'] == c['tok']: cur['text'] += c['ch']; cur['x1'] = c['x1']
            else: cur = {'row': ri, 'text': c['ch'], 'x0': c['x0'], 'x1': c['x1'], 'tok': c['tok']}; cells.append(cur)
    if not cells: return None, 'no_digits'
    cols = []
    for c in sorted(cells, key=lambda c: (c['x0'] + c['x1']) / 2):
        cx = (c['x0'] + c['x1']) / 2
        if cols and abs(cols[-1]['cx'] - cx) <= 1.0 * hmed: cols[-1]['cells'].append(c)
        else: cols.append({'cx': cx, 'cells': [c]})
    filled = 0; conflict = 0
    def val(col, ri):
        nonlocal filled, conflict
        v = [c['text'] for c in col['cells'] if c['row'] == ri]
        if len(v) > 1: return 'MULTI'
        if not cell: return v[0] if v else None
        x0 = min(c['x0'] for c in col['cells']); x1 = max(c['x1'] for c in col['cells']); r = pair[ri]
        cv_ = cell_read(img, x0, x1, r['y0'], r['y1'], hmed)
        if v and cv_ is not None and cv_ != ('AD' if v[0] in ('A', 'AD') else v[0]): conflict += 1; return 'MULTI'
        if v: return v[0]
        if cv_ is not None: filled += 1
        return cv_
    if len(cols) == 1:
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
    gi = [int(x) for x in g]; tb = gi == [6, 6]
    for x in p:
        if tb:
            if not (x.isdigit() and int(x) <= 30): return None, 'bad_tiebreak_point'
        elif x not in POINT_OK and x != '': return None, 'bad_point'
    return {'state': (gi[0], p[0], gi[1], p[1]), 'row_players': [pair[0]['player'], pair[1]['player']], 'cells_filled': filled}, 'ok'


def read_frame(bgr, players, tour, cell=False):
    h, w = bgr.shape[:2]; why = {}
    for scale in (1, 2):
        for name in ORDER.get(tour, DEFAULT_ORDER):
            y0, y1, x0, x1 = V3.REGIONS[name]; img = bgr[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]
            if scale == 2: img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            r, st = parse_region(img, players, cell)
            if r: r['region'] = name; r['scale'] = scale; return r, 'ok'
            why[f'{name}@{scale}'] = st
    return None, why


def read_clip(video, players, tour, cell=False, step_s=0.4):
    """클립 전체 시간순 0.4초 간격 → 처음으로 MIN_AGREE 회 나온 (상태, 줄 선수) = 첫 안정 상태(조기 종료)."""
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS) or 25; n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(step_s * fps))); cnt = Counter(); detail = []; filled = 0
    for i in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read()
        if not ok: detail.append('decode_fail'); continue
        r, st = read_frame(f, players, tour, cell)
        if r is None: detail.append('no_read'); continue
        key = (r['state'], tuple(r['row_players'])); cnt[key] += 1; detail.append(r['state']); filled += r['cells_filled']
        if cnt[key] >= SB.MIN_AGREE:
            return {'state': key[0], 'row_players': list(key[1]), 'agree': cnt[key], 'frames': len(detail), 'detected': sum(not isinstance(d, str) for d in detail),
                    'at_s': round(i / fps, 2), 'cells_filled': filled, 'detail': detail}
    return {'state': None, 'row_players': None, 'agree': max(cnt.values()) if cnt else 0, 'frames': len(detail),
            'detected': sum(not isinstance(d, str) for d in detail), 'at_s': None, 'cells_filled': filled, 'detail': detail}


decide_pair = V3.decide_pair
