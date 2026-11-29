"""점수판 판독과 점수 변화 → 득점 판정 (모델 가중치 변경 없음).

판독: 프레임 왼쪽 아래 점수판 영역을 잘라 확대 → Qwen3-VL 기본 모델(어댑터 끈 상태)에 JSON 판독 요청.
      OCR 전용 라이브러리가 서버에 없고 새로 설치하지 않으므로, 이미 있는 VLM을 판독기로 쓴다.
합의: 포인트 시작 쪽 5프레임 / 끝 쪽 5프레임을 각각 판독해 같은 값이 3개 이상일 때만 채택, 아니면 '판독 불가'.
판정: 시작 점수에 '위 줄 득점' 또는 '아래 줄 득점'을 적용했을 때 끝 점수와 정확히 하나만 맞으면 그 줄이 득점.
      듀스(40-40)·어드밴티지(AD/빈칸)·게임 종료(게임 수 +1)·타이브레이크(6-6에서 숫자 점수)를 처리.
      점수가 그대로면 '미갱신', 둘 다/아무것도 맞지 않으면 '모순' → 모두 판단 보류(득점 선수를 확정하지 않음).
화면 위치 대응: 점수판의 서브 표시(점/사선)가 있는 줄 = 서브 선수. 서브 선수의 화면 위치(위쪽/아래쪽)를 알면
      득점 줄 → 화면 위치로 바꿀 수 있다. 서브 표시를 못 읽으면 보류.
정답 라벨은 이 파일에서 쓰지 않는다.
"""
from __future__ import annotations
import json, re
from collections import Counter

import cv2
import numpy as np

CROP = {'y0': 0.77, 'y1': 0.98, 'x0': 0.02, 'x1': 0.33}   # 원본 18개 방송(tvN) 점수판 위치. ADD 영상으로 확인
CROP_WIDTH = 768
EARLY_OFFSETS = (0, 6, 12, 18, 24)      # 경기 구간 시작에서 0~0.8초
LATE_OFFSETS = (0, 4, 8, 12, 16)        # 경기 구간 끝에서 0~0.53초 전
MIN_AGREE = 3
POINTS = ('0', '15', '30', '40', 'AD', '')
OPP = {'위쪽': '아래쪽', '아래쪽': '위쪽'}

PROMPT = ('이 이미지는 테니스 중계 화면 왼쪽 아래의 점수판을 잘라낸 것입니다. 점수판이 보이면 두 줄(선수 2명)을 위에서부터 읽어 JSON 한 줄로만 답하세요.\n'
          '{"visible": true, "rows": [{"name": 선수 이름, "games": 이번 세트 게임 수(정수), "points": 현재 게임 포인트}, {...}], "serving_row": 1 또는 2 또는 null}\n'
          '- points 는 화면에 보이는 그대로 "0","15","30","40","AD" 중 하나, 칸이 비어 있으면 ""\n'
          '- serving_row: 선수 이름 왼쪽에 서브 표시(작은 점 또는 사선 아이콘)가 있는 줄 번호. 안 보이면 null\n'
          '- 세트 점수가 여러 칸이면 가장 오른쪽 게임 수 칸을 games 로 쓰세요\n'
          '점수판이 없거나 가려져 읽을 수 없으면 {"visible": false} 만 출력하세요.')


# 서브 표시 판독: 표시가 붙은 선수 이름을 묻고, 같은 프레임의 점수판 판독 이름과 맞춘다.
# ADD 23개(평가 미사용) 개발 확인: JSON 안 serving_row 17/23(2번 줄 2/8), 줄 번호 단독 질문 16/23, 이름 방식 22/23(2번 줄 8/8) → 이름 방식 채택
MARKER_PROMPT = ('테니스 점수판 이미지입니다. 선수 이름 왼쪽에 서브권을 뜻하는 작은 색깔 점이 붙어 있는 선수는 누구입니까? 그 선수 이름만 그대로 출력하세요.')
NAME_MIN_SIM, NAME_MIN_GAP = 0.5, 0.15


def marker_row(answer, names):
    import difflib
    if not names or len(names) != 2:
        return None
    sims = [difflib.SequenceMatcher(None, answer.replace(' ', ''), n.replace(' ', '')).ratio() for n in names]
    if max(sims) >= NAME_MIN_SIM and abs(sims[0] - sims[1]) >= NAME_MIN_GAP:
        return 1 + sims.index(max(sims))
    return None


def ask(model, processor, rgb, prompt, generate, max_new_tokens=32):
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    b = {k: v.to(0) for k, v in dict(processor(text=[text], images=[rgb], return_tensors='pt')).items()}
    return generate(model, processor, b, max_new_tokens=max_new_tokens)[0]


def crop(frame_bgr):
    h, w = frame_bgr.shape[:2]
    c = frame_bgr[int(h * CROP['y0']):int(h * CROP['y1']), int(w * CROP['x0']):int(w * CROP['x1'])]
    s = CROP_WIDTH / c.shape[1]
    c = cv2.resize(c, (CROP_WIDTH, round(c.shape[0] * s)), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(c, cv2.COLOR_BGR2RGB)


def read_crop(model, processor, rgb, generate):
    """기본 모델(어댑터 비활성)로 판독. generate = finetune common.generate"""
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPT}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    b = processor(text=[text], images=[rgb], return_tensors='pt')
    b = {k: v.to(0) for k, v in dict(b).items()}
    out, _ = generate(model, processor, b, max_new_tokens=128)
    return out


def parse_reading(text):
    t = re.sub(r'^```(?:json)?|```$', '', text.strip(), flags=re.M).strip()
    i = t.find('{')
    try:
        obj, _ = json.JSONDecoder().raw_decode(t[i:]) if i >= 0 else (None, None)
    except Exception:
        return None
    if not isinstance(obj, dict) or obj.get('visible') is False:
        return None
    rows = obj.get('rows')
    if not (isinstance(rows, list) and len(rows) == 2 and all(isinstance(r, dict) for r in rows)):
        return None
    state = []
    for r in rows:
        g = r.get('games'); p = r.get('points')
        if isinstance(g, str) and g.strip().isdigit():
            g = int(g.strip())
        if p is None:
            p = ''
        p = str(p).strip().upper()
        if not isinstance(g, int) or isinstance(g, bool) or not (0 <= g <= 7):
            return None
        if p not in POINTS and not p.isdigit():
            return None
        state.append((g, p))
    # 점수판 규칙: 한쪽이 AD 면 다른 쪽 칸은 비어 있다(ADD 개발 확인에서 빈칸을 숫자로 읽는 오류 발견)
    if state[0][1] == 'AD' and state[1][1] != 'AD':
        state[1] = (state[1][0], '')
    elif state[1][1] == 'AD' and state[0][1] != 'AD':
        state[0] = (state[0][0], '')
    sr = obj.get('serving_row')
    sr = sr if sr in (1, 2) else None
    return {'state': (state[0][0], state[0][1], state[1][0], state[1][1]), 'serving_row': sr,
            'names': [str(r.get('name') or '') for r in rows]}


def consensus(readings):
    """readings: parse_reading 결과 목록(None 포함). 같은 점수 상태가 MIN_AGREE 개 이상일 때만 채택."""
    valid = [r for r in readings if r]
    cnt = Counter(r['state'] for r in valid)
    if not cnt:
        return {'state': None, 'agree': 0, 'valid': 0, 'serving_row': None}
    state, n = cnt.most_common(1)[0]
    sr = Counter(r['serving_row'] for r in valid if r['state'] == state and r['serving_row']).most_common(1)
    return {'state': state if n >= MIN_AGREE else None, 'agree': n, 'valid': len(valid),
            'serving_row': (sr[0][0] if sr and sr[0][1] >= MIN_AGREE else None)}


def _norm(p):
    return '0' if p == '' else p


def apply_point(state, row):
    """state=(g1,p1,g2,p2), row=0(위 줄)/1(아래 줄) 득점 → 다음 표시 상태. 게임 종료는 ('game', g1', g2')."""
    g = [state[0], state[2]]; p = [state[1], state[3]]; o = 1 - row
    tiebreak = g[0] == 6 and g[1] == 6
    if tiebreak:
        if not all((x == '' or x.isdigit()) for x in p):
            return None
        a = [int(_norm(x)) for x in p]; a[row] += 1
        if a[row] >= 7 and a[row] - a[o] >= 2:
            g[row] += 1; return ('game', g[0], g[1])
        return (g[0], str(a[0]), g[1], str(a[1]))
    if 'AD' not in p:
        p = ['0' if x == '' else x for x in p]   # AD 가 없으면 빈칸 = 0 (게임 시작 표시)
    pr, po = p[row], p[o]
    if pr in ('', '0', '15', '30') and po in ('0', '15', '30', '40', ''):
        if pr == '':
            return None   # 상대가 AD 아닌데 빈칸 → 이상
        nxt = {'0': '15', '15': '30', '30': '40'}[pr]
        p[row], p[o] = nxt, (po if po != '' else '0')
    elif pr == '40':
        if po in ('0', '15', '30', ''):
            g[row] += 1; return ('game', g[0], g[1])
        if po == '40':
            p[row], p[o] = 'AD', ''
        elif po == 'AD':
            p[row], p[o] = '40', '40'
        else:
            return None
    elif pr == 'AD':
        g[row] += 1; return ('game', g[0], g[1])
    elif pr == '' and po == 'AD':
        p[row], p[o] = '40', '40'
    else:
        return None
    return (g[0], p[0], g[1], p[1])


def matches(pred, after):
    if pred is None or after is None:
        return False
    if pred[0] == 'game':
        g1, g2 = pred[1], pred[2]
        # 게임 종료 직후 포인트 칸은 비거나 애니메이션 중이라 판독이 불안정 → 게임 수 변화만으로 판정(ADD 개발 확인 결과 반영)
        if (after[0], after[2]) == (g1, g2):
            return True
        # 세트 종료로 게임 수가 0-0 으로 바뀐 경우는 판정하지 않음(보류)
        return False
    return (after[0], _norm(after[1]), after[2], _norm(after[3])) == (pred[0], _norm(pred[1]), pred[2], _norm(pred[3]))


def decide(before, after):
    """반환: {'status': decided|not_updated|unreadable|inconsistent, 'winner_row': 0/1/None, 'reason': ...}"""
    if before is None or after is None:
        return {'status': 'unreadable', 'winner_row': None, 'reason': '시작 또는 끝 점수판 합의 실패'}
    if (before[0], _norm(before[1]), before[2], _norm(before[3])) == (after[0], _norm(after[1]), after[2], _norm(after[3])):
        return {'status': 'not_updated', 'winner_row': None, 'reason': '영상 끝까지 점수판이 갱신되지 않음'}
    cands = [r for r in (0, 1) if matches(apply_point(before, r), after)]
    if len(cands) == 1:
        return {'status': 'decided', 'winner_row': cands[0], 'reason': f'{before} → {after}'}
    return {'status': 'inconsistent', 'winner_row': None, 'reason': f'한 포인트 변화로 설명되지 않음: {before} → {after}'}


def winner_side(decision, serving_row, server_side):
    """점수판 득점 줄 → 화면 위치. serving_row: 1/2(점수판 서브 표시), server_side: 서브 선수의 화면 위치."""
    if decision['status'] != 'decided':
        return None, decision['status']
    if serving_row not in (1, 2):
        return None, 'no_serve_marker'
    if server_side not in OPP:
        return None, 'no_server_side'
    return (server_side if decision['winner_row'] == serving_row - 1 else OPP[server_side]), 'decided'


def _self_test():
    D = lambda b, a: decide(b, a)
    assert D((0, '15', 1, '30'), (0, '30', 1, '30'))['winner_row'] == 0
    assert D((0, '40', 1, '40'), (0, 'AD', 1, ''))['winner_row'] == 0          # 듀스 → AD
    assert D((0, '', 1, 'AD'), (0, '40', 1, '40'))['winner_row'] == 0          # AD 잃고 듀스
    assert D((0, '', 1, 'AD'), (0, '0', 2, '0'))['winner_row'] == 1            # AD 에서 게임
    assert D((0, '', 1, 'AD'), (0, '', 2, ''))['winner_row'] == 1              # 게임 후 빈칸 표시
    assert D((2, '40', 3, '15'), (3, '', 3, ''))['winner_row'] == 0            # 40-15 게임
    assert D((2, '30', 3, '15'), (3, '', 3, ''))['status'] == 'inconsistent'   # 한 포인트로 게임 불가
    assert D((0, '15', 1, '30'), (0, '15', 1, '30'))['status'] == 'not_updated'
    assert D((0, '', 0, ''), (0, '15', 0, '0'))['winner_row'] == 0             # 게임 첫 포인트
    assert D((6, '5', 6, '6'), (6, '6', 6, '6'))['winner_row'] == 0            # 타이브레이크
    assert D((6, '6', 6, '5'), (7, '0', 6, '0'))['winner_row'] == 0              # 타이브레이크 종료
    assert D((3, '40', 3, '0'), (4, '40', 3, '0'))['winner_row'] == 0          # 게임 종료 후 포인트 칸 오판독 무시
    assert parse_reading('{"rows":[{"games":2,"points":"AD"},{"games":2,"points":"2"}]}')['state'] == (2, 'AD', 2, '')
    assert winner_side({'status': 'decided', 'winner_row': 1}, 2, '위쪽') == ('위쪽', 'decided')
    assert winner_side({'status': 'decided', 'winner_row': 0}, 2, '위쪽') == ('아래쪽', 'decided')
    r = parse_reading('{"visible":true,"rows":[{"name":"A","games":2,"points":"40"},{"name":"B","games":"3","points":""}],"serving_row":2}')
    assert r['state'] == (2, '40', 3, '') and r['serving_row'] == 2
    assert parse_reading('{"visible": false}') is None
    print('scoreboard self-test OK')


if __name__ == '__main__':
    _self_test()
