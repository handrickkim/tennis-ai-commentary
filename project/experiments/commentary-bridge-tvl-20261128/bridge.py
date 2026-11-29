"""TennisVL 신규 5필드 출력 → 한국어 해설 연결기(최소). 기존 해설 QLoRA v2·사실 점검기·문장 은행은 import 만 하고 수정하지 않는다.

신규 입력(5필드): server, point_winner ('위쪽'/'아래쪽'), rally_count(1–12, 12 = 12구 이상), last_shot('서브'/'포핸드'/'백핸드'),
                 serve_or_rally('서브 종료'/'랠리 종료'). 선택: players {'위쪽': 이름|None, '아래쪽': 이름|None}, uncertain [필드명], finish_type(6종, 다른 출처에서 검증된 경우만)
기존 입력(v2): {server, point_winner, finish_type} — 이름 문자열

경로(route):
  'qlora_v2'   : finish_type 이 6종 중 하나로 주어지고 득점 선수와 모순 없음(phrase_bank.consistent) → 기존 v2 입력으로 변환만 반환(이 파일은 GPU 모델을 호출하지 않음)
  'rule_5field': finish_type 없음 → v2 를 호출하지 않고 검증된 필드만으로 규칙 문장 생성(종료 방식 6종 용어는 쓰지 않음)
  'hold'       : server·point_winner 중 하나라도 없음/불확실/잘못된 값 → 보류 문장
검증·충돌 처리(버리는 쪽은 선택 필드, 핵심 필드는 바꾸지 않음):
  rally_count 정수 1–12 아님 → 버림 / last_shot·serve_or_rally 값 밖 → 버림
  rally_count=1 ↔ last_shot=서브, rally_count≥2 ↔ last_shot≠서브 모순 → last_shot·rally_count 둘 다 버림(어느 쪽이 틀렸는지 모름)
  serve_or_rally=서브 종료인데 rally_count≥3, 또는 랠리 종료인데 rally_count=1 → serve_or_rally·rally_count 둘 다 버림
점검(check_text): 이름 훼손(기존 factcheck._names_in), 득점 선수 이름 존재, 종료 방식 6종 용어 금지(finish_type 미검증),
  숫자는 rally_count 와 같은 값 한 종류만 허용, '포핸드/백핸드'는 last_shot 과 같을 때만, '랠리'는 rally_count 검증 시에만,
  그 밖의 기존 INVENT 낱말 금지."""
from __future__ import annotations
import re, sys
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
CQ = EXP / 'commentary-qlora-v2-prep-20261127'
sys.path.insert(0, str(CQ)); sys.path.insert(0, str(CQ / 'factcheck'))
import phrase_bank as PB   # noqa: E402  (_fill 조사 처리, consistent, rule_template 재사용)
import factcheck as FC     # noqa: E402  (_names_in, INVENT, decide 재사용)

POS = ('위쪽', '아래쪽'); SHOTS = ('서브', '포핸드', '백핸드'); PHASES = ('서브 종료', '랠리 종료')
FINISHES = ('서브 에이스', '서비스 위너', '더블폴트', '위너', '아웃', '네트 실수')
FINISH_WORDS = ('에이스', '서비스 위너', '위너', '더블폴트', '폴트', '아웃', '네트', '라인', '코트 밖')


def name_of(pos, players):
    n = (players or {}).get(pos)
    return n if n else f'{pos} 선수'


def validate(inp):
    """→ (clean dict, notes). clean 에는 검증 통과한 필드만 남는다."""
    unc = set(inp.get('uncertain') or []); notes = []; c = {}
    for k in ('server', 'point_winner'):
        v = inp.get(k)
        if k in unc: notes.append(f'{k}: 불확실 표시 → 사용 안 함')
        elif v in POS: c[k] = v
        else: notes.append(f'{k}: 값 없음/잘못됨({v!r})')
    rc = inp.get('rally_count')
    if 'rally_count' in unc: notes.append('rally_count: 불확실 표시 → 버림')
    elif isinstance(rc, bool) or not isinstance(rc, int) or not 1 <= rc <= 12:
        if rc is not None: notes.append(f'rally_count: 범위 밖/정수 아님({rc!r}) → 버림')
    else: c['rally_count'] = rc
    for k, allowed in (('last_shot', SHOTS), ('serve_or_rally', PHASES)):
        v = inp.get(k)
        if k in unc: notes.append(f'{k}: 불확실 표시 → 버림')
        elif v in allowed: c[k] = v
        elif v is not None: notes.append(f'{k}: 허용 값 밖({v!r}) → 버림')
    if 'rally_count' in c and 'last_shot' in c and ((c['rally_count'] == 1) != (c['last_shot'] == '서브')):
        notes.append(f"충돌: rally_count={c['rally_count']} ↔ last_shot={c['last_shot']} → 둘 다 버림"); c.pop('rally_count'); c.pop('last_shot')
    if 'rally_count' in c and 'serve_or_rally' in c and ((c['serve_or_rally'] == '서브 종료' and c['rally_count'] >= 3) or (c['serve_or_rally'] == '랠리 종료' and c['rally_count'] == 1)):
        notes.append(f"충돌: rally_count={c['rally_count']} ↔ serve_or_rally={c['serve_or_rally']} → 둘 다 버림"); c.pop('rally_count'); c.pop('serve_or_rally')
    f = inp.get('finish_type')
    if f is not None and 'finish_type' not in unc:
        if f in FINISHES and 'server' in c and 'point_winner' in c and PB.consistent(f, c['server'] == c['point_winner']): c['finish_type'] = f
        else: notes.append(f'finish_type: 6종 밖이거나 득점 선수와 모순({f!r}) → 사용 안 함')
    return c, notes


def render_rule(c, players):
    S, W = name_of(c['server'], players), name_of(c['point_winner'], players)
    n = c.get('rally_count'); ph = c.get('serve_or_rally'); ls = c.get('last_shot')
    if n is not None:
        cnt = f'{n}구 이상' if n == 12 else f'{n}구'
        if n == 1: s1 = PB._fill(f'{{S이}} 서브한 포인트는 {cnt}로 끝났고, {{W이}} 포인트를 가져갑니다.', S, W)
        else: s1 = PB._fill(f'{{S이}} 서브한 포인트에서 {cnt} 랠리 끝에 {{W이}} 포인트를 가져갑니다.', S, W)
    elif ph == '서브 종료': s1 = PB._fill('{S의} 서브와 리턴 단계에서 포인트가 끝나고, {W이} 득점합니다.', S, W)
    elif ph == '랠리 종료': s1 = PB._fill('{S이} 서브한 포인트는 랠리로 이어졌고, {W이} 득점합니다.', S, W)
    else: s1 = PB._fill('{S이} 서브한 포인트에서 {W이} 득점합니다.', S, W)
    s2 = f'마지막 타구는 {ls}였습니다.' if ls in ('포핸드', '백핸드') else ''
    return (s1 + (' ' + s2 if s2 else '')).strip()


def check_text(text, c, players):
    """규칙 문장 경로용 점검(기존 factcheck.check 는 finish_type 필수라 그대로 쓸 수 없어 같은 원칙을 5필드에 맞게 적용)."""
    names = [name_of(p, players) for p in POS]; err = []
    exact, corrupt = FC._names_in(text, names)
    if corrupt: err.append(f'N 이름 훼손 의심 {corrupt}')
    W = name_of(c['point_winner'], players)
    if not exact.get(W): err.append('N 득점 선수 이름 없음')
    if 'finish_type' not in c:
        bad = [w for w in FINISH_WORDS if w in text]
        if bad: err.append(f'F 검증되지 않은 종료 방식 용어 {bad}')
    nums = set(re.findall(r'\d+', text))
    allowed = {str(c['rally_count'])} if 'rally_count' in c else set()
    if nums - allowed: err.append(f'H 입력과 다른 숫자 {sorted(nums - allowed)}')
    for w in ('포핸드', '백핸드'):
        if w in text and c.get('last_shot') != w: err.append(f'H 검증되지 않은 타구 {w}')
    if '랠리' in text and 'rally_count' not in c and c.get('serve_or_rally') != '랠리 종료': err.append('H 검증되지 않은 랠리 표현')
    other = [w for w in FC.INVENT if w in text and w not in ('포핸드', '백핸드', '랠리')]
    if other: err.append(f'H 입력에 없는 정보 {other}')
    return {'verdict': 'error' if err else 'pass', 'errors': err}


def bridge(inp):
    players = inp.get('players') or {}
    c, notes = validate(inp)
    if 'server' not in c or 'point_winner' not in c:
        return {'route': 'hold', 'text': '서브 선수 또는 득점 선수 정보가 확실하지 않아 해설을 보류합니다.', 'clean': c, 'notes': notes, 'check': None}
    if 'finish_type' in c:   # 다른 출처에서 검증된 종료 방식이 있을 때만 기존 v2 입력으로 변환(호출은 호출 측에서 GPU 로)
        v2_input = {'server': name_of(c['server'], players), 'point_winner': name_of(c['point_winner'], players), 'finish_type': c['finish_type']}
        return {'route': 'qlora_v2', 'v2_input': v2_input, 'fallback_text': PB.rule_template(v2_input)[0], 'clean': c, 'notes': notes,
                'how': 'v2 출력은 factcheck.decide(v2_input, players, text) 로 점검(기존 방식 그대로)'}
    text = render_rule(c, players); chk = check_text(text, c, players)
    if chk['verdict'] != 'pass':   # 규칙 문장이 점검에 걸리면 가장 짧은 안전 문장으로
        text = PB._fill('{S이} 서브한 포인트에서 {W이} 득점합니다.', name_of(c['server'], players), name_of(c['point_winner'], players)); chk = check_text(text, c, players)
    return {'route': 'rule_5field', 'text': text, 'clean': c, 'notes': notes, 'check': chk}
