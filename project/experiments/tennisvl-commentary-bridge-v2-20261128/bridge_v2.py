"""TennisVL 5필드 → 한국어 해설 연결기 v2 (CPU, 규칙 기반). 기존 commentary-bridge-tvl-20261128/bridge.py 는 수정하지 않고 import 만 한다.

v1 과 같은 것(재사용, 그대로):
  - 입력 검증·충돌 처리 = BR.validate (값 범위, rally_count↔last_shot, rally_count↔serve_or_rally 충돌 시 둘 다 버림, finish_type 검증)
  - 보류(hold) 조건·문장, finish_type 이 검증된 경우의 qlora_v2 경로(변환만, 호출 안 함)
  - 포핸드/백핸드: last_shot 이 검증되고 uncertain 이 아닐 때만 "마지막 타구는 …였습니다." (데모 설정에서는 항상 억제)
v2 에서 바뀐 것(문장 생성·점검만):
  1. 2구 표현: 2구 + '서브 종료' → "서브와 리턴, 2구 만에 … / 리턴 단계에서 끝난" (랠리라 부르지 않음).
     2구 + '랠리 종료' 또는 국면 없음 → "2구 만에" (랠리·리턴 어느 쪽도 단정하지 않음).
  2. 같은 선수 반복: 서버=득점자이면 이름을 한 번만 쓰고 '자신의 서브 포인트'로 서버 정보를 전달.
  3. 12(=12구 이상): "12구 이상 이어진 긴 랠리" (상한 표기 '이상'은 사실이므로 유지).
  4. 상황별 문형: 타구 수 구간(1 / 2 / 3–4 / 5–8 / 9–11 / 12+) × 득점 쪽(서버/리시버) × 국면, 구간마다 2–3개 변형.
     변형 선택은 seed_key(예: clip_id)의 해시로 결정 — 같은 입력이면 항상 같은 문장(재현 가능), 정답을 보지 않음.
  5. 점검 강화(check_v2): v1 점검 원칙(숫자는 rally_count 와 같은 값만, 포/백은 검증된 last_shot 만, 종료 방식 용어·INVENT 금지, 이름 훼손) +
     '랠리/공방'은 rally_count≥3 이거나 (타구 수 없음 & 랠리 종료)일 때만, '리턴'은 (2구 & 서브 종료) 또는 (타구 수 없음 & 서브 종료)일 때만,
     한글 수사로 개수 쓰기 금지, 그리고 **문장을 다시 읽어 얻은 서버·득점자·타구 수가 입력과 같은지** 확인(득점자 임의 변경 방지).
     실패하면 가장 짧은 안전 문장으로 대체."""
from __future__ import annotations
import hashlib, re, sys
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / 'commentary-bridge-tvl-20261128'))
import bridge as BR  # noqa: E402  (validate, name_of, FINISH_WORDS, PB, FC 재사용)

PB, FC = BR.PB, BR.FC
JOSA = {'이': ('이', '가'), '은': ('은', '는'), '을': ('을', '를'), '와': ('과', '와')}
HANGUL_COUNT = r'(한|두|세|네|다섯|여섯|일곱|여덟|아홉|열|열한|열두)\s*(번|개|차례)'

# ---- 문형 은행: {S}=서버, {R}=리시버, {n}=타구 수. 'srv' = 서버 득점, 'ret' = 리시버 득점 ----
BANK = {
    ('n1', 'srv'): ['{S이} 1구 만에 자신의 서브 포인트를 가져갑니다.',
                    '1구로 끝난 포인트, {S이} 자신의 서브에서 득점합니다.'],
    ('n1', 'ret'): ['{S의} 서브 포인트가 1구로 끝나고, {R이} 득점합니다.',
                    '1구로 끝난 {S의} 서브 포인트, {R이} 가져갑니다.'],
    ('n2s', 'srv'): ['서브와 리턴, 2구 만에 포인트가 끝나고 {S이} 자신의 서브 포인트를 지켜냅니다.',
                     '리턴 단계에서 끝난 2구 포인트, {S이} 자신의 서브 포인트를 가져갑니다.'],
    ('n2s', 'ret'): ['서브와 리턴, 2구 만에 끝난 포인트에서 {R이} {S의} 서브 포인트를 빼앗습니다.',
                     '{S의} 서브 포인트가 리턴 단계에서 2구 만에 끝나고, {R이} 가져갑니다.'],
    ('n2', 'srv'): ['{S이} 2구 만에 자신의 서브 포인트를 가져갑니다.'],
    ('n2', 'ret'): ['{S의} 서브 포인트가 2구 만에 끝나고, {R이} 가져갑니다.'],
    ('n34', 'srv'): ['{n}구 랠리 끝에 {S이} 자신의 서브 포인트를 지켜냅니다.',
                     '짧은 {n}구 랠리, {S이} 자신의 서브 포인트를 가져갑니다.',
                     '{S이} {n}구 만에 랠리를 마무리하며 자신의 서브 포인트를 지켜냅니다.'],
    ('n34', 'ret'): ['{n}구 랠리 끝에 {R이} {S의} 서브 포인트를 빼앗습니다.',
                     '{S의} 서브로 시작된 짧은 {n}구 랠리, {R이} 가져갑니다.',
                     '짧은 {n}구 랠리에서 {R이} {S의} 서브 포인트를 가져갑니다.'],
    ('n58', 'srv'): ['{n}구 랠리 끝에 {S이} 자신의 서브 포인트를 지켜냅니다.',
                     '{n}구까지 이어진 공방, {S이} 자신의 서브 포인트를 가져갑니다.',
                     '{S이} {n}구 랠리를 마무리하며 자신의 서브 포인트를 지켜냅니다.'],
    ('n58', 'ret'): ['{n}구 랠리 끝에 {R이} {S의} 서브 포인트를 빼앗습니다.',
                     '{S의} 서브로 시작된 {n}구 랠리, 마지막에 {R이} 포인트를 가져갑니다.',
                     '{n}구까지 이어진 공방에서 {R이} {S의} 서브 포인트를 가져갑니다.'],
    ('n911', 'srv'): ['{n}구까지 이어진 긴 랠리, {S이} 끝내 자신의 서브 포인트를 지켜냅니다.',
                      '{n}구의 긴 랠리 끝에 {S이} 자신의 서브 포인트를 가져갑니다.'],
    ('n911', 'ret'): ['{n}구까지 이어진 긴 랠리 끝에 {R이} {S의} 서브 포인트를 빼앗습니다.',
                      '{S의} 서브로 시작된 {n}구의 긴 랠리, {R이} 끝내 포인트를 가져갑니다.'],
    ('n12', 'srv'): ['12구 이상 이어진 긴 랠리 끝에 {S이} 자신의 서브 포인트를 지켜냅니다.',
                     '12구 이상 이어진 긴 공방, {S이} 끝내 자신의 서브 포인트를 가져갑니다.'],
    ('n12', 'ret'): ['12구 이상 이어진 긴 랠리 끝에 {R이} {S의} 서브 포인트를 빼앗습니다.',
                     '{S의} 서브로 시작된 12구 이상의 긴 공방, {R이} 끝내 포인트를 가져갑니다.'],
    ('ps', 'srv'): ['서브와 리턴 단계에서 포인트가 끝나고, {S이} 자신의 서브 포인트를 지켜냅니다.'],
    ('ps', 'ret'): ['{S의} 서브 포인트가 서브와 리턴 단계에서 끝나고, {R이} 가져갑니다.'],
    ('pr', 'srv'): ['랠리로 이어진 포인트에서 {S이} 자신의 서브 포인트를 지켜냅니다.'],
    ('pr', 'ret'): ['{S의} 서브로 시작된 랠리에서 {R이} 포인트를 가져갑니다.'],
    ('none', 'srv'): ['{S이} 자신의 서브 포인트를 가져갑니다.'],
    ('none', 'ret'): ['{S의} 서브 포인트를 {R이} 가져갑니다.'],
}
SAFE = {'srv': '{S이} 자신의 서브 포인트를 가져갑니다.', 'ret': '{S의} 서브 포인트를 {R이} 가져갑니다.'}


def _jong(w): return PB._jong(w)


def fill(t, S, R, n=None):
    def rep(m):
        nm = S if m.group(1) == 'S' else R; j = m.group(2)
        if not j: return nm
        if j in JOSA: return nm + JOSA[j][0 if _jong(nm) else 1]
        return nm + j
    t = re.sub(r'\{([SR])(이|은|을|와|의)?\}', rep, t)
    return t.replace('{n}', str(n)) if n is not None else t


def situation(c):
    n, ph = c.get('rally_count'), c.get('serve_or_rally')
    if n is not None:
        if n == 1: return 'n1'
        if n == 2: return 'n2s' if ph == '서브 종료' else 'n2'
        return 'n34' if n <= 4 else 'n58' if n <= 8 else 'n911' if n <= 11 else 'n12'
    return 'ps' if ph == '서브 종료' else 'pr' if ph == '랠리 종료' else 'none'


def pick(options, seed_key):
    h = int(hashlib.sha256(str(seed_key).encode()).hexdigest(), 16)
    return options[h % len(options)]


# ---- 문장 다시 읽기(평가에서도 같은 함수를 v1·v2 양쪽에 씀) ----
SCORE_V = r'(가져갑니다|득점합니다|지켜냅니다|빼앗습니다)'


def read_claims(text, names):
    """names: 문장에 나올 수 있는 두 선수 표현. → {'server','winner','count'(n,plus),'phase'}"""
    out = {'server': None, 'winner': None, 'count': None, 'phase': None}
    alt = '|'.join(re.escape(x) for x in sorted(names, key=len, reverse=True))
    subj = [(m.group(1), m.start(), m.end()) for m in re.finditer(rf'({alt})(?:이|가)\s', text)]
    poss = [m.group(1) for m in re.finditer(rf'({alt})의 서브', text)]
    served = [m.group(1) for m in re.finditer(rf'({alt})(?:이|가) 서브한', text)]
    # 득점자: 주격 표현 중 '서브한'이 바로 붙지 않은 것 가운데 뒤에 득점 동사가 오는 마지막 것
    cands = [s for s, a, b in subj if not text[b:].startswith('서브한') and re.search(SCORE_V, text[b:])]
    out['winner'] = cands[-1] if cands else None
    if served: out['server'] = served[0]
    elif poss: out['server'] = poss[0]
    elif '자신의 서브' in text and out['winner']: out['server'] = out['winner']
    m = re.search(r'(\d+)구( 이상)?', text)
    if m: out['count'] = (int(m.group(1)), bool(m.group(2)))
    if re.search(r'(?<!\d)1구', text) or '리턴' in text or '서브와 리턴' in text: out['phase'] = '서브 종료'
    elif '랠리' in text or '공방' in text: out['phase'] = '랠리 종료'
    return out


def check_v2(text, c, players):
    names = [BR.name_of(p, players) for p in BR.POS]; err = []
    exact, corrupt = FC._names_in(text, names)
    if corrupt: err.append(f'N 이름 훼손 의심 {corrupt}')
    W = BR.name_of(c['point_winner'], players); S = BR.name_of(c['server'], players)
    if not exact.get(W): err.append('N 득점 선수 이름 없음')
    if 'finish_type' not in c:
        bad = [w for w in BR.FINISH_WORDS if w in text]
        if bad: err.append(f'F 검증되지 않은 종료 방식 용어 {bad}')
    nums = set(re.findall(r'\d+', text)); allowed = {str(c['rally_count'])} if 'rally_count' in c else set()
    if nums - allowed: err.append(f'H 입력과 다른 숫자 {sorted(nums - allowed)}')
    if re.search(HANGUL_COUNT, text): err.append('H 한글 수사 개수 표현')
    for w in ('포핸드', '백핸드'):
        if w in text and c.get('last_shot') != w: err.append(f'H 검증되지 않은 타구 {w}')
    n, ph = c.get('rally_count'), c.get('serve_or_rally')
    if ('랠리' in text or '공방' in text) and not ((n is not None and n >= 3) or (n is None and ph == '랠리 종료')): err.append('H 검증되지 않은 랠리 표현')
    if '리턴' in text and not ((n == 2 and ph == '서브 종료') or (n is None and ph == '서브 종료')): err.append('H 검증되지 않은 리턴 표현')
    other = [w for w in FC.INVENT if w in text and w not in ('포핸드', '백핸드', '랠리')]
    if other: err.append(f'H 입력에 없는 정보 {other}')
    cl = read_claims(text, names)
    if cl['winner'] != W: err.append(f'W 문장 속 득점자({cl["winner"]}) ≠ 입력({W})')
    if cl['server'] != S: err.append(f'S 문장 속 서버({cl["server"]}) ≠ 입력({S})')
    if n is not None and cl['count'] != (n, n == 12): err.append(f'C 문장 속 타구 수 {cl["count"]} ≠ 입력 {n}')
    if n is None and cl['count'] is not None: err.append('C 입력에 없는 타구 수')
    return {'verdict': 'error' if err else 'pass', 'errors': err, 'claims': cl}


def bridge_v2(inp, seed_key=None):
    players = inp.get('players') or {}
    c, notes = BR.validate(inp)
    if 'server' not in c or 'point_winner' not in c:
        return {'route': 'hold', 'text': '서브 선수 또는 득점 선수 정보가 확실하지 않아 해설을 보류합니다.', 'clean': c, 'notes': notes, 'check': None}
    if 'finish_type' in c:   # v1 과 동일(변환만)
        r = BR.bridge(inp); r['version'] = 'v1-passthrough'; return r
    S = BR.name_of(c['server'], players); R = BR.name_of('아래쪽' if c['server'] == '위쪽' else '위쪽', players)
    side = 'srv' if c['point_winner'] == c['server'] else 'ret'
    sit = situation(c); key = seed_key if seed_key is not None else repr(sorted((k, v) for k, v in inp.items() if k != 'players'))
    tmpl = pick(BANK[(sit, side)], f'{key}|{sit}|{side}')
    text = fill(tmpl, S, R, c.get('rally_count'))
    ls = c.get('last_shot')
    if ls in ('포핸드', '백핸드'): text += f' 마지막 타구는 {ls}였습니다.'
    chk = check_v2(text, c, players); used = tmpl
    if chk['verdict'] != 'pass':
        used = SAFE[side]; text = fill(used, S, R); chk2 = check_v2(text, {k: v for k, v in c.items() if k in ('server', 'point_winner')}, players)
        chk = {**chk2, 'replaced_after': chk['errors']}
    return {'route': 'rule_5field_v2', 'text': text, 'template': used, 'situation': sit, 'side': side, 'clean': c, 'notes': notes, 'check': chk}
