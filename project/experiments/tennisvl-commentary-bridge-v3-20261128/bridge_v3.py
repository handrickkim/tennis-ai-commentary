"""TennisVL 5필드 → 한국어 해설 연결기 v3 (CPU, 규칙 기반). v1(commentary-bridge-tvl-20261128/bridge.py)·v2(tennisvl-commentary-bridge-v2-20261128/bridge_v2.py)는
수정하지 않고 import 만 한다. 데모(8771)에는 연결하지 않는다.

v1·v2 에서 그대로 재사용
  - 입력 검증·충돌 처리 BR.validate (값 범위, rally_count↔last_shot / rally_count↔serve_or_rally 충돌 시 둘 다 버림, finish_type 검증)
  - 보류(hold) 조건: 서버·득점자 중 하나라도 검증 안 되면 해설 보류(문장 동일)
  - finish_type 이 검증된 경우: v1 경로 그대로(qlora_v2 입력 변환만, 호출 안 함)
  - 점검 V2.check_v2 의 규칙(숫자=rally_count, 포/백은 검증된 last_shot 만, 종료 방식 용어·INVENT 금지, '랠리/공방'·'리턴' 허용 조건, 한글 수사 금지, 이름 훼손)
v3 에서 바뀐 것
  1. 문형 은행 전면 교체(BANK). 사람 평가(2026-11-28, 개발용)에서 방송 사용 불가(N) 13개 문형을 모두 제거하고, 메모 제안을 반영:
     득점자를 문장 앞에 두는 중계체("Kenin, …!"), 설명문형('1구로 끝난 포인트', '…가 끝나고', '리턴 단계') 제거,
     '랠리를 마무리하며'(결정타 암시) 제거, '짧은'·'마지막에' 제거, 서버 득점은 '지켜냅니다' 중심.
  2. 선수 이름: 영문 원문(성) 유지, '선수' 호칭은 기본적으로 쓰지 않음(honorific='none'). 'first' 이면 첫 언급에만 '선수'.
     영문 이름 뒤에는 조사를 붙이지 않는 문형만 사용(이름 뒤는 ',' 또는 '의') → 받침 판정 오류 없음.
     이름이 없으면(위치 표기) '위쪽 선수'/'아래쪽 선수' 를 그대로 씀(위치 표기의 일부라 반복으로 보지 않음).
  3. 근거 없는 표현 금지 목록(IMPLY) 추가: 결정타·실수를 암시하는 표현(마무리하며, 결정타, 실수, 범실, 리턴 단계 …)은 finish_type 이 검증돼도 규칙 문형에서는 쓰지 않음.
  4. 반복 억제: 같은 경기에서 직전 포인트에 쓴 문형은 후보에서 뺀 뒤(후보가 2개 이상일 때) 고정 시드 해시로 선택 — 무작위 없음, 같은 입력·같은 직전 문형이면 항상 같은 문장.
  5. 판정 장면 보류 경로(hold_soft): 입력에 point_complete=False(또는 serve_fault=True 이고 serve_number 미상)가 **명시적으로** 주어질 때만 사용.
     이 필드가 없으면(현재 파이프라인) 보류 여부를 추측하지 않고 일반 경로를 탄다.
  6. 문장 재해석 read_claims_v3: v2 read_claims 의 주격 표현에 더해 '이름, …' 중계체와 '서브 한 방(=1구)', '12구 넘게(=12구 이상)'를 읽음."""
from __future__ import annotations
import hashlib, re, sys
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / 'tennisvl-commentary-bridge-v2-20261128'))
import bridge_v2 as V2  # noqa: E402
BR = V2.BR
SEED = 'tennis-commentary-v3-20261128'   # 고정 시드(문형 선택 해시에 섞음)
OTHER = {'위쪽': '아래쪽', '아래쪽': '위쪽'}

# ---- 문형 은행: {S}=서버, {R}=리시버 (이름 뒤 조사 없음), {n}=타구 수. srv=서버 득점, ret=리시버 득점 ----
BANK = {
    ('n1', 'srv'): ['{S}, 서브 한 방으로 포인트를 가져갑니다!',
                    '서브 한 방! {S}, 자신의 서브 포인트를 지켜냅니다.'],
    ('n1', 'ret'): ['1구 만에 승부가 납니다. {R}, {S}의 서브 포인트를 가져갑니다.',
                    '{R}, 1구 만에 {S}의 서브 포인트를 가져갑니다!'],
    ('n2s', 'srv'): ['서브와 리턴, 2구 만에 승부가 납니다. {S}, 자신의 서브 포인트를 지켜냅니다!',
                     '{S}, 서브와 리턴, 2구 만에 자신의 서브 포인트를 지켜냅니다.'],
    ('n2s', 'ret'): ['서브와 리턴, 2구 만에 승부가 납니다. {R}, {S}의 서브 포인트를 가져갑니다!',
                     '{R}, 서브와 리턴, 2구 만에 {S}의 서브 포인트를 가져갑니다.'],
    ('n2', 'srv'): ['{S}, 2구 만에 자신의 서브 포인트를 지켜냅니다.',
                    '2구 만에 승부가 납니다. {S}, 자신의 서브 포인트를 지켜냅니다!'],
    ('n2', 'ret'): ['{R}, 2구 만에 {S}의 서브 포인트를 가져갑니다.',
                    '2구 만에 승부가 납니다. {R}, {S}의 서브 포인트를 가져갑니다!'],
    ('n34', 'srv'): ['{S}, {n}구 만에 자신의 서브 포인트를 지켜냅니다!',
                     '{n}구 만에 포인트가 끝납니다. {S}, 자신의 서브 포인트를 지켜냅니다.',
                     '{S}, {n}구 랠리 끝에 자신의 서브 포인트를 지켜냅니다.'],
    ('n34', 'ret'): ['{R}, {n}구 만에 {S}의 서브 포인트를 가져갑니다!',
                     '{n}구 만에 포인트가 끝납니다. {R}, {S}의 서브 포인트를 가져갑니다.',
                     '{R}, {n}구 랠리 끝에 {S}의 서브 포인트를 빼앗습니다.'],
    ('n58', 'srv'): ['{S}, {n}구 랠리 끝에 자신의 서브 포인트를 지켜냅니다!',
                     '{n}구까지 이어진 공방! {S}, 자신의 서브 포인트를 지켜냅니다.',
                     '{n}구 랠리가 이어집니다. {S}, 끝내 자신의 서브 포인트를 지켜냅니다.'],
    ('n58', 'ret'): ['{R}, {n}구 랠리 끝에 {S}의 서브 포인트를 가져갑니다!',
                     '{S}의 서브로 시작된 {n}구 랠리! {R}, 포인트를 가져갑니다.',
                     '{n}구까지 이어진 공방! {R}, {S}의 서브 포인트를 빼앗습니다.'],
    ('n911', 'srv'): ['{n}구의 긴 랠리! {S}, 끝내 자신의 서브 포인트를 지켜냅니다.',
                      '{S}, {n}구까지 이어진 긴 랠리 끝에 자신의 서브 포인트를 지켜냅니다!'],
    ('n911', 'ret'): ['{n}구의 긴 랠리! {R}, 끝내 {S}의 서브 포인트를 가져갑니다.',
                      '{R}, {n}구까지 이어진 긴 랠리 끝에 {S}의 서브 포인트를 빼앗습니다!'],
    ('n12', 'srv'): ['12구 넘게 이어진 랠리! {S}, 자신의 서브 포인트를 지켜냅니다.',
                     '{S}, 12구 이상의 긴 랠리 끝에 자신의 서브 포인트를 지켜냅니다!'],
    ('n12', 'ret'): ['12구 넘게 이어진 랠리! {R}, 끝내 {S}의 서브 포인트를 가져갑니다.',
                     '{R}, 12구 이상의 긴 공방 끝에 {S}의 서브 포인트를 빼앗습니다!'],
    ('ps', 'srv'): ['서브와 리턴에서 승부가 납니다. {S}, 자신의 서브 포인트를 지켜냅니다.',
                    '{S}, 서브 직후 자신의 서브 포인트를 지켜냅니다!'],
    ('ps', 'ret'): ['서브와 리턴에서 승부가 납니다. {R}, {S}의 서브 포인트를 가져갑니다.',
                    '{R}, 서브 직후 {S}의 서브 포인트를 가져갑니다!'],
    ('pr', 'srv'): ['{S}, 랠리 끝에 자신의 서브 포인트를 지켜냅니다.',
                    '랠리가 이어집니다. {S}, 끝내 자신의 서브 포인트를 지켜냅니다!'],
    ('pr', 'ret'): ['{R}, 랠리 끝에 {S}의 서브 포인트를 가져갑니다!',
                    '{S}의 서브로 시작된 랠리! {R}, 포인트를 가져갑니다.'],
    ('none', 'srv'): ['{S}, 자신의 서브 포인트를 지켜냅니다!'],
    ('none', 'ret'): ['{R}, {S}의 서브 포인트를 가져갑니다!'],
}
SAFE = {'srv': '{S}, 자신의 서브 포인트를 지켜냅니다.', 'ret': '{R}, {S}의 서브 포인트를 가져갑니다.'}
# 판정 장면 보류(명시적 입력이 있을 때만). 득점자를 말하지 않음.
HOLD_SOFT = {'point_incomplete': '{S}의 서브로 시작된 포인트, 판정 장면은 화면에 담기지 않았습니다.',
             'fault_unresolved': '{S}의 서브가 폴트로 판정됩니다. 첫 서브인지 확인되지 않아 포인트 결과는 단정하지 않습니다.'}
# 결정타·실수·단계 등 근거 없는 함의(규칙 문형에서는 항상 금지)
IMPLY = ('마무리하며', '마무리', '결정타', '결정구', '실수', '범실', '에러', '리턴 단계', '단계에서 끝난', '1구로 끝난', '짧은', '마지막에', '한 방에 끝', '꽂')


# ---- 이름 ----
def display_names(players, server, honorific='none'):
    """players: {'위쪽': 'Kenin 선수' 또는 'Kenin', ...} → 문장에 쓸 표기. 이름 없음 → '위쪽 선수'(위치 표기)."""
    out = {}
    for p in BR.POS:
        v = (players or {}).get(p)
        if v: out[p] = {'base': re.sub(r'\s*선수$', '', v.strip()), 'named': True}
        else: out[p] = {'base': f'{p} 선수', 'named': False}
    return out


def fill(t, names, server, honorific='none', n=None):
    """{S}/{R} 채우기. honorific='first': 이름 있는 선수의 첫 언급에만 ' 선수'."""
    S, R = server, OTHER[server]; seen = set()

    def rep(m):
        pos = S if m.group(1) == 'S' else R; d = names[pos]
        s = d['base']
        if honorific == 'first' and d['named'] and pos not in seen: s += ' 선수'
        seen.add(pos); return s
    t = re.sub(r'\{([SR])\}', rep, t)
    return t.replace('{n}', str(n)) if n is not None else t


def name_forms(names):
    """read_claims 용 표기 목록(긴 것 우선): 'Kenin 선수', 'Kenin', '위쪽 선수' …  → {표기: 위치}"""
    f = {}
    for p, d in names.items():
        f[d['base']] = p
        if d['named']: f[d['base'] + ' 선수'] = p
    return f


# ---- 선택 정책(고정 시드, 직전 문형 회피) ----
def pick(options, seed_key, avoid=()):
    cand = [o for o in options if o not in set(avoid)] if len(options) > 1 else list(options)
    if not cand: cand = list(options)
    h = int(hashlib.sha256(f'{SEED}|{seed_key}'.encode()).hexdigest(), 16)
    return cand[h % len(cand)]


# ---- 문장 다시 읽기 ----
SCORE_V = V2.SCORE_V


def read_claims_v3(text, forms):
    """forms: {표기: 위치}. → {'server','winner'(위치), 'count'(n, plus), 'phase'}  — v2 의 주격 표현과 v3 의 '이름, …' 표현을 모두 읽음."""
    out = {'server': None, 'winner': None, 'count': None, 'phase': None}
    alt = '|'.join(re.escape(x) for x in sorted(forms, key=len, reverse=True))
    cands = []
    for m in re.finditer(rf'({alt})(, |(?:이|가)\s)', text):
        b = m.end()
        if text[b:].startswith('서브한'): continue
        if re.search(SCORE_V, text[b:]): cands.append(forms[m.group(1)])
    out['winner'] = cands[-1] if cands else None
    served = [forms[m.group(1)] for m in re.finditer(rf'({alt})(?:이|가) 서브한', text)]
    poss = [forms[m.group(1)] for m in re.finditer(rf'({alt})의 서브', text)]
    if served: out['server'] = served[0]
    elif poss: out['server'] = poss[0]
    elif ('자신의 서브' in text or re.search(r'서브 (한 방|하나)', text)) and out['winner']: out['server'] = out['winner']
    m = re.search(r'(\d+)구( 이상| 넘게)?', text)
    if m: out['count'] = (int(m.group(1)), bool(m.group(2)))
    elif re.search(r'서브 (한 방|하나)', text): out['count'] = (1, False)
    if re.search(r'(?<!\d)1구|서브 (한 방|하나)|서브 직후', text) or '리턴' in text: out['phase'] = '서브 종료'
    elif '랠리' in text or '공방' in text: out['phase'] = '랠리 종료'
    return out


def check_v3(text, c, names, honorific='none', forms=None):
    """V2.check_v2 규칙을 재사용(위치 표기 기준으로 다시 돌림) + v3 전용 점검."""
    forms = forms or name_forms(names)
    # v2 점검: 이름 관련 규칙은 v3 표기 기준으로 다시 하므로, 이름을 위치 표기로 치환한 문장으로 v2 규칙(숫자·용어·랠리·리턴·INVENT)을 돌린다.
    plain = text
    for f, p in sorted(forms.items(), key=lambda x: -len(x[0])): plain = plain.replace(f, f'<{p}>')
    plain = plain.replace('<위쪽>', '위쪽 선수가 ').replace('<아래쪽>', '아래쪽 선수가 ')  # 이름 자리 표시(규칙 점검용)
    e2 = [e for e in V2.check_v2(plain, c, {})['errors'] if e[0] not in 'WSCN']
    err = list(e2)
    exact, corrupt = BR.FC._names_in(text, list(forms))
    if corrupt: err.append(f'N 이름 훼손 의심 {corrupt}')
    bad = [w for w in IMPLY if w in text]
    if bad: err.append(f'I 근거 없는 함의 표현 {bad}')
    # '선수' 호칭: 이름 있는 선수에게 붙은 '선수'
    extra = sum(len(re.findall(re.escape(d['base']) + r' 선수', text)) for d in names.values() if d['named'])
    if honorific == 'none' and extra: err.append('P 불필요한 선수 호칭')
    if honorific == 'first':
        for d in names.values():
            if d['named'] and len(re.findall(re.escape(d['base']) + r' 선수', text)) > 1: err.append('P 선수 호칭 반복')
    # 같은 선수 이름 2회 이상 금지
    for p, d in names.items():
        k = len(re.findall(re.escape(d['base']) + r'(?![A-Za-z])', text))
        if k > 1: err.append(f'R 같은 선수 표기 {k}회')
    # 영문 이름 바로 뒤 조사 금지(받침 판정 불가)
    for d in names.values():
        if d['named'] and re.search(re.escape(d['base']) + r'(?: 선수)?(이|가|은|는|을|를|과|와)(?![가-힣])', text): err.append('J 영문 이름 뒤 조사')
    cl = read_claims_v3(text, forms); n = c.get('rally_count')
    if cl['winner'] != c['point_winner']: err.append(f'W 문장 속 득점자({cl["winner"]}) ≠ 입력({c["point_winner"]})')
    if cl['server'] != c['server']: err.append(f'S 문장 속 서버({cl["server"]}) ≠ 입력({c["server"]})')
    if n is not None and cl['count'] != (n, n == 12): err.append(f'C 문장 속 타구 수 {cl["count"]} ≠ 입력 {n}')
    if n is None and cl['count'] is not None: err.append('C 입력에 없는 타구 수')
    ph = c.get('serve_or_rally')
    if cl['phase'] and ph and cl['phase'] != ph: err.append(f'P 문장 속 국면 {cl["phase"]} ≠ 입력 {ph}')
    return {'verdict': 'error' if err else 'pass', 'errors': err, 'claims': cl}


def soft_hold_reason(inp):
    """명시적 입력이 있을 때만(추측 금지). 불확실 표시된 필드는 쓰지 않음."""
    unc = set(inp.get('uncertain') or [])
    if inp.get('point_complete') is False and 'point_complete' not in unc: return 'point_incomplete'
    if inp.get('serve_fault') is True and 'serve_fault' not in unc and inp.get('serve_number') not in (1, 2): return 'fault_unresolved'
    return None


def bridge_v3(inp, seed_key=None, prev_template=None, honorific='none'):
    players = inp.get('players') or {}
    c, notes = BR.validate(inp)
    if 'server' not in c:   # 서버를 모르면 v2 와 동일하게 보류
        return {'route': 'hold', 'text': '서브 선수 또는 득점 선수 정보가 확실하지 않아 해설을 보류합니다.', 'clean': c, 'notes': notes, 'check': None}
    names = display_names(players, c['server'], honorific); forms = name_forms(names)
    reason = soft_hold_reason(inp)
    if reason:   # 득점자 정보가 있어도 쓰지 않음
        t = fill(HOLD_SOFT[reason], names, c['server'], honorific)
        bad = [w for w in IMPLY if w in t]
        return {'route': 'hold_soft', 'reason': reason, 'text': t, 'template': HOLD_SOFT[reason], 'clean': c, 'notes': notes,
                'check': {'verdict': 'error' if bad else 'pass', 'errors': bad}}
    if 'point_winner' not in c:
        return {'route': 'hold', 'text': '서브 선수 또는 득점 선수 정보가 확실하지 않아 해설을 보류합니다.', 'clean': c, 'notes': notes, 'check': None}
    if 'finish_type' in c:   # v1/v2 와 동일(변환만)
        r = BR.bridge(inp); r['version'] = 'v1-passthrough'; return r
    side = 'srv' if c['point_winner'] == c['server'] else 'ret'; sit = V2.situation(c)
    key = seed_key if seed_key is not None else repr(sorted((k, v) for k, v in inp.items() if k != 'players'))
    tmpl = pick(BANK[(sit, side)], f'{key}|{sit}|{side}', avoid=(prev_template,) if prev_template else ())
    text = fill(tmpl, names, c['server'], honorific, c.get('rally_count'))
    ls = c.get('last_shot')
    if ls in ('포핸드', '백핸드'): text += f' 마지막 타구는 {ls}였습니다.'
    chk = check_v3(text, c, names, honorific, forms); used = tmpl
    if chk['verdict'] != 'pass':
        used = SAFE[side]; text = fill(used, names, c['server'], honorific)
        chk2 = check_v3(text, {k: v for k, v in c.items() if k in ('server', 'point_winner')}, names, honorific, forms)
        chk = {**chk2, 'replaced_after': chk['errors']}
    return {'route': 'rule_5field_v3', 'text': text, 'template': used, 'situation': sit, 'side': side, 'clean': c, 'notes': notes, 'check': chk}


def generate_match(points, honorific='none'):
    """points: 같은 경기의 포인트를 시간 순서로 [(seed_key, inp), …] → 결과 리스트. 직전 포인트 문형을 회피(결정적)."""
    out, prev = [], None
    for key, inp in points:
        r = bridge_v3(inp, seed_key=key, prev_template=prev, honorific=honorific); out.append(r)
        prev = r.get('template') if r['route'] == 'rule_5field_v3' else prev
    return out
