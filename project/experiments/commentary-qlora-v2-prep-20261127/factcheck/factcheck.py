"""최소 사실 점검기 + 대체 규칙(D). 학습 없음. ZA 2세트 C 출력을 본 뒤 만들었으므로 ZA 결과는 개발 성능.

check(text, inp, players) → {'verdict': 'pass'|'error'|'uncertain', 'errors': [...], 'uncertain': [...]}
  inp = {"server","point_winner","finish_type"}, players = 경기 두 선수 표시 이름(설정 파일; 판단불가면 '위쪽 선수','아래쪽 선수')
  규칙 기반 패턴 검사이므로 의미 오류를 모두 찾는다고 가정하지 않는다. 역할을 확인할 수 없으면 'uncertain'.
점검 항목
  N 이름   : 선수 이름과 비슷하지만 다른 낱말(훼손), 경기 밖 이름 → error / 득점 선수 이름 없음 → error
  W 득점   : 득점 표현의 주어가 득점 선수가 아님, 실점 표현의 주어가 득점 선수 → error / 득점 표현을 찾지 못함 → uncertain
  S 서버   : '서버 X', 'X의 서브', 'X가 서브', 'X의 서브 포인트', 'X의 (서브 )에이스/서비스 위너/더블폴트' 의 X 가 서버가 아님, '리시버 X' 의 X 가 서버 → error
             랠리 종료(위너·아웃·네트)인데 서버를 드러내는 표현 없음 → uncertain
  F 종료   : 종료 용어 없음 · 다른 종료 용어 → error
  E 실수 주체(아웃·네트): 'X의 타구/공/실수/범실', 'X가 친 공', 'X가 네트를/아웃 실수' 의 X 가 득점 선수 → error, '리시버의 …' 인데 리시버가 득점 → error
  M 의미   : 에이스에 접촉·리턴 서술, 서비스 위너에 리턴 성공 서술, 더블폴트에 리턴 서술 또는 더블폴트 주체가 서버가 아님 → error
  H 지어냄 : 타구 종류·타구 수·랠리·점수·경기 상황·숫자 → error
decide(inp, players, c_text) → (final_text, source, check): 입력 모순 → 보류 메시지 / pass → C / 그 외 → A(phrase_bank.rule_template)
"""
from __future__ import annotations
import difflib, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
import phrase_bank as PB  # noqa: E402  (A 템플릿·정합 조합 — 고정본 그대로)

J = r'(?:이|가|은|는|을|를|의|에게|과|와|으로|로|도)?'
SCORE = r'(?:득점|포인트를\s*(?:가져|얻|따|챙|획득|확보|차지|승리)|포인트를\s*빼앗|서브 포인트를\s*(?:지켜|빼앗|가져)|이 포인트를\s*가져)'
LOSE = r'(?:포인트를\s*(?:내주|내줍|잃))'
FIN = {'서브 에이스': (['에이스'], ['서비스 위너', '더블폴트', '네트', '아웃']), '서비스 위너': (['서비스 위너'], ['에이스', '더블폴트', '네트', '아웃']),
       '더블폴트': (['더블폴트'], ['에이스', '서비스 위너', '위너']), '위너': (['위너'], ['서비스 위너', '에이스', '더블폴트', '네트', '아웃']),
       '아웃': (['아웃', '라인', '코트 밖'], ['네트', '위너', '에이스', '더블폴트']), '네트 실수': (['네트'], ['아웃', '위너', '에이스', '더블폴트', '라인'])}
INVENT = ['포핸드', '백핸드', '발리', '스매시', '스매쉬', '드롭', '드랍', '로브', '슬라이스', '크로스', '다운더라인', '다운 더 라인', '역방향', '랠리', '구째',
          '번째 타구', '스트로크', '게임 포인트', '브레이크', '세트', '듀스', '어드밴티지', '리드', '앞서', '분위기', '흐름', '서브 게임', '점수']


def _names_in(text, players):
    """선수 이름 출현 위치(정확 일치)와 이름 비슷한 다른 낱말(훼손 의심)"""
    exact = {p: [m.start() for m in re.finditer(re.escape(p), text)] for p in players}
    masked = text
    for p in players: masked = masked.replace(p, ' ' * len(p))
    corrupt = []
    for w in re.findall(r'[가-힣]{2,}', masked):
        stem = re.sub(r'(이|가|은|는|을|를|의|에게|과|와|으로|로|도)$', '', w)
        for p in players:
            if ' ' in p: continue
            if stem != p and len(stem) >= 2 and difflib.SequenceMatcher(None, stem, p).ratio() >= 0.6 and abs(len(stem) - len(p)) <= 2:
                corrupt.append(w)
    return exact, sorted(set(corrupt))


def _who(text, pattern, players):
    """pattern 안의 {N} 자리에 오는 선수 집합"""
    out = set()
    for p in players:
        if re.search(pattern.replace('{N}', re.escape(p)), text): out.add(p)
    return out


def check(text, inp, players):
    S, W, F = inp['server'], inp['point_winner'], inp['finish_type']; R = next((p for p in players if p != S), None)
    err, unc = [], []
    t = text.strip()
    if not t: return {'verdict': 'error', 'errors': ['빈 출력'], 'uncertain': []}
    sents = [s for s in re.split(r'(?<=[.!?])\s+', t) if s]
    if not 1 <= len(sents) <= 2: unc.append(f'문장 수 {len(sents)}')
    # N 이름
    exact, corrupt = _names_in(t, players)
    if corrupt: err.append(f'N 이름 훼손 의심 {corrupt}')
    if not exact.get(W): err.append('N 득점 선수 이름 없음')
    # H 지어냄
    inv = [w for w in INVENT if w in t] + re.findall(r'\d+', t)
    if inv: err.append(f'H 입력에 없는 정보 {inv}')
    # F 종료
    need, bad = FIN[F]
    if not any(w in t for w in need): err.append('F 종료 방식 용어 없음')
    badf = [w for w in bad if w in t and not (w == '위너' and F == '서비스 위너')]
    if badf: err.append(f'F 다른 종료 용어 {badf}')
    # W 득점·실점 — 동사에 가장 가까운 '이름+주격조사(이/가/은/는)' 만 주어로 본다(같은 문장 안). '이름의 …' 는 주어로 보지 않음
    subj = []
    for p in players:
        for m in re.finditer(re.escape(p) + r'(이|가|은|는)(?![가-힣])', t): subj.append((m.start(), p))
    def nearest(verb_pat):
        out = set()
        for m in re.finditer(verb_pat, t):
            cand = [(i, p) for i, p in subj if i < m.start() and '.' not in t[i:m.start()]]
            if cand: out.add(max(cand)[1])
        return out
    score_v = r'득점(?!\s*선수|은)(?:합|하|한|입)|포인트를\s*(?:[^.,]{0,10}?)(?:가져|얻|따|챙|획득|확보|차지|승리|빼앗)|포인트를\s*지켜'
    if F in ('서브 에이스', '서비스 위너', '위너'): score_v += r'|포인트를\s*(?:[^.,]{0,10}?)(?:끝내|끝냅|마무리)'
    scorer = nearest(score_v) | _who(t, r'포인트는\s*(?:서버\s*|리시버\s*)?{N}에게', players) | _who(t, r'득점은\s*(?:서버\s*|리시버\s*)?{N}', players) \
        | _who(t, r'{N}의\s*(?:득점|포인트가|몫)', players) | _who(t, r'(?:득점 선수(?:는)?|득점한)\s*{N}', players) | _who(t, r'{N}에게\s*(?:포인트가|돌아)', players)
    implied = _who(t, r'{N}의\s*(?:서브\s*)?(?:에이스|서비스 위너|위너)(?!를|가 나오며)', players) if F in ('서브 에이스', '서비스 위너', '위너') else set()
    loser = nearest(r'포인트를\s*(?:[^.,]{0,10}?)(?:내주|내줍|잃)')
    if scorer - {W}: err.append(f'W 득점 주체가 득점 선수가 아님 {sorted(scorer - {W})}')
    if W in loser: err.append('W 득점 선수를 실점 주체로 서술')
    if not (scorer & {W}) and not (implied & {W}) and not (loser and W not in loser): unc.append('W 득점 표현 확인 불가')
    # S 서버·리시버
    srv = _who(t, r'서버(?:인)?\s*{N}', players) | _who(t, r'{N}의\s*(?:두 번째\s*|연속\s*)?서브', players) | _who(t, r'{N}' + J + r'\s*(?:서브(?:를|한|하|권|로|만)|넣은 서브|두 번의 서브|서브 두)', players) \
        | _who(t, r'서브를\s*(?:넣은|넣던|날리는)\s*{N}', players) | _who(t, r'{N}' + J + r'\s*(?:자신의\s*)?서브 포인트', players) \
        | _who(t, r'{N}의\s*(?:서브\s*)?(?:에이스|서비스 위너|더블폴트)', players) | _who(t, r'{N}' + J + r'\s*(?:서브\s*)?(?:에이스|더블폴트)를', players)
    rcv = _who(t, r'리시버(?:인|로서)?\s*{N}', players) | _who(t, r'{N}' + J + r'\s*리시버로서', players) | _who(t, r'{N}' + J + r'\s*(?:[^.,]{0,10}?)상대 서브', players)
    if srv - {S}: err.append(f'S 서버가 아닌 선수를 서버로 서술 {sorted(srv - {S})}')
    if S in rcv: err.append('S 서버를 리시버로 서술')
    if F in ('위너', '아웃', '네트 실수') and not (srv & {S}) and not ('리시버' in t and W != S and W in rcv) and not re.search(r'상대 서브', t):
        unc.append('S 서버 표현 확인 불가')
    # E 실수 주체
    if F in ('아웃', '네트 실수'):
        actor = _who(t, r'{N}의\s*(?:타구|공|실수|범실|아웃|네트)', players) | _who(t, r'{N}' + J + r'\s*친\s*공', players) | _who(t, r'{N}' + J + r'\s*(?:[^.,]{0,8}?)(?:네트를|아웃)\s*실수', players)
        if W in actor: err.append('E 득점 선수를 실수 주체로 서술')
        if re.search(r'리시버의\s*(?:타구|공|실수|범실|네트|아웃)', t) and W != S: err.append('E 리시버가 득점했는데 리시버 실수로 서술')
        if re.search(r'(?:실수|범실)는\s*리시버', t) and W != S: err.append('E 리시버가 득점했는데 리시버 실수로 서술')
        if not actor and not re.search(r'(?:상대|리시버)(?:의|가)?\s*(?:타구|공|실수|범실|네트|아웃)|(?:실수|범실)는\s*(?:리시버|서버)', t):
            unc.append('E 실수 주체 표현 확인 불가')
    # M 의미
    if F == '서브 에이스' and re.search(r'닿았|받아냈|받아낸|건드렸|건드리긴|리턴이|리턴합|받아냅', t): err.append('M 에이스인데 접촉·리턴 서술')
    if F == '서비스 위너' and re.search(r'받아냅니다|받아낸 공|리턴합니다|리턴해', t): err.append('M 서비스 위너인데 리턴 성공 서술')
    if F == '더블폴트':
        if '리턴' in t: err.append('M 더블폴트인데 리턴 서술')
        dfw = _who(t, r'{N}' + J + r'\s*(?:[^.,]{0,10}?)더블폴트', players) - _who(t, r'더블폴트로\s*{N}', players)
        if dfw - {S}: err.append(f'M 더블폴트 주체가 서버가 아님 {sorted(dfw - {S})}')
    return {'verdict': 'error' if err else ('uncertain' if unc else 'pass'), 'errors': err, 'uncertain': unc}


HOLD = '입력 이벤트가 서로 맞지 않아 해설을 보류합니다(서브: {S}, 득점: {W}, 종료 방식: {F}).'


def decide(inp, players, c_text):
    S, W, F = inp['server'], inp['point_winner'], inp['finish_type']
    if F not in FIN or not PB.consistent(F, S == W) or W not in players or S not in players:
        return HOLD.format(S=S, W=W, F=F), 'hold_inconsistent_input', None
    c = check(c_text, inp, players)
    if c['verdict'] == 'pass': return c_text, 'C_qlora', c
    return PB.rule_template(inp)[0], 'A_fallback', c
