"""단계 분해 득점자 추론 — 중간 정답 생성 가능성 조사(CPU, 원본 읽기 전용).
대상: r1 분할의 학습 경기 164경기 전체 포인트(rallies_train.jsonl 중 train_matches). 검증 18경기(340)·공식 테스트·AF 미사용.
세 출처를 독립적으로 만든다:
  A. 랠리 규칙: 마지막 타구 선수(역할) + 마지막 타구 결과 → 득점자 (결정적 함수 rule_winner)
  B. point_outcome 문자열: '<선수 이름> <winner|forced-error|unforced-error>' → 득점자
  C. 점수 전이: 같은 경기 다음 turn 의 score_state(포인트 전 점수) − 이번 score_state → 한 포인트로 설명되는 득점자
기존 정답(labels.target)은 A 와 같은 규칙으로 만든 것이므로 A 와의 일치는 순환적 → 독립 검증은 C 기준."""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; EXP = ROOT.parent
R1 = EXP / 'tennisvl-qlora-20261128'; INT = EXP / 'tennisvl-integration-20261127'
sys.path.insert(0, str(R1 / 'scripts')); import labels as L  # noqa: E402  (읽기 전용 import)
HALF_W, HALF_L = 4.115, 11.885
SERVES = ('first serve', 'second serve')
OTHER = {'server': 'returner', 'returner': 'server'}


# ---------- 중간 정답 ----------
def intermediate(m):
    r = m.get('rally') or []; ss = m['score_state']; S, Rn = ss['server'], ss['returner']
    flags = []
    if not r: return {'status': 'no_rally', 'flags': ['no_rally']}
    n = len(r); last = r[-1]
    if r[0]['type'] not in SERVES: flags.append('first_shot_not_serve')
    if r[0]['hitter'] != S: flags.append('serve_hitter_not_server')
    if any(s['hitter'] == r[i - 1]['hitter'] for i, s in enumerate(r) if i): flags.append('hitters_not_alternating')
    if any(s['type'] in SERVES for s in r[1:]): flags.append('serve_inside_rally')
    if any(s['shot_outcome'] != 'in' for s in r[:-1]): flags.append('non_final_shot_not_in')
    if any(s['hitter'] not in (S, Rn) for s in r): flags.append('unknown_hitter_name')
    role = 'server' if last['hitter'] == S else 'returner' if last['hitter'] == Rn else None
    parity = 'server' if n % 2 == 1 else 'returner'
    if role and role != parity: flags.append('hitter_parity_conflict')
    so = last['shot_outcome']; outcome = so if so in ('winner', 'forced-error', 'unforced-error') else None
    # 결과 세부 유형(테니스 상황)
    b = last.get('bounce_pos_xy'); hy = (last.get('hitter_pos_xy') or [None, None])[1]
    bxy = b if isinstance(b, list) and len(b) == 2 else None
    if n == 1 and last['type'] == 'first serve' and so != 'winner': sub = 'first_serve_fault'      # 포인트 아님(두 번째 서브로 이어짐)
    elif n == 1 and so == 'winner': sub = 'ace_or_service_winner'
    elif n == 1 and last['type'] == 'second serve' and so != 'winner': sub = 'double_fault'
    elif n == 2 and so == 'winner': sub = 'return_winner'
    elif n == 2 and outcome in ('forced-error', 'unforced-error'): sub = 'return_error'
    elif outcome == 'winner': sub = 'rally_winner'
    elif outcome in ('forced-error', 'unforced-error'):
        if bxy is None or hy is None: sub = 'rally_error_no_bounce'
        elif bxy[1] * hy > 0: sub = 'rally_error_net'           # 자기 코트에 떨어짐 → 네트
        elif abs(bxy[0]) > HALF_W or abs(bxy[1]) > HALF_L: sub = 'rally_error_out'
        else: sub = 'rally_error_bounce_in'                        # 오류인데 바운스가 코트 안 → 위치 판별 불가
    else: sub = 'unknown_outcome'
    return {'status': 'ok', 'n': n, 'server': S, 'returner': Rn, 'last_hitter': last['hitter'], 'last_hitter_role': role, 'parity_role': parity,
            'last_outcome': outcome, 'error_kind': ('forced' if outcome == 'forced-error' else 'unforced' if outcome == 'unforced-error' else None),
            'outcome_subtype': sub, 'flags': flags}


def rule_winner(it):
    """결정적 규칙: 반환 'server'/'returner'/'not_point'/'unknown'."""
    if it['status'] != 'ok': return 'unknown'
    sub = it['outcome_subtype']
    if sub == 'first_serve_fault': return 'not_point'
    if sub == 'double_fault': return 'returner'                       # 두 번째 서브 실패 → 리시버 득점
    if sub == 'ace_or_service_winner': return 'server'
    role = it['last_hitter_role']
    if role is None or it['last_outcome'] is None: return 'unknown'
    return role if it['last_outcome'] == 'winner' else OTHER[role]   # 위너 → 친 선수, 실수(강제·비강제) → 상대


def po_winner(m):
    po = m.get('point_outcome'); ss = m['score_state']
    if not po: return 'unknown', None
    mm = re.match(r'^(.*) (winner|forced-error|unforced-error)$', po)
    if not mm: return 'unknown', None
    name, oc = mm[1], mm[2]
    role = 'server' if name == ss['server'] else 'returner' if name == ss['returner'] else None
    if role is None: return 'unknown', oc
    return (role if oc == 'winner' else OTHER[role]), oc


# ---------- 점수 전이 ----------
PT = {'0': 0, '15': 1, '30': 2, '40': 3}
def short_map(m):
    mi = m['match_info']; return {mi['player_1']['name']: mi['player_1']['short'], mi['player_2']['name']: mi['player_2']['short']}
def state(m):
    ss = m['score_state']; sh = short_map(m)
    try:
        S, R = sh[ss['server']], sh[ss['returner']]
        g = lambda k, p: str((ss.get(k) or {}).get(p, '')).strip()
        return {'S': (int(g('sets', S) or 0), int(g('games_in_current_set', S)), g('points_in_current_game', S) or '0'),
                'R': (int(g('sets', R) or 0), int(g('games_in_current_set', R)), g('points_in_current_game', R) or '0'), 'names': (ss['server'], ss['returner'])}
    except (KeyError, ValueError): return None


def after_candidates(st, w):
    """w('S'/'R') 가 한 포인트를 땄을 때 가능한 다음 상태들(이름 기준 dict)."""
    o = 'R' if w == 'S' else 'S'; (sw, gw, pw), (so, go, po) = st[w], st[o]; out = []
    def game_won():
        res = [{w: (sw, gw + 1, '0'), o: (so, go, '0')}]                          # 세트 계속(긴 마지막 세트 포함)
        if gw + 1 >= 6 and (gw + 1 - go >= 2 or gw + 1 == 7): res.append({w: (sw + 1, 0, '0'), o: (so + 1 - 1, 0, '0')})   # 세트 종료
        return res
    tb = gw == go and gw >= 6
    if tb:
        if pw.isdigit() and po.isdigit():
            a, c = int(pw) + 1, int(po)
            out.append({w: (sw, gw, str(a)), o: (so, go, po)})
            if a >= 7 and a - c >= 2: out += game_won()
        return out, 'tiebreak'
    if pw in ('0', '15', '30'):
        out.append({w: (sw, gw, {'0': '15', '15': '30', '30': '40'}[pw]), o: (so, go, po)})
    elif pw == '40':
        if po in ('0', '15', '30'): out += game_won()
        elif po == '40': out.append({w: (sw, gw, 'AD'), o: (so, go, '40')})
        elif po == 'AD': out.append({w: (sw, gw, '40'), o: (so, go, '40')})
    elif pw == 'AD': out += game_won()
    return out, 'regular'


def score_winner(cur, nxt):
    """cur·nxt: 같은 경기 연속 turn 의 원시 meta. 반환 (승자 이름 또는 None, 상태)."""
    a, b = state(cur), state(nxt)
    if a is None or b is None: return None, 'score_unparsable'
    na = dict(zip('SR', a['names'])); after = {}
    for nm in a['names']:
        k = 'S' if b['names'][0] == nm else 'R' if b['names'][1] == nm else None
        if k is None: return None, 'players_changed'
        after[nm] = b[k]
    norm = lambda t: (t[0], t[1], '0' if t[2] in ('', '0') else t[2])
    if all(norm(after[na[k]]) == norm(a[k]) for k in 'SR'): return None, 'score_unchanged'
    hits, kind = [], None
    for w in 'SR':
        cands, kind = after_candidates(a, w)
        if any(all(norm(c[k]) == norm(after[na[k]]) for k in 'SR') for c in cands): hits.append(w)
    if len(hits) == 1: return na[hits[0]], 'decided' + ('_tiebreak' if kind == 'tiebreak' else '')
    return None, ('ambiguous' if hits else 'not_one_point') + ('_tiebreak' if kind == 'tiebreak' else '')


def main():
    sp = json.loads((R1 / 'data/split.json').read_text()); TR = set(sp['train_matches']); VA = set(sp['val_matches'])
    rows = [json.loads(l) for l in open(INT / 'meta/rallies_train.jsonl')]
    rows = [r for r in rows if r['match_id'] in TR]; assert not {r['match_id'] for r in rows} & VA
    r1ids = {json.loads(l)['clip_id'] for l in open(R1 / 'data/train.jsonl')}
    bym = defaultdict(dict)
    for r in rows: bym[r['match_id']][r['turn']] = r
    out = []
    for r in rows:
        m = r['meta']; cid = Path(r['video']).stem; it = intermediate(m); A = rule_winner(it)
        Bw, Boc = po_winner(m); nxt = bym[r['match_id']].get(r['turn'] + 1)
        cw, cst = score_winner(m, nxt['meta']) if nxt else (None, 'last_turn_of_match')
        C = None if cw is None else ('server' if cw == m['score_state']['server'] else 'returner')
        g, why = L.target(m)
        out.append({'clip_id': cid, 'match_id': r['match_id'], 'turn': r['turn'], 'in_r1_train': cid in r1ids, **{f'it_{k}': v for k, v in it.items()},
                    'A_rule': A, 'B_point_outcome': Bw, 'B_outcome_word': Boc, 'C_score': C, 'C_status': cst,
                    'gold_role': (None if g is None else ('server' if g['point_winner'] == g['server'] else 'returner')), 'gold_excl_reason': why})
    (ROOT / 'results/intermediate_train.jsonl').write_text(''.join(json.dumps(o, ensure_ascii=False) + '\n' for o in out))
    print('rows', len(out), 'r1 train rows', sum(o['in_r1_train'] for o in out))


if __name__ == '__main__':
    main()
