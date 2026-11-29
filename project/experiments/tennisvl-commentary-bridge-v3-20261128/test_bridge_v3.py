"""bridge_v3 전수 시험(CPU, 정답 미사용). 실행: python -I -B test_bridge_v3.py
입력 공간(v2 시험과 동일한 9,216 조합): server 2 × winner 2 × rally_count {None,1..12,0,13,'5'} × serve_or_rally {None,서브 종료,랠리 종료}
          × last_shot {None,서브,포핸드,백핸드} × uncertain {없음,[last_shot]} × players {위치, 이름} × seed 3개
확장: × honorific {none, first}(=18,432) + 직전 문형 회피(모든 후보를 직전 문형으로 지정) + 보류 경로(point_complete/serve_fault) + finish_type·hold 경로
확인:
 (1) 점검 통과  (2) 사실 보존 — 내부 재해석(read_claims_v3)과 **별도의 문자열 판정기**(oracle) 둘 다로 서버·득점자·타구 수 = 검증된 입력
 (3) v2 와 사실 일치(같은 입력에서 v2 read_claims 와 v3 판정이 같은 서버·득점자·타구 수)  (4) 포/백은 검증된 경우만
 (5) 종료 방식·함의 금지어 0  (6) '선수' 호칭 규칙  (7) 같은 이름 2회 금지  (8) 결정성  (9) 직전 문형 회피
 (10) point_complete/serve_fault 가 없으면 결과가 v3 일반 경로와 동일(추측 없음)  (11) 보류 문장에 득점자·득점 동사 없음  (12) 모든 문형 1회 이상 렌더"""
import itertools, json, re, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); import bridge_v3 as V3  # noqa: E402
V2, BR = V3.V2, V3.BR
POS = ('위쪽', '아래쪽'); NAMES = {'위쪽': 'Kenin 선수', '아래쪽': 'De Minaur 선수'}   # 띄어쓰기 있는 이름 포함
cnt = Counter(); fails = []; rendered = Counter()


def oracle(text, names, S, W, n):
    """read_claims 와 독립인 판정: 문형 구조(이름 뒤 ', ' = 득점자, '의 서브' = 서버, '자신의 서브' = 서버=득점자)를 직접 확인"""
    b = {p: names[p]['base'] for p in POS}; R = V3.OTHER[S]; e = []
    head = [p for p in POS if re.search(re.escape(b[p]) + r'( 선수)?, ', text)]
    if head != [W]: e.append(f'oracle 득점자 {head}≠{W}')
    if W == S:
        if not re.search(r'자신의 서브|서브 한 방', text): e.append('oracle 서버=득점자 표현 없음')
        if b[R] in text: e.append('oracle 서버 득점인데 상대 이름 등장')
    else:
        if not re.search(re.escape(b[S]) + r'( 선수)?의 서브', text): e.append('oracle 서버 소유격 없음')
        if '자신의 서브' in text: e.append("oracle 리시버 득점인데 '자신의 서브'")
    digits = re.findall(r'\d+', text)
    if n is None:
        if digits or '서브 한 방' in text: e.append('oracle 입력에 없는 타구 수')
    elif n == 1 and W == S and not digits:
        if '서브 한 방' not in text: e.append('oracle 1구 표현 없음')
    elif digits != [str(n)] or (n == 12 and not re.search(r'12구 (이상|넘게)', text)): e.append(f'oracle 타구 수 {digits}≠{n}')
    return e


for s, w, n, ph, ls, unc, pl, seed, hon in itertools.product(POS, POS, [None, *range(1, 13), 0, 13, '5'], [None, '서브 종료', '랠리 종료'],
                                                              [None, '서브', '포핸드', '백핸드'], [False, True], [{}, NAMES], ['a', 'b', 'c'], ['none', 'first']):
    inp = {'server': s, 'point_winner': w, 'rally_count': n, 'serve_or_rally': ph, 'last_shot': ls, 'players': pl}
    if unc: inp['uncertain'] = ['last_shot']
    r = V3.bridge_v3(inp, seed_key=seed, honorific=hon); cnt['total'] += 1; cnt[f'total_{hon}'] += 1
    if r != V3.bridge_v3(inp, seed_key=seed, honorific=hon): fails.append((inp, r['text'], '결정성'))
    t = r['text']; c = r['clean']; names = V3.display_names(pl, s, hon); rendered[r['template']] += 1
    fb = 'replaced_after' in r['check']; cnt['fallback'] += fb
    if r['check']['verdict'] != 'pass': fails.append((inp, t, r['check']['errors'])); continue
    cl = r['check']['claims']; cn = c.get('rally_count') if not fb else None
    if cl['server'] != s or cl['winner'] != w: fails.append((inp, t, 'S/W 불일치'))
    if not fb and cn is not None and cl['count'] != (cn, cn == 12): fails.append((inp, t, '타구 수'))
    oe = oracle(re.sub(r' 마지막 타구는 .*$', '', t), names, s, w, cn)
    if oe: fails.append((inp, t, oe))
    # v2 와 사실 일치(같은 입력, v2 이름 표기)
    r2 = V2.bridge_v2(inp, seed_key=seed)
    if 'replaced_after' not in r2['check'] and not fb:
        c2 = r2['check']['claims']; to_pos = {BR.name_of(p, pl): p for p in POS}
        if (to_pos.get(c2['server']), to_pos.get(c2['winner']), c2['count']) != (cl['server'], cl['winner'], cl['count']): fails.append((inp, t, 'v2와 사실 불일치'))
        else: cnt['same_facts_as_v2'] += 1
    for fbw in ('포핸드', '백핸드'):
        if fbw in t and (unc or ls != fbw): fails.append((inp, t, '포/백'))
    cnt['fh_bh_mentioned'] += ('포핸드' in t or '백핸드' in t)
    bad = [x for x in (*BR.FINISH_WORDS, *V3.IMPLY) if x in t]
    if bad: fails.append((inp, t, f'금지어 {bad}'))
    for d in names.values():
        k = t.count(d['base'] + ' 선수') if d['named'] else 0
        if (hon == 'none' and k) or k > 1: fails.append((inp, t, '선수 호칭'))
        if len(re.findall(re.escape(d['base']) + r'(?![A-Za-z])', t)) > 1: fails.append((inp, t, '이름 반복'))
    # 직전 문형 회피: 이 상황의 모든 후보를 직전 문형으로 줘 본다
    if not fb:
        opts = V3.BANK[(r['situation'], r['side'])]
        for prev in opts:
            r3 = V3.bridge_v3(inp, seed_key=seed, prev_template=prev, honorific=hon)
            rendered[r3['template']] += 1
            if len(opts) > 1 and r3['template'] == prev: fails.append((inp, r3['text'], '직전 문형 반복'))
            if r3['check']['verdict'] != 'pass': fails.append((inp, r3['text'], r3['check']['errors']))
            cnt['avoid_checked'] += 1
    # (10) 보류 필드가 없거나 True/None 이면 일반 경로와 동일
    for extra in ({'point_complete': True}, {'point_complete': None}, {'serve_fault': False}, {'serve_fault': True, 'serve_number': 2},
                  {'point_complete': False, 'uncertain': (inp.get('uncertain') or []) + ['point_complete']}):
        if V3.bridge_v3({**inp, **extra}, seed_key=seed, honorific=hon)['text'] != t: fails.append((inp, extra, '보류 필드가 일반 경로를 바꿈'))
    cnt['no_guess_checked'] += 5
    # (11) 명시적 보류
    for extra, reason in (({'point_complete': False}, 'point_incomplete'), ({'serve_fault': True}, 'fault_unresolved')):
        h = V3.bridge_v3({**inp, **extra}, seed_key=seed, honorific=hon)
        if h['route'] != 'hold_soft' or h['reason'] != reason: fails.append((inp, extra, '보류 경로 미작동')); continue
        if re.search(V3.SCORE_V, h['text']): fails.append((inp, h['text'], '보류 문장에 득점 동사'))
        if s != w and names[w]['base'] in h['text']: fails.append((inp, h['text'], '보류 문장에 득점자'))
        cnt['hold_soft_ok'] += 1

# hold·finish_type 경로(v1/v2 와 동일)
for inp in ({'server': None, 'point_winner': '위쪽'}, {'server': '위쪽', 'point_winner': 'x'}, {'server': '위쪽', 'point_winner': '위쪽', 'uncertain': ['point_winner']}):
    assert V3.bridge_v3(inp)['route'] == V2.bridge_v2(inp)['route'] == BR.bridge(inp)['route'] == 'hold'
cnt['hold_same_as_v1_v2'] = 3
fin = {'server': '위쪽', 'point_winner': '위쪽', 'finish_type': '서브 에이스', 'players': NAMES}
assert V3.bridge_v3(fin)['route'] == V2.bridge_v2(fin)['route'] == BR.bridge(fin)['route'] == 'qlora_v2'; cnt['qlora_v2_route_same'] = 1
# 문형 선택은 seed_key 에만 의존(시드 3개로는 일부 후보가 안 뽑힘) → 상황별 대표 입력 × 시드 200개로 모든 문형 렌더·점검
REP = {'n1': (1, '서브 종료'), 'n2s': (2, '서브 종료'), 'n2': (2, None), 'n34': (4, '랠리 종료'), 'n58': (6, '랠리 종료'), 'n911': (10, None), 'n12': (12, '랠리 종료'),
       'ps': (None, '서브 종료'), 'pr': (None, '랠리 종료'), 'none': (None, None)}
for (sit, side), opts in V3.BANK.items():
    n, ph = REP[sit]
    for k, pl, hon in itertools.product(range(200), ({}, NAMES), ('none', 'first')):
        inp = {'server': '위쪽', 'point_winner': '위쪽' if side == 'srv' else '아래쪽', 'rally_count': n, 'serve_or_rally': ph, 'players': pl}
        r = V3.bridge_v3(inp, seed_key=f'cov{k}', honorific=hon); rendered[r['template']] += 1; cnt['coverage_runs'] += 1
        if r['check']['verdict'] != 'pass' or 'replaced_after' in r['check']: fails.append((inp, r['text'], 'coverage'))
        oe = oracle(r['text'], V3.display_names(pl, '위쪽', hon), '위쪽', inp['point_winner'], n)
        if oe: fails.append((inp, r['text'], oe))
# 변이 시험: 일부러 틀린 문장을 넣어 점검(check_v3)과 판정기(oracle)가 잡는지 확인
nm = V3.display_names(NAMES, '위쪽'); c0 = {'server': '위쪽', 'point_winner': '아래쪽', 'rally_count': 6, 'serve_or_rally': '랠리 종료'}
MUT = {'득점자 바꿈': 'Kenin, 6구 랠리 끝에 자신의 서브 포인트를 지켜냅니다!', '서버 바꿈': 'De Minaur, 6구 랠리 끝에 Kenin의 서브 포인트를 가져갑니다! 그리고 De Minaur의 서브',
       '타구 수 바꿈': 'De Minaur, 7구 랠리 끝에 Kenin의 서브 포인트를 가져갑니다!', '에이스': 'De Minaur, 6구 랠리 끝에 Kenin의 서브 포인트를 가져갑니다! 에이스',
       '결정타 암시': 'De Minaur, 6구 랠리를 마무리하며 Kenin의 서브 포인트를 가져갑니다!', '아웃': 'De Minaur, 6구 랠리 끝에 Kenin의 아웃으로 서브 포인트를 가져갑니다!',
       '선수 호칭': 'De Minaur 선수, 6구 랠리 끝에 Kenin 선수의 서브 포인트를 가져갑니다!', '영문 이름+조사': 'De Minaur가 6구 랠리 끝에 Kenin의 서브 포인트를 가져갑니다!',
       '리턴 단계': 'De Minaur, 리턴 단계 6구 랠리 끝에 Kenin의 서브 포인트를 가져갑니다!', '포핸드 미검증': 'De Minaur, 6구 랠리 끝에 Kenin의 서브 포인트를 가져갑니다! 마지막 타구는 포핸드였습니다.'}
mut = {}
for k, t in MUT.items():
    ce = V3.check_v3(t, c0, nm)['errors']; oe = oracle(re.sub(r' 마지막 타구는 .*$', '', t), nm, '위쪽', '아래쪽', 6)
    mut[k] = {'check_v3': bool(ce), 'oracle': bool(oe)}
    if not ce: fails.append((c0, t, f'변이 미검출: {k}'))
res_mut = mut
# 은행 점검
allt = [t for v in V3.BANK.values() for t in v]
never = [t for t in allt if rendered[t] == 0]
static_bad = [t for t in allt if any(x in t for x in (*BR.FINISH_WORDS, *V3.IMPLY)) or re.search(r'\{[SR]\}(이|가|은|는|을|를|과|와)', t)]
res = {'counts': dict(cnt), 'fail_count': len(fails), 'fail_examples': [(json.dumps(a, ensure_ascii=False), b, str(c)) for a, b, c in fails[:15]],
       'templates_in_bank': len(allt), 'templates_never_rendered': never, 'templates_static_violation': static_bad,
       'fallback_rate': round(cnt['fallback'] / cnt['total'], 4), 'mutation_detected': res_mut}
(HERE / 'results').mkdir(exist_ok=True)
(HERE / 'results/test_bridge_v3.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps(res, ensure_ascii=False, indent=1))
assert not fails and not never and not static_bad, 'FAIL'
print('ALL PASS')
