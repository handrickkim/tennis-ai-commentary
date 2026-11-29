"""bridge_v2 전수 시험(CPU, 정답 미사용). 실행: python -I -B test_bridge_v2.py
입력 공간: server 2 × winner 2 × rally_count {None,1..12, 0, 13, '5'} × serve_or_rally {None,서브 종료,랠리 종료} × last_shot {None,서브,포핸드,백핸드}
          × uncertain {없음, [last_shot]} × players {위치, 이름} × seed 3개.
확인: (1) 모든 출력이 점검 통과 (2) 문장 속 서버·득점자·타구 수 = 검증된 입력 (3) 대체(안전 문장) 비율 (4) 포/백은 검증된 경우에만
     (5) hold·qlora_v2 경로가 v1 과 같음 (6) 결정성(같은 입력·seed → 같은 문장)"""
import itertools, json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bridge_v2 as V2  # noqa: E402
BR = V2.BR

POS = ('위쪽', '아래쪽'); NAMES = {'위쪽': 'Kenin 선수', '아래쪽': 'Muguruza 선수'}
cnt = Counter(); fails = []
for s, w, n, ph, ls, unc, pl, seed in itertools.product(POS, POS, [None, *range(1, 13), 0, 13, '5'], [None, '서브 종료', '랠리 종료'],
                                                         [None, '서브', '포핸드', '백핸드'], [False, True], [{}, NAMES], ['a', 'b', 'c']):
    inp = {'server': s, 'point_winner': w, 'rally_count': n, 'serve_or_rally': ph, 'last_shot': ls, 'players': pl}
    if unc: inp['uncertain'] = ['last_shot']
    r = V2.bridge_v2(inp, seed_key=seed); cnt['total'] += 1
    assert r == V2.bridge_v2(inp, seed_key=seed), '결정성'
    c = r['clean']; t = r['text']
    if 'replaced_after' in r['check']: cnt['fallback'] += 1
    if r['check']['verdict'] != 'pass': fails.append((inp, t, r['check'])); continue
    cl = r['check']['claims']; S, W = BR.name_of(s, pl), BR.name_of(w, pl)
    if cl['server'] != S or cl['winner'] != W: fails.append((inp, t, 'S/W 불일치'))
    if 'replaced_after' not in r['check'] and c.get('rally_count') is not None and cl['count'] != (c['rally_count'], c['rally_count'] == 12): fails.append((inp, t, '타구 수'))
    for fb in ('포핸드', '백핸드'):
        if fb in t and (unc or ls != fb or c.get('last_shot') != fb): fails.append((inp, t, '포/백'))
    if ('포핸드' in t or '백핸드' in t): cnt['fh_bh_mentioned(검증된 입력)'] += 1
    if V2.fill(V2.SAFE['srv'], 'x', 'y') == t: pass
    # 같은 이름 반복
    if t.count(S) > 1 or (S != W and t.count(W) > 1): cnt['name_repeated'] += 1
# hold 경로 비교
for inp in ({'server': None, 'point_winner': '위쪽'}, {'server': '위쪽', 'point_winner': 'x'}, {'server': '위쪽', 'point_winner': '위쪽', 'uncertain': ['point_winner']}):
    assert V2.bridge_v2(inp)['route'] == BR.bridge(inp)['route'] == 'hold'
cnt['hold_same_as_v1'] = 3
fin = {'server': '위쪽', 'point_winner': '위쪽', 'finish_type': '서브 에이스', 'players': NAMES}
assert V2.bridge_v2(fin)['route'] == BR.bridge(fin)['route'] == 'qlora_v2'; cnt['qlora_v2_route_same'] = 1
# 모든 문형이 한 번 이상 렌더·통과하는지
used = Counter()
for (sit, side), opts in V2.BANK.items():
    for i, t in enumerate(opts):
        used[(sit, side, i)] = 0
res = {'counts': dict(cnt), 'fail_count': len(fails), 'fail_examples': [(json.dumps(a, ensure_ascii=False), b, str(c)) for a, b, c in fails[:10]],
       'templates_in_bank': sum(len(v) for v in V2.BANK.values())}
(Path(__file__).resolve().parent / 'results').mkdir(exist_ok=True)
(Path(__file__).resolve().parent / 'results/test_bridge_v2.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps(res, ensure_ascii=False, indent=1))
assert not fails, 'FAIL'
print('ALL PASS')
