"""점검기 일반성 시험(ZA 출력 미사용): 학습 정답 296(정상)과 그 인위 훼손본에 적용.
훼손: swap(득점·실점 선수 이름 맞바꿈, 서버 득점이면 득점자 이름을 상대 이름으로) / corrupt(득점자 이름 첫 글자 변경) /
      finish_swap(종료 용어를 다른 유형으로) / finish_drop(종료 용어 삭제) / invent(입력에 없는 타구 문장 추가)"""
import json, re, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import factcheck as FC
SWAPF = {'서브 에이스': [('서브 에이스', '서비스 위너'), ('에이스', '서비스 위너')], '서비스 위너': [('서비스 위너', '서브 에이스')], '더블폴트': [('더블폴트', '서브 에이스')],
         '위너': [('위너', '아웃')], '아웃': [('아웃', '네트 실수'), ('라인', '네트'), ('코트 밖', '네트')], '네트 실수': [('네트', '라인')]}
DROP = {'서브 에이스': ['서브 에이스', '에이스'], '서비스 위너': ['서비스 위너'], '더블폴트': ['더블폴트'], '위너': ['위너'], '아웃': ['아웃', '라인', '코트 밖'], '네트 실수': ['네트']}
tr = [json.loads(l) for l in (HERE.parent / 'data/train.jsonl').read_text().splitlines()]
res = Counter(); ex = {}
for t in tr:
    inp = t['input']; S, W, F = inp['server'], inp['point_winner'], inp['finish_type']
    R = W if W != S else next(n for n in ('메드베데프', '루드', '위쪽 선수', '아래쪽 선수') if n != S and n not in t['target'])
    if '선수' in S: R = '아래쪽 선수' if S == '위쪽 선수' else '위쪽 선수'
    players = [S, R]; txt = t['target']
    cases = {'original': txt}
    cases['swap'] = txt.replace(S, '\0').replace(R, S).replace('\0', R) if W != S else txt.replace(S, R)
    if ' ' not in W: cases['corrupt'] = txt.replace(W, '드' + W[1:])
    s = txt
    for a, b in SWAPF[F]: s = s.replace(a, b)
    cases['finish_swap'] = s
    s = txt
    for a in DROP[F]: s = s.replace(a, '')
    cases['finish_drop'] = re.sub(r'\s+', ' ', s)
    cases['invent'] = txt + ' 포핸드 다운더라인 공격이 결정적이었습니다.'
    for k, v in cases.items():
        if k != 'original' and v == txt: continue
        vd = FC.check(v, inp, players)['verdict']; res[(k, vd)] += 1
        if (k == 'original' and vd != 'pass') or (k != 'original' and vd == 'pass'): ex.setdefault(k, []).append((v, FC.check(v, inp, players)))
out = {k: {vd: res[(k, vd)] for vd in ('pass', 'uncertain', 'error')} for k in ('original', 'swap', 'corrupt', 'finish_swap', 'finish_drop', 'invent')}
(HERE / 'perturb_test.json').write_text(json.dumps({'counts': out, 'misses_or_false_alarms': {k: v[:8] for k, v in ex.items()}}, ensure_ascii=False, indent=1) + '\n')
print(json.dumps(out, ensure_ascii=False)); [print(k, len(v), v[:3]) for k, v in ex.items()]
