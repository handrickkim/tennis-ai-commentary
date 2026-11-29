"""최종 산출 표 생성(CPU, 표준 라이브러리). 모든 입력 읽기 전용.
  intermediate/*  : scripts/analyze.py(직전 분석 사본, 출력 경로만 intermediate 로 변경) 결과 — 40쌍 최초 저장본 기준
  ../tennisvl-commentary-naturalness-review-20261128/results/templates_log.jsonl : 36문형 평가(최초 저장본)
  ../tennisvl-commentary-bridge-v2-20261128/review/human_review_templates_v2.csv : 문형 목록·예문
  ../tennisvl-commentary-bridge-v2-20261128/results/commentary_v1_v2.jsonl      : 검증 340 v2 출력(pos=배포 / name 변형) — 사용 횟수·표현 빈도
출력: ab_comparison.csv, template_review.csv, factual_error_cases.csv, intermediate/final_stats.json"""
import csv, hashlib, json, re
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; EXP = ROOT.parent; INT = ROOT / 'intermediate'
REV = EXP / 'tennisvl-commentary-naturalness-review-20261128/results'
TLOG = REV / 'templates_log.jsonl'
rd = lambda p: list(csv.DictReader(open(p, encoding='utf-8-sig')))
TPL = rd(EXP / 'tennisvl-commentary-bridge-v2-20261128/review/human_review_templates_v2.csv')
COM = [json.loads(l) for l in open(EXP / 'tennisvl-commentary-bridge-v2-20261128/results/commentary_v1_v2.jsonl')]
POS = [r for r in COM if r['variant'] == 'pos']; NAME = [r for r in COM if r['variant'] == 'name']
assert len(POS) == len(NAME) == 340

# ---- 무결성(문형) ----
L = [json.loads(l) for l in open(TLOG)]; by = defaultdict(list)
for j in L: by[j['id']].append(j)
first = {k: min(v, key=lambda j: j['version']) for k, v in by.items()}
integ_t = {'log_sha256': hashlib.sha256(TLOG.read_bytes()).hexdigest(), 'records': len(L), 'unique': len(by), 'expected': 36,
           'missing': sorted({t['template_id'] for t in TPL} - set(by)), 'multi_saved': {k: len(v) for k, v in by.items() if len(v) > 1},
           'valid': all(j['natural'] in '12345' and j['broadcast_ok'] in 'YN' for j in L),
           'first_saved_at': min(j['saved_at'] for j in L), 'last_saved_at': max(j['saved_at'] for j in L),
           'reveal_logged': (REV / 'reveal_log.jsonl').exists()}

# ---- 문형 사용 횟수(상황별로 분리 — V11·V17 은 같은 문장이지만 상황이 다름) ----
use = Counter((r['v2']['sit'], r['v2']['side'], r['v2']['tmpl']) for r in POS)
assert sum(use.values()) == 340
pairs_by_tpl = {r['v2_template']: r for r in rd(INT / 'v2_template_ratings_from_pairs.csv')}

# ---- 표현 사전(요청된 표현 + 메모에서 반복된 표현) ----
EXPR = {
 '1구 만에 … 서브 포인트를 가져갑니다': r'1구 만에 .*서브 포인트를 가져갑니다',
 '리턴 단계': r'리턴 단계',
 '짧은 n구 랠리': r'짧은 \{?n?\}?\d*구 랠리|짧은 \{n\}구',
 '랠리를 마무리하며': r'랠리를 마무리하며',
 '12구 이상 이어진 긴 공방/랠리': r'12구 이상 이어진 긴',
 'n구로 끝난/끝나고(설명문형)': r'구로 끝난|구로 끝나고|구 만에 끝나고|구 만에 끝난|포인트가 끝나고',
 '마지막에': r'마지막에',
 "목적어 생략 '…가 가져갑니다'": r', \{R이\} 가져갑니다|, [^,]+ 선수가 가져갑니다',
}
MEMO_KW = {'선수 호칭 줄이기': r"선수'? ?호칭|'[A-Za-z]+ 선수'보다|선수라는 호칭", '기계적/설명문': r'기계적|설명문|분석 보고서|분석 용어',
           '종료 원인 단정 금지 언급': r'단정하지|임의로 추가|추가하지 않', "'지켜냅니다' 선호": r"지켜냅니다'가|지켜냅니다'로", '간결하게 수정 제안': r'간결'}
rows = []
for t in TPL:
    tid = t['template_id']; sit, side = t['situation/side'].split('/'); txt = t['문형']; j = first[tid]
    n = use.get((sit, side, txt), 0); pr = pairs_by_tpl.get(txt)  # 문장 기준(V11·V17 같은 문장은 쌍 평가를 공유)
    exprs = [k for k, p in EXPR.items() if re.search(p, txt)]
    memo = j['awkward']; kws = [k for k, p in MEMO_KW.items() if re.search(p, memo)]
    nat = int(j['natural']); ok = j['broadcast_ok']
    if ok == 'N' or nat <= 2: action = '제거 또는 전면 재작성'
    elif nat == 3 or any(e in exprs for e in ('랠리를 마무리하며', '짧은 n구 랠리', '마지막에')): action = '수정'
    else: action = '유지(경미한 다듬기: 호칭·길이)'
    if n >= 20 and action != '유지(경미한 다듬기: 호칭·길이)': prio = 'P1(고빈도·문제)'
    elif n > 0 and action != '유지(경미한 다듬기: 호칭·길이)': prio = 'P2(사용됨·문제)'
    elif n == 0 and action != '유지(경미한 다듬기: 호칭·길이)': prio = 'P3(검증 340 미사용·문제)'
    else: prio = '-'
    rows.append({'template_id': tid, 'situation/side': t['situation/side'], '문형': txt, '예문': t['예문'], '자연스러움(1-5)': nat, '방송사용가능(Y/N)': ok,
                 '검증340_사용횟수(pos, 상황별)': n, '검증340_비율': round(n / 340, 3), '관찰구분': '실제 출력에 쓰임' if n else '미사용(전수 시험에서만 생성 — 관찰 성능 아님)',
                 '쌍평가_출현': pr['n_pairs'] if pr else 0, '쌍평가_v2평균자연스러움': pr['v2_mean_natural'] if pr else '',
                 '문제표현': '; '.join(exprs), '메모_지적유형': '; '.join(kws), '권고': action, '우선순위': prio, '사용자메모': memo})
with open(ROOT / 'template_review.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# ---- 문형 통계 ----
used = [r for r in rows if r['검증340_사용횟수(pos, 상황별)'] > 0]; W = sum(r['검증340_사용횟수(pos, 상황별)'] for r in used)
tst = {'n': 36, 'mean_natural_all36': round(sum(r['자연스러움(1-5)'] for r in rows) / 36, 2),
       'natural_dist_all36': dict(sorted(Counter(r['자연스러움(1-5)'] for r in rows).items())), 'broadcast_Y_all36': sum(r['방송사용가능(Y/N)'] == 'Y' for r in rows),
       'used_templates': len(used), 'mean_natural_used_unweighted': round(sum(r['자연스러움(1-5)'] for r in used) / len(used), 2),
       'mean_natural_usage_weighted(340출력)': round(sum(r['자연스러움(1-5)'] * r['검증340_사용횟수(pos, 상황별)'] for r in used) / W, 2),
       'outputs_with_broadcast_N_template': sum(r['검증340_사용횟수(pos, 상황별)'] for r in used if r['방송사용가능(Y/N)'] == 'N'),
       'outputs_with_natural_le2': sum(r['검증340_사용횟수(pos, 상황별)'] for r in used if r['자연스러움(1-5)'] <= 2),
       'outputs_with_natural_ge4': sum(r['검증340_사용횟수(pos, 상황별)'] for r in used if r['자연스러움(1-5)'] >= 4),
       'unused_templates': 36 - len(used), 'mean_natural_unused': round(sum(r['자연스러움(1-5)'] for r in rows if not r['검증340_사용횟수(pos, 상황별)']) / (36 - len(used)), 2),
       'by_situation': {}, 'action_counts': dict(Counter(r['권고'] for r in rows)), 'priority_counts': dict(Counter(r['우선순위'] for r in rows))}
for sit in dict.fromkeys(r['situation/side'].split('/')[0] for r in rows):
    rs = [r for r in rows if r['situation/side'].startswith(sit + '/')]
    tst['by_situation'][sit] = {'n': len(rs), 'mean_natural': round(sum(r['자연스러움(1-5)'] for r in rs) / len(rs), 2), 'Y': sum(r['방송사용가능(Y/N)'] == 'Y' for r in rs),
                                'outputs': sum(r['검증340_사용횟수(pos, 상황별)'] for r in rs)}
# 쌍 평가 점수 vs 단독 평가 점수(같은 문형)
both = [(r['쌍평가_v2평균자연스러움'], r['자연스러움(1-5)']) for r in rows if r['쌍평가_출현']]
tst['pair_vs_standalone'] = {'n_templates': len(both), 'pair_mean': round(sum(float(a) for a, _ in both) / len(both), 2), 'standalone_mean': round(sum(b for _, b in both) / len(both), 2),
                             'standalone_lower': sum(b < float(a) for a, b in both), 'equal': sum(b == float(a) for a, b in both)}
# 표현 빈도(검증 340 v2 출력, pos/name)
ef = {}
for k, p in EXPR.items():
    pp = p.replace(r'\{?n?\}?\d*', r'\d+').replace(r'|짧은 \{n\}구', '').replace(r', \{R이\} 가져갑니다|', '')
    ef[k] = {'templates': [r['template_id'] for r in rows if k in r['문제표현']], 'v2_outputs_340': sum(bool(re.search(pp, r['v2']['text'])) for r in NAME)}
ef["목적어 생략 '…가 가져갑니다'"]['v2_outputs_340'] = sum(bool(re.search(r', [^,]+ 선수가 가져갑니다', r['v2']['text'])) for r in NAME)
tst['expression_freq'] = ef
# '선수' 호칭 수(문장당, name 변형)
cnt = lambda v: [r[v]['text'].count('선수') for r in NAME]
tst['seonsu_per_sentence'] = {v: {'mean': round(sum(cnt(v)) / 340, 2), 'dist': dict(sorted(Counter(cnt(v)).items()))} for v in ('v1', 'v2')}
tst['memo_keyword_counts'] = dict(Counter(k for r in rows for k in r['메모_지적유형'].split('; ') if k))
# 같은 문장(동일 텍스트) 다양성: 검증 340 name 변형에서 v2 고유 문장 수
tst['distinct_texts_340'] = {v: len({r[v]['text'] for r in NAME}) for v in ('v1', 'v2')}
tst['distinct_templates_used_340'] = {'v1': len({r['v1']['tmpl'] for r in POS}), 'v2': len({r['v2']['tmpl'] for r in POS})}

# ---- ab_comparison.csv (40쌍, 최초 블라인드 저장본) ----
pl = rd(INT / 'pair_level_v1v2.csv')
with open(ROOT / 'ab_comparison.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=['basis'] + list(pl[0])); w.writeheader()
    for r in pl: w.writerow({'basis': 'version1(최초 블라인드)', **r})

# ---- factual_error_cases.csv ----
fc = rd(INT / 'fact_cases.csv')
TYPE = {  # 요청 분류 체계로 다시 표시(메모 코딩만 사용)
 '득점자 반대': '득점자 반대 예측', '서버 오류': '서브 선수/이름 매핑 오류(라벨과 충돌)', '타구 수 불일치': '타구 수 오류',
 '서브 폴트인데 서버 득점 단정': '첫 서브 폴트/더블폴트 구별 불가', '영상 종료 전 득점자 단정': '종료 장면 없는 영상에서 득점자 단정'}
sys_path = __import__('sys').path; sys_path.insert(0, str(HERE)); from memo_coding import CODING  # noqa: E402
out = []
for r in fc:
    m = CODING[r['review_id']]; t = []
    for c in r['분류'].split('; '):
        if c in TYPE: t.append(TYPE[c])
        elif c.startswith('타구 수 불일치'): t.append('타구 수 오류(암시)')
    cause = m.get('cause')
    if cause in ('out', 'net'): t.append('아웃/네트 실수로 종료' + (' — 해설 누락 명시' if m.get('cause_omitted') else ''))
    if cause == 'net_cord': t.append('네트 코드 득점 — 해설 누락 명시')
    if cause == 'ace': t.append('에이스 정보 누락' + ('(암시)' if m.get('evidence') == 'implied' else ''))
    if cause == 'smash_winner': t.append('기타 종료 원인(스매시) 누락')
    obs = {'visual_detail': '영상 관찰 기록(장면 서술)', 'direct': '영상 판단(결과만 기록)', 'implied': '표현 제안 속 암시', 'opinion_only': '문장 평가만(사실 판단 없음)'}[m['evidence']]
    layer = ('경기 판단(VLM) 오류' if r['원인구분'].startswith('VLM') else '라벨-관찰 충돌(판정 보류)' if r['원인구분'].startswith('사용자 영상') else
             '확정 불가 상황의 단정(입력에 불확실성 필드 없음)' if r['원인구분'].startswith('판정 보류') else '입력 정보 부족(종료 원인 필드 없음)' if r['원인구분'].startswith('입력') else
             '-' if r['원인구분'] == '사실 판단 없음' else '오류 없음')
    wording = [f"{KEYV}:{p}" for s, p, _ in m.get('wording', []) for KEYV in [json.loads((EXP / 'tennisvl-commentary-bridge-v2-20261128/private/blind_key.json').read_text())[r['review_id']][s]]
               if p in ('랠리를 마무리하며', '리턴 단계에서 끝난')]
    out.append({'review_id': r['review_id'], 'clip_id': r['clip_id'], '관찰유형': obs, '오류유형(메모 기반)': '; '.join(t) or '-', '사용자_득점자판정': r['사용자_득점자판정'],
                '오류층위': layer, '문장표현이_더한_오해(v2)': '; '.join(wording), '사용자↔원본정답_충돌': r['사용자↔원본정답_불일치'],
                'VLM예측': r['VLM예측(서버/득점/타구/국면)'], '원본정답': r['원본정답(서버/득점/타구/국면)'], '7건보정가정': r['7건보정가정_득점자'],
                '해설=VLM예측': r['해설=VLM예측(v1·v2)'], 'v1': r['v1'], 'v2': r['v2'], '메모근거': r['메모근거'], 'commentary_en(참고·같은 데이터셋)': r['commentary_en(참고)']})
with open(ROOT / 'factual_error_cases.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
tc = Counter(x for o in out for x in o['오류유형(메모 기반)'].split('; ') if x != '-')
res = {'integrity_templates': integ_t, 'templates': tst, 'fact_type_counts': dict(tc), 'fact_layer_counts': dict(Counter(o['오류층위'] for o in out)),
       'fact_obs_counts': dict(Counter(o['관찰유형'] for o in out))}
(INT / 'final_stats.json').write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False, indent=1))
for r in rows: print(r['template_id'], r['자연스러움(1-5)'], r['방송사용가능(Y/N)'], r['검증340_사용횟수(pos, 상황별)'], r['쌍평가_v2평균자연스러움'], r['권고'], r['우선순위'], '|', r['문제표현'])
