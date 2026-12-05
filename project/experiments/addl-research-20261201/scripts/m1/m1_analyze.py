"""M1 평가 분석(CPU, 읽기만). 정의·판정 규칙은 multitask_1203/M1_PREREG.md(해시 고정)와 같다. 출력 있으면 거부.
usage: m1_analyze.py            → multitask_1203/results/m1_eval.{json,md} + results/compare_m1_vs_{Ae1,Ae2}_valB.*(compare_models.py 수정 없음)
       m1_analyze.py --mock <dir>  → 파이프라인 시험: M1-J = r1-epoch1, D = r1-epoch1 예측에 Tier1 규칙을 적용한 문장(결과 아님), compare_models 생략
비교 대상(같은 val-B 680):
  R0-P0 / R0-P1 : 공식 최종 B_s42_e2 JSON → bridge_v2(배포 설정) P0 / P1(타구 수 생략)
  R1-P0 / R1-P1 : A_s42_e1(r1-epoch1) JSON → bridge_v2 P0 / P1
  R2            : A_s42_e1 JSON → Tier1 규칙(compose, M1 해설 정답과 같은 규칙)
  R3            : M1 J 출력 → Tier1 규칙
  D             : M1 직접 생성(해설 프롬프트, greedy 128)
사실 판정: 진술한 사실만 정답 5항목(과 결정적 유도 kind)과 대조. 진술 안 한 사실은 오답이 아니다(정보량 지표로 따로 센다).
'판단 불가 진술'(정답으로 확인할 수 없는 테니스 묘사)은 오답으로 세지 않고 따로 센다."""
import json, re, sys, random, subprocess, collections as C
from pathlib import Path
import numpy as np
A = Path(__file__).resolve().parents[2]; X = A.parent; MT = A / 'multitask_1203'
sys.dont_write_bytecode = True
sys.path.insert(0, str(MT / 'scripts')); import mt_claims as MC  # noqa: E402
sys.path.insert(0, str(X / 'tennisvl-commentary-bridge-v2-20261128')); import bridge_v2 as V2  # noqa: E402
BR = V2.BR; NAMES = [BR.name_of(x, {}) for x in ('위쪽', '아래쪽')]
src = (MT / 'scripts/mt_prep.py').read_text(); ns = {'random': random}; exec(src[src.index('def compose'):src.index('lens = [')], ns); compose = ns['compose']
MOCK = '--mock' in sys.argv
OUTD = Path(sys.argv[sys.argv.index('--mock') + 1]) if MOCK else MT / 'results'
OJ, OM = OUTD / 'm1_eval.json', OUTD / 'm1_eval.md'
if OJ.exists() or OM.exists(): raise SystemExit('m1_eval 출력 이미 있음 — 덮어쓰지 않음')
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
EV = A / 'valB/results/eval'
F = {'A_e1': EV / 'tvl_val__r1-epoch1.jsonl', 'A_e2': EV / 'tvl_val__r1-epoch2.jsonl', 'FINAL': EV / 'tvl_val__B_s42-epoch2.jsonl',
     'M1_J': (EV / 'tvl_val__r1-epoch1.jsonl') if MOCK else (A / 'M1/valB/results/eval/tvl_val__M1_s42-epoch1.jsonl')}
J = {k: {r['id']: r for r in rd(p)} for k, p in F.items()}
ids = [r['id'] for r in rd(F['A_e1'])]; G = {i: J['A_e1'][i]['gold'] for i in ids}; MID = {i: J['A_e1'][i]['match_id'] for i in ids}
assert all(set(J[k]) == set(ids) for k in J), 'val-B 클립 집합 불일치'
if MOCK: D = {i: {'output': compose(J['A_e1'][i]['pred'] or G[i], seed=n)[0], 'reached_token_limit': False} for n, i in enumerate(ids)}
else:
    D = {r['id']: r for r in rd(A / 'M1/results/c_valB.jsonl')}; assert set(D) == set(ids)
gk = MC.gold_kind
UNSUP = r'(코스|와이드|바디|센터|슬라이스|발리|스매시|드롭|로브|크로스|다운더라인|역크로스|인사이드|강요|자책|네트|베이스라인|어프로치|패싱|톱스핀|플랫|강력|강하게|빠른|빠르게|깊은|깊게|날카로운|압박|공격적|수비적|전술|구석|각도|스핀)'
SPL = re.compile(r'(?<=[.!?。])\s+')
def rep3(t):
    w = t.split(); g = C.Counter(tuple(w[k:k + 3]) for k in range(len(w) - 2)); return bool(g) and max(g.values()) >= 4
def ok_pred(p): return isinstance(p, dict) and all(k in p for k in ('server', 'point_winner', 'shot_count'))

# ---- 사실 진술 표 만들기: 각 체계 → {clip: {fact: True/False}} (진술한 사실만) ----
def facts_from_claims(c, g):
    f = {}
    if c['server']: f['server'] = c['server'] == g['server']
    if c['point_winner']: f['point_winner'] = c['point_winner'] == g['point_winner']
    if c['shot_count'] is not None: f['shot_count'] = c['shot_count'] == g['shot_count']
    if c['last_shot']: f['last_shot'] = c['last_shot'] == g['last_shot']
    if c['kind']:
        k = gk(g)
        if k is not None: f['kind'] = c['kind'] == k   # 12구 이상 위너/실수 = 판단 불가(오답 아님)
    return f
def v2_facts(p, i, drop):
    p = p or {}
    inp = {'server': p.get('server'), 'point_winner': p.get('point_winner'), 'rally_count': None if drop else p.get('shot_count'), 'last_shot': p.get('last_shot'),
           'serve_or_rally': p.get('end_phase'), 'players': {}}
    if p.get('last_shot') in ('포핸드', '백핸드'): inp['uncertain'] = ['last_shot']
    o = V2.bridge_v2(inp, seed_key=i)
    if o['route'] == 'hold': return {}, ''
    cl = V2.read_claims(o['text'], NAMES); g = G[i]; pos = lambda nm: next((q for q in ('위쪽', '아래쪽') if BR.name_of(q, {}) == nm), None); f = {}
    if cl['server']: f['server'] = pos(cl['server']) == g['server']
    if cl['winner']: f['point_winner'] = pos(cl['winner']) == g['point_winner']
    if cl['count']:
        n, plus = cl['count']; f['shot_count'] = (g['shot_count'] >= 12) if plus else n == g['shot_count']
    if cl['phase']: f['end_phase'] = cl['phase'] == g['end_phase']
    return f, o['text']
SYS = {}
for name, key, drop in (('R0-P0', 'FINAL', False), ('R0-P1', 'FINAL', True), ('R1-P0', 'A_e1', False), ('R1-P1', 'A_e1', True)):
    SYS[name] = {i: v2_facts(J[key][i]['pred'], i, drop)[0] for i in ids}
for name, key in (('R2', 'A_e1'), ('R3', 'M1_J')):
    SYS[name] = {}
    for n, i in enumerate(ids):
        p = J[key][i]['pred']
        SYS[name][i] = facts_from_claims(MC.parse(compose(p, seed=n)[0]), G[i]) if ok_pred(p) and p.get('server') in ('위쪽', '아래쪽') and p.get('point_winner') in ('위쪽', '아래쪽') and p.get('last_shot') in ('서브', '포핸드', '백핸드') and isinstance(p.get('shot_count'), int) else {}
VR = {r['clip_id']: r for r in rd(A / 'valB/data/val.jsonl')}
NM = {i: tuple(w for nmx in (VR[i].get('server_name') or '', VR[i].get('returner_name') or '') for w in nmx.split() if len(w) > 2) for i in ids}   # 영문 이름만(한글 음역은 사람 판정)
DC = {i: MC.parse(D[i]['output'], NM[i]) for i in ids}
SYS['D'] = {i: facts_from_claims(DC[i], G[i]) for i in ids}

# ---- 지표(클립별 벡터) ----
def vec(sysf):
    st = np.array([len(sysf[i]) for i in ids], float); co = np.array([sum(sysf[i].values()) for i in ids], float)
    out = {'stated': st, 'correct': co, 'wrong': st - co, 'all_stated_correct': np.array([float(len(sysf[i]) > 0 and all(sysf[i].values())) for i in ids])}
    for f in ('server', 'point_winner', 'shot_count', 'last_shot', 'kind', 'end_phase'):
        out[f'{f}_stated'] = np.array([float(f in sysf[i]) for i in ids]); out[f'{f}_correct'] = np.array([float(sysf[i].get(f) is True) for i in ids])
    return out
VEC = {k: vec(v) for k, v in SYS.items()}
ms = sorted(set(MID.values())); cm = np.array([ms.index(MID[i]) for i in ids])
dr = np.random.default_rng(0).integers(0, len(ms), size=(4000, len(ms)))
W = np.vstack([np.ones(len(ids))[None], np.stack([np.bincount(d, minlength=len(ms)) for d in dr]).astype(float)[:, cm]])
mean = lambda v: (W @ v) / W.sum(1)
ratio = lambda a, b: (W @ a) / np.maximum(W @ b, 1e-9)
def summ(v):
    s = {'정보량: 진술 사실 수/클립': mean(v['stated']), '정확 전달 사실 수/클립': mean(v['correct']), '사실 오류 수/클립': mean(v['wrong']),
         '사실 정밀도(정답/진술)': ratio(v['correct'], v['stated']), '진술 전부 정답 클립 비율': mean(v['all_stated_correct'])}
    for f in ('server', 'point_winner', 'shot_count', 'last_shot', 'kind', 'end_phase'):
        s[f'{f} 진술률'] = mean(v[f'{f}_stated']); s[f'{f} 정확(진술 기준)'] = ratio(v[f'{f}_correct'], v[f'{f}_stated']); s[f'{f} 정확(전체 기준)'] = mean(v[f'{f}_correct'])
    return s
S = {k: summ(v) for k, v in VEC.items()}
pt = lambda x: round(float(x[0]), 4)
ci = lambda x: [round(float(q), 4) for q in np.quantile(x[1:], [0.025, 0.975])]
def diff(a, b, m): d = S[a][m] - S[b][m]; return {'diff': pt(d), 'ci95': ci(d)}
PAIRS = [('D', 'R2'), ('D', 'R3'), ('D', 'R0-P0'), ('D', 'R0-P1'), ('R3', 'R2')]
DM = ['정보량: 진술 사실 수/클립', '정확 전달 사실 수/클립', '사실 오류 수/클립', '사실 정밀도(정답/진술)', '진술 전부 정답 클립 비율',
      'server 정확(전체 기준)', 'point_winner 정확(전체 기준)', 'kind 정확(전체 기준)', 'kind 정확(진술 기준)']
diffs = {f'{a} − {b}': {m: diff(a, b, m) for m in DM} for a, b in PAIRS}

# ---- D 전용 지표 ----
def dstat(i):
    t = D[i]['output']; c = DC[i]; sents = [s for s in SPL.split(t.strip()) if s]
    own = c  # 용어 오용 = 자기 텍스트의 서버·득점자·타구 수와 모순되는 종류 용어
    mis = None
    if c['kind'] and c['server'] and c['point_winner'] and c['shot_count']:
        k = gk({'server': c['server'], 'point_winner': c['point_winner'], 'shot_count': c['shot_count']}); mis = (k is not None and k != c['kind'])
    return {'limit': bool(D[i].get('reached_token_limit')), 'repeat': rep3(t), 'n_sent': len(sents), 'sent_2_4': 2 <= len(sents) <= 4,
            'pos_word': bool(re.search(r'(위쪽|아래쪽)', t)), 'forbidden': bool(c['forbidden']) or any(BR.name_of(x, {}) not in ('위쪽 선수', '아래쪽 선수') and False for x in ()),
            'unsup_sent': sum(bool(re.search(UNSUP, s)) for s in sents), 'unsup_any': any(re.search(UNSUP, s) for s in sents),
            'no_claim': not any(c[k] for k in ('server', 'point_winner', 'shot_count', 'last_shot', 'kind')), 'misuse': mis, 'chars': len(t)}
DS = {i: dstat(i) for i in ids}
nm = len(ids)
dsum = {'길이 한도 도달률': sum(d['limit'] for d in DS.values()) / nm, '반복률(3어절 4회+)': sum(d['repeat'] for d in DS.values()) / nm,
        '문장 수 2–4 준수율': sum(d['sent_2_4'] for d in DS.values()) / nm, '위·아래 호칭 사용률': sum(d['pos_word'] for d in DS.values()) / nm,
        '금지 정보(이름·점수·통계·심리) 출현률': sum(d['forbidden'] for d in DS.values()) / nm,
        '판단 불가 진술 포함 클립 비율': sum(d['unsup_any'] for d in DS.values()) / nm, '판단 불가 진술 수/클립': sum(d['unsup_sent'] for d in DS.values()) / nm,
        '사실 추출 불가(미추출) 클립 비율': sum(d['no_claim'] for d in DS.values()) / nm,
        '용어 오용률(종류 용어 진술 중 자기 진술과 모순)': (sum(d['misuse'] is True for d in DS.values()) / max(1, sum(d['misuse'] is not None for d in DS.values()))),
        '평균 글자 수': float(np.mean([d['chars'] for d in DS.values()]))}
dsum = {k: round(v, 4) for k, v in dsum.items()}
# 자기 JSON 일치(정답 일치와 구분): D 진술 ↔ M1 J 예측
own = C.Counter()
for i in ids:
    p = J['M1_J'][i]['pred']; c = DC[i]
    if not ok_pred(p): own['J 파싱 실패'] += 1; continue
    for f in ('server', 'point_winner', 'shot_count', 'last_shot'):
        if c[f] is not None: own[f'{f}_n'] += 1; own[f'{f}_agree'] += c[f] == p.get(f)
    if c['kind']:
        k = gk({'server': p.get('server'), 'point_winner': p.get('point_winner'), 'shot_count': p.get('shot_count')}) if isinstance(p.get('shot_count'), int) else None
        if k is not None: own['kind_n'] += 1; own['kind_agree'] += c['kind'] == k
self_agree = {f: round(own[f'{f}_agree'] / own[f'{f}_n'], 4) if own[f'{f}_n'] else None for f in ('server', 'point_winner', 'shot_count', 'last_shot', 'kind')}
contradiction = round(1 - sum(own[f'{f}_agree'] for f in ('server', 'point_winner', 'shot_count', 'last_shot', 'kind')) / max(1, sum(own[f'{f}_n'] for f in ('server', 'point_winner', 'shot_count', 'last_shot', 'kind'))), 4)

# ---- J 인식: PROTOCOL §4 허용 범위(기준 = A_s42_e1, 보조 = A_s42_e2) ----
def jm(key):
    R = [J[key][i] for i in ids]; P = [r['pred'] or {} for r in R]; Gs = [G[i] for i in ids]
    acc = lambda f: sum(p.get(f) == g[f] for p, g in zip(P, Gs)) / nm
    role = lambda p, g: ('서버' if p.get('point_winner') == g['server'] else '리시버') if p.get('point_winner') in ('위쪽', '아래쪽') else None
    gr = ['서버' if g['point_winner'] == g['server'] else '리시버' for g in Gs]; pr = [role(p, g) for p, g in zip(P, Gs)]
    def f1(c): tp = sum(a == c and b == c for a, b in zip(gr, pr)); fp = sum(a != c and b == c for a, b in zip(gr, pr)); fn = sum(a == c and b != c for a, b in zip(gr, pr)); return 2 * tp / (2 * tp + fp + fn) if tp else 0
    v2 = sum(len(f) > 0 and all(f.values()) for f in (v2_facts(J[key][i]['pred'], i, False)[0] for i in ids)) / nm
    return {'winner_acc': acc('point_winner'), 'winner_mf1': (f1('서버') + f1('리시버')) / 2, 'server_acc': acc('server'), 'end_phase_acc': acc('end_phase'),
            'shot_exact': acc('shot_count'), 'parse_fail': sum(not r.get('parsed') for r in R) / nm, 'v2_all_facts': v2, 'all5': sum(p == {f: g[f] for f in p} and len(p) == 5 for p, g in zip(P, Gs)) / nm}
JM = {k: {kk: round(v, 4) for kk, v in jm(k).items()} for k in ('A_e1', 'A_e2', 'FINAL', 'M1_J')}
def tol(ref):
    r, m = JM[ref], JM['M1_J']
    t = {'득점자 Acc ≥ 기준−1.5%p': m['winner_acc'] >= r['winner_acc'] - 0.015, '서버 ≥ 0.98': m['server_acc'] >= 0.98, '종료 국면 ≥ 기준−2.0%p': m['end_phase_acc'] >= r['end_phase_acc'] - 0.02,
         '타구 수 ≥ 기준−3.0%p': m['shot_exact'] >= r['shot_exact'] - 0.03, '파싱 실패 ≤ 1%': m['parse_fail'] <= 0.01, '해설 사실 ≥ 기준−2.0%p': m['v2_all_facts'] >= r['v2_all_facts'] - 0.02}
    return {'checks': t, '비열등': all(t.values())}
TOL = {'vs A_s42_e1 (주 대조, 동일 epoch)': tol('A_e1'), 'vs A_s42_e2 (보조, 동일 step)': tol('A_e2')}
cmp = {}
if not MOCK:
    for ref, key in (('Ae1', 'A_e1'), ('Ae2', 'A_e2')):
        o = A / f'results/compare_m1_vs_{ref}_valB.json'
        if not o.exists():
            subprocess.run([sys.executable, '-I', '-B', str(A / 'scripts/compare_models.py'), f'm1_vs_{ref}_valB', ref, f'{ref}={F[key]}', f'M1={F["M1_J"]}'], check=True, capture_output=True)
        cmp[ref] = json.loads(o.read_text())['metrics']['M1'].get('vs_ref')

# ---- 사전 등록 판정 ----
d_r2 = diffs['D − R2']['진술 전부 정답 클립 비율']; d_r3k = diffs['D − R3']['kind 정확(전체 기준)']
d_r0c = diffs['D − R0-P0']['정확 전달 사실 수/클립']
wr_d = ratio(VEC['D']['wrong'], VEC['D']['stated']); wr_0 = ratio(VEC['R0-P0']['wrong'], VEC['R0-P0']['stated']); d_wr = wr_d - wr_0
noninf1, noninf2 = TOL['vs A_s42_e1 (주 대조, 동일 epoch)']['비열등'], TOL['vs A_s42_e2 (보조, 동일 step)']['비열등']
verdict = {
 'J 인식 비열등(주: A_s42_e1)': noninf1, 'J 인식 비열등(보조: A_s42_e2)': noninf2,
 'J 해석': '결론 유보(두 대조 엇갈림)' if noninf1 != noninf2 else ('두 대조 모두 비열등' if noninf1 else '두 대조 모두 비열등 아님'),
 'MT 해설 기능 추가 성공': bool(noninf1 and dsum['금지 정보(이름·점수·통계·심리) 출현률'] <= 0.01 and d_r2['ci95'][0] > -0.03),
 '직접 학습 이득(D−R3 kind 정확, CI 하한>0)': d_r3k['ci95'][0] > 0,
 '전문성 향상(R0-P0 대비)': bool(d_r0c['ci95'][0] > 0 and float(np.quantile(d_wr[1:], 0.975)) <= 0.02 and dsum['판단 불가 진술 포함 클립 비율'] <= 0.02 and dsum['금지 정보(이름·점수·통계·심리) 출현률'] <= 0.01),
 '전문성 향상 세부': {'정확 전달 사실 수 차 CI': d_r0c['ci95'], '사실 오류율 차(D−R0-P0) 점추정·CI': [pt(d_wr), ci(d_wr)], '판단 불가 진술 포함 클립 비율': dsum['판단 불가 진술 포함 클립 비율'],
                 '금지 정보 출현률': dsum['금지 정보(이름·점수·통계·심리) 출현률']},
 '주의': '용어 수 증가만으로 전문성 향상이라고 쓰지 않는다. P1 의 정밀도 향상은 정보 생략 효과다. 위너·실수 등 kind 는 5항목에서 유도한 정보이며 새 전문 지식이 아니다.'}
res = {'mock': MOCK, 'n': nm, 'n_matches': len(ms), 'files': {k: str(v) for k, v in F.items()},
       'systems_point': {k: {m: pt(x) for m, x in s.items()} for k, s in S.items()}, 'diffs': diffs, 'D_only': dsum,
       'self_json_agreement(정답 일치와 별개)': self_agree, 'D_vs_own_J_contradiction_rate': contradiction,
       'J_recognition': JM, 'J_tolerance': TOL, 'compare_models_vs_ref': cmp, 'verdict': verdict}
OUTD.mkdir(parents=True, exist_ok=True); OJ.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
md = ['# M1 평가 결과 (val-B 680' + (', **모의 시험 — 실제 결과 아님**' if MOCK else '') + ')', '', '- 정의·판정 규칙: `multitask_1203/M1_PREREG.md`(해시 고정). 탐색 결과이며 공식 선정·test-B·서비스와 무관.', '',
      '## 1. 해설 체계별 사실 지표 (점추정)', '', '| 체계 | 진술 사실/클립 | 정확/클립 | 오류/클립 | 정밀도 | 진술 전부 정답 | 서버(전체) | 득점자(전체) | 종류(전체) |', '|---|---|---|---|---|---|---|---|---|']
for k, s in res['systems_point'].items():
    md.append(f"| {k} | {s['정보량: 진술 사실 수/클립']} | {s['정확 전달 사실 수/클립']} | {s['사실 오류 수/클립']} | {s['사실 정밀도(정답/진술)']} | {s['진술 전부 정답 클립 비율']} | {s['server 정확(전체 기준)']} | {s['point_winner 정확(전체 기준)']} | {s['kind 정확(전체 기준)']} |")
md += ['', '## 2. 차이와 경기 군집 95% CI', '', '| 비교 | 지표 | 차 | CI |', '|---|---|---|---|']
for p, dd in diffs.items():
    for m, v in dd.items(): md.append(f'| {p} | {m} | {v["diff"]} | {v["ci95"]} |')
md += ['', '## 3. 직접 생성(D) 전용', '', *[f'- {k}: {v}' for k, v in dsum.items()], f'- 자기 JSON 일치(정답 일치와 별개): {self_agree}', f'- D↔자기 J 모순률: {contradiction}',
       '', '## 4. 경기 인식(J, PROMPT5)', '', '| 모델 | ' + ' | '.join(JM['A_e1']) + ' |', '|' + '---|' * (len(JM['A_e1']) + 1)]
md += [f'| {k} | ' + ' | '.join(str(v) for v in m.values()) + ' |' for k, m in JM.items()]
md += ['', f'- 허용 범위: {json.dumps(TOL, ensure_ascii=False)}', f'- compare_models(득점자 MF1·Acc 차 CI, McNemar): {json.dumps(cmp, ensure_ascii=False)[:1500]}', '', '## 5. 사전 등록 판정', '',
       *[f'- {k}: {v}' for k, v in verdict.items()]]
OM.write_text('\n'.join(md)); print('\n'.join(md))
