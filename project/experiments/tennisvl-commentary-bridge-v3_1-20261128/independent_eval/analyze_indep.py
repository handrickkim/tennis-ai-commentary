"""사전 등록 분석(평가 시작 전 고정, CPU·표준 라이브러리). 사용: python -I -B analyze_indep.py [결과폴더=results] [출력폴더=analysis]
규칙(FOLLOWUP_HUMAN_EVAL_DESIGN_v3_1.md §5 와 동일):
  - 평가자 포함 조건: consent(AI 미사용 확인) 기록 + 1단계 108/108 저장. 3명 미만이면 '결론 유보'.
  - 1단계 = 각 (평가자, 항목)의 **최초 저장본**(version 1). 영상 열람 후 1단계 수정(after_video)은 주 분석에서 제외, 민감도 분석으로만 보고.
  - 2단계 = 최신 저장본.
  - A/B → v2/v3_1 매칭은 manifest(평가자별 A_is)로 오프라인에서만 수행.
주 지표: 항목별(평가자 평균) v3_1 − v2 자연스러움 차이의 평균, 항목 단위 부트스트랩 95% CI(B=20000, seed 7).
부 지표: 중계 적합성 차이, 선호(동률 제외 부호검정·동률 비율), 사실 판단(득점자·서버·타구 수 '틀림'/'확인 불가' 비율), 오해 소지 표현 비율(McNemar), 층별 결과.
일치도: 자연스러움·중계 적합성 Krippendorff α(interval), 선호 Fleiss κ. 판정: CI 하한 > 0 이고 α(자연스러움) ≥ 0.4 → 'v3.1 이 더 자연스럽다', 아니면 '차이 확인 못함'."""
import csv, hashlib, json, math, random, sys
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'results'; OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / 'analysis'
M = json.loads((HERE / 'manifest.json').read_text()); FZ = json.loads((HERE / 'FROZEN.json').read_text())
assert hashlib.sha256((HERE / 'manifest.json').read_bytes()).hexdigest() == FZ['manifest_sha256'], 'manifest 변경됨'
ITEMS = [e['item_id'] for e in M['items']]; STR = {e['item_id']: e['stratum'] for e in M['items']}; N = len(ITEMS)
consent = {json.loads(l)['rater'] for l in open(RES / 'consent.jsonl')} if (RES / 'consent.jsonl').exists() else set()


def load(rid):
    p = RES / f'{rid}_log.jsonl'; first1, last2, edits = {}, {}, Counter()
    if not p.exists(): return first1, last2, edits
    for l in open(p):
        j = json.loads(l); assert j['manifest_sha256'] == FZ['manifest_sha256']
        if j['stage'] == 1:
            if j['version'] == 1: first1[j['item_id']] = j
            elif j['after_video']: edits['stage1_edit_after_video'] += 1
        else: last2[j['item_id']] = j
    return first1, last2, edits


def to_ver(rid, iid, j, keys):
    a = M['assignment'][rid]['A_is'][iid]; b = 'v3_1' if a == 'v2' else 'v2'; out = {}
    for k in keys: out[(a, k)] = j[f'A_{k}']; out[(b, k)] = j[f'B_{k}']
    if 'preference' in j: out['pref'] = {'A': a, 'B': b}.get(j['preference'], '동률')
    return out


def binom_p(k, n):
    if n == 0: return 1.0
    pr = [math.comb(n, i) / 2 ** n for i in range(n + 1)]; return min(1.0, sum(x for x in pr if x <= pr[k] * (1 + 1e-9)))


def boot(d, B=20000, seed=7):
    rg = random.Random(seed); n = len(d); ms = sorted(sum(d[rg.randrange(n)] for _ in range(n)) / n for _ in range(B)); return (round(ms[int(.025 * B)], 3), round(ms[int(.975 * B) - 1], 3))


def kripp_interval(units):
    """units: {unit: [값들(평가자별)]} — Krippendorff α, interval 거리."""
    vals = [v for u in units.values() if len(u) >= 2 for v in u]; n = len(vals)
    if n < 2: return None
    Do = sum(sum((a - b) ** 2 for i, a in enumerate(u) for j, b in enumerate(u) if i != j) / (len(u) - 1) for u in units.values() if len(u) >= 2) / n
    De = sum((a - b) ** 2 for i, a in enumerate(vals) for j, b in enumerate(vals) if i != j) / (n * (n - 1))
    return round(1 - Do / De, 3) if De else None


def fleiss(rows, cats):
    rows = [r for r in rows if sum(r.values()) >= 2]
    if not rows: return None
    n = sum(rows[0].values()); N_ = len(rows)
    P = [(sum(r[c] ** 2 for c in cats) - n) / (n * (n - 1)) for r in rows]; p = {c: sum(r[c] for r in rows) / (N_ * n) for c in cats}
    Pe = sum(v ** 2 for v in p.values()); return round((sum(P) / N_ - Pe) / (1 - Pe), 3) if Pe < 1 else None


raters = []; data1, data2, excl = {}, {}, {}
for rid in M['raters']:
    f1, l2, ed = load(rid)
    if rid not in consent or len(f1) < N: excl[rid] = {'consent': rid in consent, 'stage1_saved': len(f1), 'stage2_saved': len(l2)}; continue
    raters.append(rid); data1[rid] = {i: to_ver(rid, i, f1[i], ('natural', 'broadcast')) for i in ITEMS}
    data2[rid] = {i: to_ver(rid, i, l2[i], ('winner', 'server', 'count', 'misleading')) for i in l2}; excl[rid] = {'included': True, **ed}
R = {'n_raters_included': len(raters), 'raters': raters, 'rater_status': excl, 'n_items': N, 'manifest_sha256': FZ['manifest_sha256']}
if len(raters) < 3: R['verdict'] = '결론 유보 — 포함 조건을 만족한 평가자 3명 미만'
if raters:
    for m in ('natural', 'broadcast'):
        d = [sum(int(data1[r][i][('v3_1', m)]) - int(data1[r][i][('v2', m)]) for r in raters) / len(raters) for i in ITEMS]
        R[m] = {'v2_mean': round(sum(int(data1[r][i][('v2', m)]) for r in raters for i in ITEMS) / (N * len(raters)), 3),
                'v3_1_mean': round(sum(int(data1[r][i][('v3_1', m)]) for r in raters for i in ITEMS) / (N * len(raters)), 3),
                'diff_mean(v3_1-v2)': round(sum(d) / N, 3), 'boot95': boot(d),
                'alpha_interval': kripp_interval({(i, v): [int(data1[r][i][(v, m)]) for r in raters] for i in ITEMS for v in ('v2', 'v3_1')}),
                'by_stratum': {s: round(sum(x for x, i in zip(d, ITEMS) if STR[i] == s) / sum(STR[i] == s for i in ITEMS), 3) for s in sorted(set(STR.values()))}}
    pc = Counter(data1[r][i]['pref'] for r in raters for i in ITEMS)
    R['preference'] = {'v3_1': pc['v3_1'], 'v2': pc['v2'], '동률': pc['동률'], 'tie_rate': round(pc['동률'] / sum(pc.values()), 3),
                       'sign_test_p': round(binom_p(min(pc['v3_1'], pc['v2']), pc['v3_1'] + pc['v2']), 6),
                       'fleiss_kappa': fleiss([Counter(data1[r][i]['pref'] for r in raters) for i in ITEMS], ('v2', 'v3_1', '동률'))}
    F = {}
    for v in ('v2', 'v3_1'):
        rows = [data2[r][i] for r in raters for i in data2[r]]
        F[v] = {k: {x: sum(j[(v, k)] == x for j in rows) for x in ('맞음', '틀림', '확인 불가')} for k in ('winner', 'server', 'count')}
        F[v]['misleading_있음'] = sum(j[(v, 'misleading')] == '있음' for j in rows); F[v]['n_judgments'] = len(rows)
    a = [data2[r][i][('v2', 'misleading')] == '있음' for r in raters for i in data2[r]]; b = [data2[r][i][('v3_1', 'misleading')] == '있음' for r in raters for i in data2[r]]
    b10 = sum(x and not y for x, y in zip(a, b)); b01 = sum(y and not x for x, y in zip(a, b))
    F['misleading_mcnemar'] = {'v2만': b10, 'v3_1만': b01, 'p': round(binom_p(min(b10, b01), b10 + b01), 6)}
    F['note'] = '입력은 TennisVL 정답 라벨 — 사실 판단 결과는 VLM 성능이 아니라 문장 전달 정확도·라벨 정확도를 반영'
    R['factual'] = F
    if len(raters) >= 3:
        ok = R['natural']['boot95'][0] > 0 and (R['natural']['alpha_interval'] or 0) >= 0.4
        R['verdict'] = 'v3.1 이 v2 보다 더 자연스럽다(사전 등록 기준 충족)' if ok else '사전 등록 기준으로 차이를 확인하지 못함'
OUT.mkdir(exist_ok=True); (OUT / 'analysis.json').write_text(json.dumps(R, ensure_ascii=False, indent=1)); print(json.dumps(R, ensure_ascii=False, indent=1))
