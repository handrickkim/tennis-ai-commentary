"""서비스 적합성·다중 지표 모델 비교(탐색적, CPU, 읽기 전용) — 공식 선정 프로토콜(protocol/PROTOCOL.md)은 바꾸지 않는다.

usage: taskset -c 2-5 nice -n 10 python -I -B scripts/service_fit_analysis.py      # 재실행하면 새로 '완료'된 평가 결과로 전부 갱신
출력: results/service_fit/valB/ (CSV·JSON·Markdown·PNG) 와 results/compare_svcfit_valB.{json,csv}(기존 compare_models.py 출력, 새 이름)

- 완료 판정: 평가 스크립트가 마지막에 쓰는 tvl_val__summary__*.json 의 systems 에 들어 있고 예측 파일이 680줄일 때만 '완료'.
  평가 중인 예측 파일(요약 파일 없음)은 열지 않는다. 미완료 모델은 상태만 표시하고 지표는 '계산 불가'(0으로 대체하지 않음).
- 공식 지표·공식 CI: 기존 compare_models.py 를 수정 없이 호출(경기 군집 bootstrap B=4000 seed 0).
- 추가 bootstrap(해설·5항목·마지막 타구·종합점수 차이): 같은 경기 군집 방식, numpy 단일 프로세스(B=4000, seed 0). 탐색적.
- 해설 사실 일치(클립별): compare_models.py 의 judge/commentary 정의를 그대로 옮김(합계가 compare_models 값과 같은지 검사).
- test-B 는 읽지 않는다. val-B(680) 만 쓴다.
"""
import csv, json, math, subprocess, sys, collections as C
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np
A = Path(__file__).resolve().parents[1]; X = A.parent; PY = sys.executable
OUT = A / 'results/service_fit/valB'; OUT.mkdir(parents=True, exist_ok=True)
EVAL = A / 'valB/results/eval'; VAL = A / 'valB/data/val.jsonl'; FM = A / 'valB/data/frame_manifest.json'
sys.path.insert(0, str(X / 'tennisvl-commentary-bridge-v2-20261128')); import bridge_v2 as V2  # noqa: E402
BR = V2.BR; F5 = ['server', 'shot_count', 'last_shot', 'end_phase', 'point_winner']; LS = ('서브', '포핸드', '백핸드'); WR = ('서버 득점', '리시버 득점')
REF = 'A_s42_e2'; SMALL_N = 30; B = 4000

# ---------------- 등록 목록(aggregate_scale.py REG 와 동일) ----------------
RUNS = {'r1': X / 'tennisvl-qlora-20261128/runs/r1', 'aprime_s43': A / 'aprime/runs/aprime_s43'}
for e in 'BCD':
    for s in (42, 43): RUNS[f'{e}_s{s}'] = A / e / 'runs' / f'{e}_s{s}'
NTRAIN = {'A': 3113, 'B': 6442, 'C': 9539, 'D': 21236}
REG = [('A_s42_e1', 'A', 42, 'r1', 'epoch1', True), ('A_s42_e2', 'A', 42, 'r1', 'epoch2', True),
       ('A_s43_e1', 'A', 43, 'aprime_s43', 'epoch1', True), ('A_s43_e2', 'A', 43, 'aprime_s43', 'epoch2', True)]
for s in (42, 43):
    REG += [(f'B_s{s}_e1', 'B', s, f'B_s{s}', 'epoch1', True), (f'B_s{s}_e2', 'B', s, f'B_s{s}', 'epoch2', True), (f'B_s{s}_@1558', 'B', s, f'B_s{s}', 'step1558', False),
            (f'D_s{s}_e1', 'D', s, f'D_s{s}', 'epoch1', True)] + [(f'D_s{s}_@{k}', 'D', s, f'D_s{s}', f'step{k}', False) for k in (1558, 1611, 3222, 4770)]
REG += [('C_s42_e1', 'C', 42, 'C_s42', 'epoch1', True), ('C_s42_e2', 'C', 42, 'C_s42', 'epoch2', True)] + [(f'C_s42_@{k}', 'C', 42, 'C_s42', f'step{k}', False) for k in (1558, 3222)]
REQUIRED = {'A_s42_e1', 'A_s42_e2', 'A_s43_e1', 'A_s43_e2', 'B_s42_e1', 'B_s42_e2', 'B_s43_e1', 'B_s43_e2', 'D_s42_e1', 'D_s43_e1'}   # C 는 선택 실험

summaries = {}
for f in sorted(EVAL.glob('tvl_val__summary__*.json')):
    m = json.loads(f.read_text())['meta']
    for s in m['systems']: summaries[s] = {'eval_n': m['n'], 'infer_s_per_clip': round(m['seconds'] / m['n'] / len(m['systems']), 2), 'eval_peak_GiB': m['peak_reserved_gib'], 'eval_at': m.get('at'), 'shared_with': len(m['systems'])}

def status(tag, ck):
    pf = EVAL / f'tvl_val__{tag}-{ck}.jsonl'; s = summaries.get(f'{tag}/{ck}')
    if s and pf.exists() and sum(1 for _ in open(pf)) == 680: return '완료', pf
    rep = RUNS[tag] / 'training_report.json' if tag in RUNS else None
    if rep and rep.exists():
        st = json.loads(rep.read_text()).get('status')
        if st == 'success': return ('평가 진행 중' if pf.exists() else '평가 대기'), None   # 진행 중 파일은 열지 않음
        return f'학습 {st}', None
    if tag in RUNS and RUNS[tag].exists(): return '학습 중', None
    return '미실행', None

def train_info(tag):
    rep = RUNS[tag] / 'training_report.json'
    if not rep.exists(): return {}
    R = json.loads(rep.read_text()); pk = (R.get('training_peak_gpu') or {}).get('peak_reserved_bytes')
    return {'train_seconds': R.get('training_seconds'), 'train_peak_GiB': round(pk / 2 ** 30, 2) if pk else None}

rows = []; have = {}
for name, exp, seed, tag, ck, cand in REG:
    st, pf = status(tag, ck)
    r = {'model': name, 'exp': exp, 'seed': seed, 'checkpoint': ck, 'candidate': cand, 'status': st, 'train_n': NTRAIN[exp]}
    r.update(train_info(tag)) if tag in RUNS else None
    if pf: have[name] = pf; r.update(summaries[f'{tag}/{ck}'])
    rows.append(r)
R = {r['model']: r for r in rows}
if REF not in have: raise SystemExit('기준 모델 결과 없음')

# ---------------- 공식 지표: compare_models.py 그대로 ----------------
p = subprocess.run([PY, '-I', '-B', str(A / 'scripts/compare_models.py'), 'svcfit_valB', REF, *[f'{k}={v}' for k, v in have.items()]], capture_output=True, text=True)
if p.returncode: raise SystemExit(p.stderr[-2000:])
M = json.loads((A / 'results/compare_svcfit_valB.json').read_text())['metrics']

# ---------------- 클립별 데이터 ----------------
rd = lambda f: [json.loads(l) for l in open(f) if l.strip()]
meta = {d['clip_id']: d for d in rd(VAL)}; fm = json.loads(FM.read_text())['clips']
D = {k: {x['id']: x for x in rd(v)} for k, v in have.items()}
ids = sorted(D[REF]); G = {i: D[REF][i]['gold'] for i in ids}; MID = {i: D[REF][i]['match_id'] for i in ids}
assert all(set(D[k]) == set(ids) for k in D) and set(ids) <= set(meta)
P = lambda k, i: (D[k][i]['pred'] or {})
role = lambda g, w: None if w is None else ('서버 득점' if w == g['server'] else '리시버 득점')

def judge(cl, g):   # = compare_models.judge (= compare_v1_v2.judge), 위치 표기
    pos = lambda nm: next((q for q in ('위쪽', '아래쪽') if BR.name_of(q, {}) == nm), None)
    J = {'server_ok': (pos(cl['server']) == g['server']) if cl['server'] else None, 'winner_ok': (pos(cl['winner']) == g['point_winner']) if cl['winner'] else None}
    if cl['count']:
        n, plus = cl['count']; gs = g['shot_count']; J['count_diff'] = 0 if (plus and gs >= 12) else abs(n - gs)
    else: J['count_diff'] = None
    J['phase_ok'] = (cl['phase'] == g['end_phase']) if cl['phase'] else None
    crit = J['server_ok'] is False or J['winner_ok'] is False; major = J['count_diff'] is not None and J['count_diff'] >= 2
    minor = J['count_diff'] == 1 or J['phase_ok'] is False
    return 'critical' if crit else 'major' if major else 'minor' if minor else 'none'

def comm_ok(k, i):   # = compare_models.commentary 의 클립 단위 판정('none' 만 정답, hold 는 오답 처리 = 분모 전체)
    q = P(k, i); inp = {'server': q.get('server'), 'point_winner': q.get('point_winner'), 'rally_count': q.get('shot_count'), 'last_shot': q.get('last_shot'),
                        'serve_or_rally': q.get('end_phase'), 'players': {}}
    if q.get('last_shot') in ('포핸드', '백핸드'): inp['uncertain'] = ['last_shot']
    o = V2.bridge_v2(inp, seed_key=i)
    if o['route'] == 'hold': return False
    return judge(V2.read_claims(o['text'], [BR.name_of(x, {}) for x in ('위쪽', '아래쪽')]), G[i]) == 'none'

V = {}   # 모델별 클립 벡터
for k in have:
    sc = [P(k, i).get('shot_count') for i in ids]
    V[k] = {'wg': np.array([role(G[i], G[i]['point_winner']) for i in ids], dtype=object), 'wp': np.array([role(G[i], P(k, i).get('point_winner')) for i in ids], dtype=object),
            'lg': np.array([G[i]['last_shot'] for i in ids], dtype=object), 'lp': np.array([P(k, i).get('last_shot') for i in ids], dtype=object),
            'all5': np.array([all(P(k, i).get(f) == G[i][f] for f in F5) for i in ids], float), 'comm': np.array([comm_ok(k, i) for i in ids], float),
            'shot': np.array([(s if isinstance(s, int) else 0) == G[i]['shot_count'] for s, i in zip(sc, ids)], float),
            'end': np.array([P(k, i).get('end_phase') == G[i]['end_phase'] for i in ids], float), 'srv': np.array([P(k, i).get('server') == G[i]['server'] for i in ids], float)}
    assert abs(V[k]['comm'].mean() - M[k]['commentary_v2']['all_stated_facts_correct']) < 1e-3, f'해설 판정 불일치 {k}'
    assert abs(V[k]['all5'].mean() - M[k]['all_5_fields']) < 1e-3

# ---------------- 가중 지표(bootstrap 공용) ----------------
def f1w(W, g, p, cls):
    out = []
    for c in cls:
        tp = W @ ((g == c) & (p == c)).astype(float); fp = W @ ((g != c) & (p == c)).astype(float); fn = W @ ((g == c) & (p != c)).astype(float)
        den = 2 * tp + fp + fn; out.append(np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0))
    return sum(out) / len(cls)

def metrics_w(k, W):
    v = V[k]; n = W.sum(axis=-1)
    return {'winner_macro_f1': f1w(W, v['wg'], v['wp'], WR), 'winner_acc': W @ (v['wg'] == v['wp']).astype(float) / n, 'commentary_all_facts': W @ v['comm'] / n,
            'all_5_fields': W @ v['all5'] / n, 'last_shot_macro_f1': f1w(W, v['lg'], v['lp'], LS), 'shot_exact': W @ v['shot'] / n, 'end_phase_acc': W @ v['end'] / n}

SCORE_KEYS = ['commentary_all_facts', 'winner_macro_f1', 'all_5_fields', 'last_shot_macro_f1', 'shot_exact', 'end_phase_acc']
WEIGHTS = {'서비스(기본)': [25, 25, 20, 15, 10, 5], '동일 가중': [1, 1, 1, 1, 1, 1], '득점자 중심': [15, 50, 15, 10, 5, 5]}
for j, key in enumerate(SCORE_KEYS):   # 지표 하나 빼기(나머지 비율 유지)
    w = list(WEIGHTS['서비스(기본)']); w[j] = 0; WEIGHTS[f'기본−{key}'] = w
score = lambda m, w: (100 * sum(wi * m[k] for wi, k in zip(w, SCORE_KEYS)) / sum(w)) if all(m.get(k) is not None for k in SCORE_KEYS) else None

ms = sorted(set(MID.values())); mi = {m_: j for j, m_ in enumerate(ms)}; cm = np.array([mi[MID[i]] for i in ids])
rng = np.random.default_rng(0); draws = rng.integers(0, len(ms), size=(B, len(ms)))
Wb = np.stack([np.bincount(d, minlength=len(ms)) for d in draws]).astype(float)[:, cm]   # (B, 680) 클립 가중(경기 반복 횟수)
ones = np.ones(len(ids))
PT = {k: {kk: float(vv) for kk, vv in metrics_w(k, ones).items()} for k in have}
BS = {k: metrics_w(k, Wb) for k in have}
for k in have:
    for kk in ('winner_macro_f1', 'last_shot_macro_f1', 'winner_acc', 'end_phase_acc', 'shot_exact'):
        assert abs(PT[k][kk] - M[k][kk]) < 1e-3, (k, kk)
    BS[k]['service_score'] = score(BS[k], WEIGHTS['서비스(기본)']); PT[k]['service_score'] = score(PT[k], WEIGHTS['서비스(기본)'])

cands = [r['model'] for r in rows if r['candidate'] and r['model'] in have]; others = [k for k in have if k != REF]
m_cmp = max(1, len([k for k in cands if k != REF]))   # 다중 비교 수(선정 후보 중 기준 제외)
qs = lambda v, a: [round(float(np.quantile(v, a / 2)), 4), round(float(np.quantile(v, 1 - a / 2)), 4)]
BOOT = {}
for k in others:
    BOOT[k] = {}
    for kk in ['winner_macro_f1', 'winner_acc', 'commentary_all_facts', 'all_5_fields', 'last_shot_macro_f1', 'shot_exact', 'end_phase_acc', 'service_score']:
        d = BS[k][kk] - BS[REF][kk]
        BOOT[k][kk] = {'diff': round(PT[k][kk] - PT[REF][kk], 4), 'ci95': qs(d, 0.05), f'ci_bonf(m={m_cmp})': qs(d, 0.05 / m_cmp), 'p_le0': round(float((d <= 0).mean()), 4)}
# 순위 안정성: bootstrap 에서 후보별 1위 비율(서비스 점수, 득점자 MF1)
top1 = {}
for kk in ('service_score', 'winner_macro_f1'):
    S_ = np.stack([BS[k][kk] for k in cands]); w_ = np.bincount(S_.argmax(0), minlength=len(cands)) / B
    top1[kk] = {k: round(float(x), 3) for k, x in zip(cands, w_)}

# ---------------- 표 1: 다중 지표 ----------------
def g3(x): return x if x is not None else '계산 불가'
web = A.parent.parent / 'inference-web-20261201/logs/qwen_integration_result.json'
WEB = {}
if web.exists():
    wj = json.loads(web.read_text()); st_ = [x['inference_seconds'] for x in wj['results'] if x.get('inference_seconds')]
    WEB = {'adapter': wj['adapter'].split('runs/')[-1], 'mean_infer_s': round(sum(st_) / len(st_), 2), 'n': len(st_), 'peak_GiB': 4.09, 'load_s': 4.31, 'parity': '3/3 일치'}
table = []
for r in rows:
    k = r['model']; m = M.get(k); t = dict(r)
    if m:
        lsd = m['last_shot_pred_dist']; gb = m['last_shot_gold_dist'].get('백핸드', 0); pb = lsd.get('백핸드', 0)
        t.update({'winner_acc': m['winner_acc'], 'winner_macro_f1': m['winner_macro_f1'], 'server_win_P': m['server_win_PRF'][0], 'server_win_R': m['server_win_PRF'][1], 'server_win_F1': m['server_win_PRF'][2],
                  'receiver_win_P': m['receiver_win_PRF'][0], 'receiver_win_R': m['receiver_win_PRF'][1], 'receiver_win_F1': m['receiver_win_PRF'][2],
                  'pred_server_win_rate': m['pred_server_win_rate'], 'server_win_bias': round(m['pred_server_win_rate'] - m['gold_server_win_rate'], 4), 'top_winner_bias': round(sum(P(k, i).get('point_winner') == '위쪽' for i in ids) / len(ids) - sum(G[i]['point_winner'] == '위쪽' for i in ids) / len(ids), 4),
                  'last_shot_macro_f1': m['last_shot_macro_f1'], 'backhand_P': m['last_shot_PRF']['백핸드'][0], 'backhand_R': m['last_shot_PRF']['백핸드'][1], 'backhand_F1': m['last_shot_PRF']['백핸드'][2],
                  'backhand_pred_n': pb, 'backhand_gold_n': gb, 'backhand_pred_ratio': round(pb / gb, 3) if gb else None,
                  'backhand_flag': '붕괴(<5%)' if pb < 0.05 * gb else ('과다(>150%)' if pb > 1.5 * gb else '-'),
                  'shot_exact': m['shot_exact'], 'shot_within1': m['shot_within1'], 'server_acc': m['server_acc'], 'end_phase_acc': m['end_phase_acc'],
                  'all_5_fields': m['all_5_fields'], 'commentary_all_facts': m['commentary_v2']['all_stated_facts_correct'], 'parse_failure_rate': m['parse_failure_rate'],
                  'service_score': round(PT[k]['service_score'], 2)})
        if k == REF and WEB: t['web_infer'] = f"실측 {WEB['mean_infer_s']}s/클립·{WEB['peak_GiB']}GiB·평가코드와 {WEB['parity']}"
    table.append(t)
T = {t['model']: t for t in table}
COLS = ['model', 'status', 'candidate', 'winner_acc', 'winner_macro_f1', 'server_win_P', 'server_win_R', 'server_win_F1', 'receiver_win_P', 'receiver_win_R', 'receiver_win_F1',
        'pred_server_win_rate', 'server_win_bias', 'top_winner_bias', 'last_shot_macro_f1', 'backhand_P', 'backhand_R', 'backhand_F1', 'backhand_pred_n', 'backhand_gold_n', 'backhand_pred_ratio', 'backhand_flag',
        'shot_exact', 'shot_within1', 'server_acc', 'end_phase_acc', 'all_5_fields', 'commentary_all_facts', 'parse_failure_rate', 'service_score',
        'infer_s_per_clip', 'eval_peak_GiB', 'train_peak_GiB', 'train_seconds', 'web_infer']
def wcsv(name, cols, rs):
    with open(OUT / name, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(cols); [w.writerow([g3(r.get(c)) if r.get('status', '완료') == '완료' or c in ('model', 'status', 'candidate') else (r.get(c) if r.get(c) is not None else '계산 불가') for c in cols]) for r in rs]
wcsv('multi_metric.csv', COLS, table)

# ---------------- 점수·민감도 ----------------
SC = []
for k in [r['model'] for r in rows]:
    e = {'model': k, 'status': R[k]['status'], 'candidate': R[k]['candidate']}
    for wn, w in WEIGHTS.items(): e[wn] = round(score(PT[k], w), 2) if k in PT else None
    SC.append(e)
def ranks(wn, pool):
    v = sorted([(e[wn], e['model']) for e in SC if e['model'] in pool and e[wn] is not None], reverse=True); return {m_: j + 1 for j, (_, m_) in enumerate(v)}
RK = {wn: ranks(wn, cands) for wn in WEIGHTS}
def kendall(r1, r2):
    ks = list(r1); c = d = 0
    for a_ in range(len(ks)):
        for b_ in range(a_ + 1, len(ks)):
            s = (r1[ks[a_]] - r1[ks[b_]]) * (r2[ks[a_]] - r2[ks[b_]]); c += s > 0; d += s < 0
    return round((c - d) / (c + d), 3) if c + d else None
SENS = {wn: {'top1': min(RK[wn], key=RK[wn].get) if RK[wn] else None, 'kendall_tau_vs_base': kendall(RK['서비스(기본)'], RK[wn])} for wn in WEIGHTS}
wcsv('service_score.csv', ['model', 'status', 'candidate'] + list(WEIGHTS), SC)

# 지표 간 중복: 모델 수준 Spearman(완료 후보), 클립 수준 상관(기준 모델)
def spear(a_, b_):
    ra = np.argsort(np.argsort(a_)); rb = np.argsort(np.argsort(b_)); return round(float(np.corrcoef(ra, rb)[0, 1]), 3) if len(a_) > 2 else None
CORR_M = {f'{x}~{y}': spear([PT[k][x] for k in cands], [PT[k][y] for k in cands]) for j, x in enumerate(SCORE_KEYS) for y in SCORE_KEYS[j + 1:]}
vr = V[REF]; clip = {'winner': (vr['wg'] == vr['wp']).astype(float), 'commentary': vr['comm'], 'all5': vr['all5'], 'last_shot': (vr['lg'] == vr['lp']).astype(float), 'shot': vr['shot'], 'end': vr['end']}
CORR_C = {f'{x}~{y}': round(float(np.corrcoef(clip[x], clip[y])[0, 1]), 3) for j, x in enumerate(clip) for y in list(clip)[j + 1:]}
COND = {'P(득점자 정답 | 해설 정답)': round(float(clip['winner'][clip['commentary'] == 1].mean()), 3), 'P(해설 정답 | 득점자 오답)': round(float(clip['commentary'][clip['winner'] == 0].mean()), 3)}

# ---------------- Pareto ----------------
PK = ['winner_macro_f1', 'commentary_all_facts', 'all_5_fields', 'last_shot_macro_f1']
def pareto(pool):
    front = []
    for a_ in pool:
        dom = [b_ for b_ in pool if b_ != a_ and all(PT[b_][k] >= PT[a_][k] for k in PK) and any(PT[b_][k] > PT[a_][k] for k in PK)]
        front.append({'model': a_, 'pareto': not dom, 'dominated_by': dom})
    return front
PAR = pareto(cands); PAR_ALL = pareto(list(have))
TRADE = []   # 득점자 MF1 은 높은데 다른 지표가 낮은 쌍(후보 간)
for a_ in cands:
    for b_ in cands:
        if PT[a_]['winner_macro_f1'] > PT[b_]['winner_macro_f1']:
            worse = [k for k in PK[1:] + ['shot_exact', 'end_phase_acc'] if PT[a_][k] < PT[b_][k]]
            if worse: TRADE.append({'higher_winner': a_, 'vs': b_, 'winner_mf1_gain': round(PT[a_]['winner_macro_f1'] - PT[b_]['winner_macro_f1'], 4), 'lower_on': {k: round(PT[a_][k] - PT[b_][k], 4) for k in worse}})

# ---------------- seed 안정성 ----------------
SEED = []
for exp in 'ABCD':
    for ck in ('epoch1', 'epoch2'):
        nm = [f'{exp}_s{s}_e{ck[-1]}' for s in (42, 43)]
        if nm[0] not in R and nm[1] not in R: continue
        done = [k for k in nm if k in have]
        e = {'group': f'{exp} {ck}', 'seeds_done': '/'.join(k.split('_')[1] for k in done) or '-', 'status': '비교 가능' if len(done) == 2 else f'미완료({", ".join(R[k]["status"] if k in R else "등록 없음" for k in nm if k not in have)})'}
        for kk in ['winner_macro_f1', 'winner_acc', 'commentary_all_facts', 'all_5_fields', 'last_shot_macro_f1']:
            v = [PT[k][kk] for k in done]
            e[kk] = {'values': [round(x, 4) for x in v], 'mean': round(sum(v) / len(v), 4), 'min': round(min(v), 4), 'max': round(max(v), 4), 'range': round(max(v) - min(v), 4)} if len(v) == 2 else ('계산 불가' if not v else {'values': [round(v[0], 4)], 'range': '계산 불가(seed 1개)'})
        e['last_shot_pred_dist'] = {k: M[k]['last_shot_pred_dist'] for k in done}; e['backhand_flag'] = {k: T[k]['backhand_flag'] for k in done}
        e['server_win_bias'] = {k: T[k]['server_win_bias'] for k in done}; e['top_winner_bias'] = {k: T[k]['top_winner_bias'] for k in done}; SEED.append(e)

# ---------------- 상황별 ----------------
def dur(i):
    c = fm.get(i); return c['source_frames'] / c['source_fps'] if c and c.get('source_fps') else None
COURT = {'Australian_Open': '하드', 'US_Open': '하드', 'Roland_Garros': '클레이', 'Wimbledon': '잔디'}
def bins(x, edges, labels):
    if x is None: return '알 수 없음'
    for e_, l_ in zip(edges, labels):
        if x < e_: return l_
    return labels[-1]
GROUPS = {
    '코트 종류': lambda i: COURT.get(i.split('-')[2], '기타'), '대회': lambda i: i.split('-')[2], '경기': lambda i: MID[i], '성별(경기 ID)': lambda i: {'W': '여자', 'M': '남자'}.get(i.split('-')[1], '?'),
    '랠리 길이(정답 타구 수)': lambda i: bins(G[i]['shot_count'], [3, 5, 9, 1e9], ['1–2구', '3–4구', '5–8구', '9구 이상']),
    '득점 역할(정답)': lambda i: role(G[i], G[i]['point_winner']), '서버 위치(정답)': lambda i: f"서버 {G[i]['server']}", '득점자 위치(정답)': lambda i: f"득점자 {G[i]['point_winner']}",
    '마지막 타구(정답)': lambda i: G[i]['last_shot'], '영상 길이': lambda i: bins(dur(i), [6, 10, 15, 1e9], ['6초 미만', '6–10초', '10–15초', '15초 이상'])}
SIT = []
show = [k for k in cands]
for gname, fn in GROUPS.items():
    lab = np.array([fn(i) for i in ids], dtype=object)
    for gv in sorted(set(lab), key=str):
        msk = (lab == gv).astype(float); n = int(msk.sum())
        for k in show:
            mw = metrics_w(k, msk); single = len(set(V[k]['wg'][msk == 1])) < 2
            SIT.append({'group_type': gname, 'group': gv, 'n': n, 'n_matches': len({MID[i] for i, x in zip(ids, msk) if x}), 'reliability': '탐색적(n<30)' if n < SMALL_N else '-', 'model': k,
                        'winner_acc': round(float(mw['winner_acc']), 4), 'winner_macro_f1': '계산 불가(정답 클래스 1개)' if single else round(float(mw['winner_macro_f1']), 4),
                        'pred_server_win_rate': round(float(msk @ (V[k]['wp'] == '서버 득점').astype(float) / n), 4),
                        'last_shot_acc': round(float(msk @ (V[k]['lg'] == V[k]['lp']).astype(float) / n), 4), 'all_5_fields': round(float(mw['all_5_fields']), 4),
                        'commentary_all_facts': round(float(mw['commentary_all_facts']), 4), 'shot_exact': round(float(mw['shot_exact']), 4)})
SIT.append({'group_type': '선수 주 사용 손', 'group': '계산 불가', 'n': None, 'reliability': 'val-B 데이터·메타데이터에 사용 손 정보 없음(외부 지식으로 추정하지 않음)'})
SC_COLS = ['group_type', 'group', 'n', 'n_matches', 'reliability', 'model', 'winner_acc', 'winner_macro_f1', 'pred_server_win_rate', 'last_shot_acc', 'all_5_fields', 'commentary_all_facts', 'shot_exact']
with open(OUT / 'situational.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(SC_COLS); [w.writerow([g3(s.get(c)) for c in SC_COLS]) for s in SIT]

# ---------------- 공식 프로토콜 판정(PROTOCOL.md §4 그대로) ----------------
ref = M[REF]; thr = max(0.01, abs(M['A_s43_e2']['winner_macro_f1'] - ref['winner_macro_f1'])) if 'A_s43_e2' in M else None
OFF = []
for k in cands:
    m = M[k]; tol = {'득점자 Acc ≥ 기준−1.5%p': m['winner_acc'] >= ref['winner_acc'] - 0.015, '서버 식별 ≥ 0.98': m['server_acc'] >= 0.98,
                     '종료 국면 ≥ 기준−2.0%p': m['end_phase_acc'] >= ref['end_phase_acc'] - 0.02, '타구 수 정확 ≥ 기준−3.0%p': m['shot_exact'] >= ref['shot_exact'] - 0.03,
                     '파싱 실패 ≤ 1%': m['parse_failure_rate'] <= 0.01, '해설 사실 ≥ 기준−2.0%p': m['commentary_v2']['all_stated_facts_correct'] >= ref['commentary_v2']['all_stated_facts_correct'] - 0.02}
    vr_ = m.get('vs_ref') or {}; diff = round(m['winner_macro_f1'] - ref['winner_macro_f1'], 4)
    imp = k != REF and thr is not None and diff > thr and (vr_.get('macro_f1_diff_ci95') or [0])[0] > 0 and all(tol.values())
    OFF.append({'model': k, 'winner_macro_f1': m['winner_macro_f1'], 'diff_vs_ref': diff, 'threshold': thr, 'ci95(compare_models)': vr_.get('macro_f1_diff_ci95'), 'mcnemar_p': vr_.get('mcnemar_p'),
                'tolerance_pass': all(tol.values()), 'tolerance_fail': [x for x, ok in tol.items() if not ok], 'official_improvement': imp})
imp = [o for o in OFF if o['official_improvement']]
def tiekey(k):
    m = M[k]; st = int(R[k]['checkpoint'][5:]) * NTRAIN[R[k]['exp']]
    return (m['receiver_win_PRF'][1], m['last_shot_macro_f1'], m['commentary_v2']['all_stated_facts_correct'], -st)
if imp:
    best = max(o['winner_macro_f1'] for o in imp); tie = [o['model'] for o in imp if best - o['winner_macro_f1'] <= 0.005]
    official = max(tie, key=tiekey); why = f'개선 조건 충족 {len(imp)}개 중 Macro-F1 최고' + (f'(동점 {len(tie)}개 → 동점 규칙)' if len(tie) > 1 else '')
else: official, why = REF, '개선 조건 충족 후보 없음 → 기준 모델(r1 epoch2) 유지("차이 불명확")'
missing_req = sorted(x for x in REQUIRED if x not in have)
final = not missing_req
svc_top = SENS['서비스(기본)']['top1']

# ---------------- 그림 ----------------
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib import font_manager
for fp in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc']: font_manager.fontManager.addfont(fp)
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.family': 'Noto Sans CJK KR', 'axes.unicode_minus': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
                     'axes.edgecolor': '#b5b4ae', 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})
COL = {'A': '#2a78d6', 'B': '#eb6834', 'C': '#1baf7a', 'D': '#6250d6'}; MK = {42: 'o', 43: 's'}
note = f'val-B 680 · 평가 완료 {len(have)}개(후보 {len(cands)}) · 미완료 {len(rows) - len(have)}개(표시 안 함) · 탐색적 분석, 공식 선정 기준 아님'
def save(fig, name): fig.text(0.01, -0.45 / fig.get_figheight(), note, fontsize=8, color=MUTED); fig.savefig(OUT / name, dpi=200, bbox_inches='tight'); plt.close(fig)
def lgd(ax):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker='o', ls='', color=COL[e], label=f'{e} ({NTRAIN[e]:,}개)') for e in 'ABCD' if any(R[k]['exp'] == e for k in have)]
    h += [Line2D([], [], marker=MK[s], ls='', color=MUTED, mfc='none', label=f'seed {s}') for s in (42, 43)]; ax.legend(handles=h, frameon=False, fontsize=8.5, loc='lower right')
# 1 득점자 MF1 vs 해설
fig, ax = plt.subplots(figsize=(7.4, 5.4)); pf = {x['model'] for x in PAR if x['pareto']}
for k in have:
    r = R[k]; x, y = PT[k]['winner_macro_f1'], PT[k]['commentary_all_facts']; c = COL[r['exp']]
    ax.scatter(x, y, s=70 if r['candidate'] else 30, marker=MK[r['seed']], facecolor=c if r['candidate'] else 'white', edgecolor=c, linewidth=1.6, zorder=3)
    if k in pf: ax.scatter(x, y, s=210, facecolor='none', edgecolor=INK, linewidth=1.0, zorder=2)
    ax.annotate(k.replace('_s', ' s').replace('_', ' '), (x, y), xytext=(6, 4), textcoords='offset points', fontsize=8, color=INK)
fr = sorted([(PT[k]['winner_macro_f1'], PT[k]['commentary_all_facts']) for k in cands]); stair = []
for x, y in sorted(fr, key=lambda t: -t[0]):
    if not stair or y > stair[-1][1]: stair.append((x, y))
if len(stair) > 1: ax.plot([s[0] for s in stair], [s[1] for s in stair], color=MUTED, lw=1, ls='--', zorder=1)
ax.axvline(PT[REF]['winner_macro_f1'], color=GRID, lw=1); ax.axhline(PT[REF]['commentary_all_facts'], color=GRID, lw=1)
ax.set_xlabel('득점자 Macro-F1'); ax.set_ylabel('해설 사실 전체 일치율'); ax.set_title('득점자 성능과 해설 정확도(원: 4지표 Pareto 후보, 속 빈 점: 분석용 중간 체크포인트)', loc='left', fontsize=10.5, fontweight='bold')
ax.grid(color=GRID); ax.set_axisbelow(True); lgd(ax); save(fig, 'fig_s1_winner_vs_commentary.png')
# 2 종합 점수와 민감도 순위
cs = sorted(cands, key=lambda k: -PT[k]['service_score']); fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(cs) + 1.4))
ax.barh(range(len(cs)), [PT[k]['service_score'] for k in cs], color=[COL[R[k]['exp']] for k in cs], height=0.6)
for j, k in enumerate(cs):
    ax.text(PT[k]['service_score'] + 0.4, j, f"{PT[k]['service_score']:.1f}   순위 기본 {RK['서비스(기본)'][k]} · 동일 {RK['동일 가중'][k]} · 득점자 중심 {RK['득점자 중심'][k]}", va='center', fontsize=8.5, color=INK)
ax.set_yticks(range(len(cs)), [k.replace('_', ' ') for k in cs], fontsize=9); ax.invert_yaxis(); ax.set_xlim(0, max(PT[k]['service_score'] for k in cs) * 1.75)
ax.set_xlabel('서비스 적합성 점수(100점, 탐색적)'); ax.set_title('서비스 적합성 점수와 가중치별 순위', loc='left', fontsize=11, fontweight='bold'); ax.grid(axis='x', color=GRID); ax.set_axisbelow(True)
save(fig, 'fig_s2_service_score.png')
# 3 seed 비교
sk = ['winner_macro_f1', 'commentary_all_facts', 'all_5_fields', 'last_shot_macro_f1']; SKN = ['득점자 MF1', '해설 사실', '5항목', '마지막 타구 MF1']
grp = [e for e in SEED if e['seeds_done'] != '-']; fig, axs = plt.subplots(1, len(sk), figsize=(12, 3.6), sharey=False)
for ax, kk, nm in zip(axs, sk, SKN):
    for j, e in enumerate(grp):
        v = e[kk]['values'] if isinstance(e[kk], dict) else []; c = COL[e['group'][0]]
        if len(v) == 2: ax.plot([j, j], v, color=c, lw=2, alpha=.5)
        for s_, y in zip(e['seeds_done'].split('/'), v): ax.scatter(j, y, marker=MK[int(s_[1:])], color=c, s=40, zorder=3)
    ax.set_xticks(range(len(grp)), [e['group'].replace('epoch', 'e') for e in grp], fontsize=8.5); ax.set_title(nm, loc='left', fontsize=10.5, fontweight='bold'); ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
axs[0].text(0, -0.2, '● seed 42  ■ seed 43 (선 = 두 seed 범위; 점 하나 = seed 1개만 완료)', transform=axs[0].transAxes, fontsize=8.5, color=MUTED)
save(fig, 'fig_s3_seed_stability.png')
# 4 상황별 득점자 Acc 히트맵(경기 제외)
gts = [g for g in GROUPS if g not in ('경기',)]; labs = []; seen = set()
for s in SIT:
    if s.get('group_type') in gts and (s['group_type'], s['group']) not in seen: seen.add((s['group_type'], s['group'])); labs.append((s['group_type'], s['group'], s['n']))
mat = np.array([[next(s['winner_acc'] for s in SIT if s.get('group_type') == gt and s['group'] == gv and s.get('model') == k) for k in cs] for gt, gv, _ in labs])
fig, ax = plt.subplots(figsize=(1.0 * len(cs) + 3.5, 0.32 * len(labs) + 1.6)); im = ax.imshow(mat, cmap='Blues', vmin=0.3, vmax=1.0, aspect='auto')
for a_ in range(mat.shape[0]):
    for b_ in range(mat.shape[1]): ax.text(b_, a_, f'{mat[a_, b_]:.2f}', ha='center', va='center', fontsize=7.5, color='white' if mat[a_, b_] > 0.75 else INK)
ax.set_xticks(range(len(cs)), [k.replace('_', ' ') for k in cs], rotation=35, ha='right', fontsize=8.5)
ax.set_yticks(range(len(labs)), [f"{gt} · {gv} (n={n}{', 탐색적' if n < SMALL_N else ''})" for gt, gv, n in labs], fontsize=8)
ax.set_title('상황별 득점자 정확도(후보 모델)', loc='left', fontsize=11, fontweight='bold'); fig.colorbar(im, ax=ax, fraction=0.03); save(fig, 'fig_s4_situational_winner_acc.png')
# 5 기준 대비 차이(95% CI)
bk = ['winner_macro_f1', 'commentary_all_facts', 'all_5_fields', 'last_shot_macro_f1', 'shot_exact', 'end_phase_acc']; BKN = ['득점자 MF1', '해설 사실', '5항목', '마지막 타구 MF1', '타구 수 정확', '종료 국면']
oc = [k for k in cs if k != REF]; fig, axs = plt.subplots(1, len(bk), figsize=(14, 0.4 * len(oc) + 1.6), sharey=True)
for ax, kk, nm in zip(axs, bk, BKN):
    for j, k in enumerate(oc):
        b_ = BOOT[k][kk]; c = COL[R[k]['exp']]; ax.plot(b_['ci95'], [j, j], color=c, lw=2); ax.scatter(b_['diff'], j, color=c, s=25, zorder=3, marker=MK[R[k]['seed']])
    ax.axvline(0, color=MUTED, lw=1); ax.set_title(nm, loc='left', fontsize=10, fontweight='bold'); ax.grid(axis='x', color=GRID); ax.set_axisbelow(True)
axs[0].set_yticks(range(len(oc)), [k.replace('_', ' ') for k in oc], fontsize=8.5); axs[0].invert_yaxis()
fig.suptitle(f'기준(A s42 e2) 대비 차이와 경기 군집 bootstrap 95% CI(B={B}, 보정 없음)', x=0.01, y=1.06, ha='left', fontsize=11, fontweight='bold'); save(fig, 'fig_s5_diff_vs_ref.png')

# ---------------- JSON·Markdown ----------------
res = {'generated_note': '탐색적 서비스 적합성 분석. 공식 선정은 PROTOCOL.md §4 판정(official) 만 사용.', 'final': final, 'missing_required': missing_req, 'ref': REF,
       'status': {r['model']: r['status'] for r in rows}, 'multi_metric': table, 'weights': {k: dict(zip(SCORE_KEYS, v)) for k, v in WEIGHTS.items()}, 'service_scores': SC,
       'ranks': RK, 'sensitivity': SENS, 'bootstrap_top1_rate': top1, 'metric_corr_model_level(spearman, 후보)': CORR_M, 'metric_corr_clip_level(ref)': CORR_C, 'conditional': COND,
       'pareto_candidates': PAR, 'pareto_all_incl_steps': PAR_ALL, 'tradeoffs': TRADE, 'seed_stability': SEED, 'bootstrap_vs_ref': BOOT, 'multiple_comparisons_m': m_cmp,
       'official': {'threshold': thr, 'per_model': OFF, 'selected': official, 'reason': why, 'provisional': not final}, 'web_integration': WEB}
(OUT / 'service_fit.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
with open(OUT / 'pareto.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['model', 'candidate', 'pareto(후보 중)', 'pareto(중간 체크포인트 포함)', 'dominated_by(후보 중)'] + PK)
    pa = {x['model']: x for x in PAR_ALL}
    for x in PAR_ALL: c_ = next((y for y in PAR if y['model'] == x['model']), None); w.writerow([x['model'], R[x['model']]['candidate'], c_['pareto'] if c_ else '대상 아님', x['pareto'], ' '.join(c_['dominated_by']) if c_ else ''] + [round(PT[x['model']][k], 4) for k in PK])
with open(OUT / 'bootstrap_vs_ref.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['model', 'metric', 'diff', 'ci95', f'ci_bonferroni(m={m_cmp})', 'P(diff<=0)'])
    for k, d in BOOT.items():
        for kk, b_ in d.items(): w.writerow([k, kk, b_['diff'], b_['ci95'], b_[f'ci_bonf(m={m_cmp})'], b_['p_le0']])

f2 = lambda x, d=3: '계산 불가' if x is None or isinstance(x, str) else f'{x:.{d}f}'
L = [f'# 모델 선정 보고서 (val-B 680) — {"최종" if final else "잠정: 필수 실험 미완료"}', '',
     '> 자동 생성: `scripts/service_fit_analysis.py`. 새 평가가 완료되면 다시 실행하면 갱신된다. test-B 결과는 사용하지 않았다(봉인 유지).',
     '> **공식 선정은 PROTOCOL.md §4만 따른다.** 서비스 적합성 점수·Pareto·상황별·추가 bootstrap 은 일부 val-B 결과를 본 뒤 도입한 **탐색적 분석**이며 공식 기준이 아니다.', '']
miss_s = ', '.join(x + '(' + R[x]['status'] + ')' for x in missing_req)
if missing_req: L += [f'**미완료 필수 실험**: {miss_s}. 아래 결론은 현재까지 완료된 결과 기준의 잠정 결과다.', '']
L += ['## 1. 공식 프로토콜 기준 선정', '', f'- 선정: **{official}** — {why}.' + (' (잠정)' if not final else ''),
      f'- 개선 임계값 = max(0.01, |A′−A|) = {f2(thr)}; CI 는 compare_models.py 경기 군집 bootstrap(B=4000, seed 0).', '',
      '| 후보 | 득점자 MF1 | 기준 대비 | 95% CI | 허용 범위 | 개선 인정 | 탈락·보류 이유 |', '|---|---|---|---|---|---|---|']
for o in OFF:
    rs = '기준 모델' if o['model'] == REF else ('-' if o['official_improvement'] else '; '.join(([f'차이 {o["diff_vs_ref"]:+.3f} ≤ 임계 {thr:.3f}'] if thr is not None and o['diff_vs_ref'] <= thr else []) + ([f'CI 하한 {o["ci95(compare_models)"][0]:+.3f} ≤ 0'] if o['ci95(compare_models)'] and o['ci95(compare_models)'][0] <= 0 else []) + o['tolerance_fail']))
    L.append(f"| {o['model']} | {o['winner_macro_f1']:.3f} | {o['diff_vs_ref']:+.3f} | {o['ci95(compare_models)'] or '-'} | {'통과' if o['tolerance_pass'] else '위반'} | {'예' if o['official_improvement'] else '아니오'} | {rs} |")
L += ['', '미완료 후보: ' + (', '.join(f"{r['model']}({r['status']})" for r in rows if r['candidate'] and r['model'] not in have) or '없음'), '',
      '## 2. 전체 후보 다중 지표 비교', '', '전체 열은 `multi_metric.csv`. 분모는 680(파싱 실패 = 오답). 추론 시간·평가 GPU 는 평가 1회(여러 체크포인트 공유) 기준 근사.', '',
      '| 모델 | 상태 | 득점자 Acc | 득점자 MF1 | 서버득점 P/R/F1 | 리시버득점 P/R/F1 | 서버득점 편향 | 마지막 타구 MF1 | 백핸드 P/R/F1 | 백핸드 예측/정답 | 타구 수 정확/±1 | 서버 식별 | 종료 국면 | 5항목 | 해설 사실 | 파싱 실패 | 추론 s/클립 | 평가 GPU GiB | 학습 GPU GiB |',
      '|' + '---|' * 19]
for t in table:
    if t['status'] != '완료': L.append(f"| {t['model']} | {t['status']} |" + ' 계산 불가 |' * 17); continue
    L.append(f"| {t['model']}{'' if t['candidate'] else ' (분석용)'} | 완료 | {t['winner_acc']:.3f} | {t['winner_macro_f1']:.3f} | {t['server_win_P']:.2f}/{t['server_win_R']:.2f}/{t['server_win_F1']:.2f} | {t['receiver_win_P']:.2f}/{t['receiver_win_R']:.2f}/{t['receiver_win_F1']:.2f} | {t['server_win_bias']:+.3f} | {t['last_shot_macro_f1']:.3f} | {t['backhand_P']:.2f}/{t['backhand_R']:.2f}/{t['backhand_F1']:.2f} | {t['backhand_pred_n']}/{t['backhand_gold_n']} {t['backhand_flag'] if t['backhand_flag'] != '-' else ''} | {t['shot_exact']:.3f}/{t['shot_within1']:.3f} | {t['server_acc']:.3f} | {t['end_phase_acc']:.3f} | {t['all_5_fields']:.3f} | {t['commentary_all_facts']:.3f} | {t['parse_failure_rate']:.3f} | {f2(t.get('infer_s_per_clip'), 2)} | {f2(t.get('eval_peak_GiB'), 2)} | {f2(t.get('train_peak_GiB'), 2)} |")
L += ['', '서버득점 편향 = 예측 서버 득점률 − 정답 서버 득점률(정답 0.656). 위치 편향(`multi_metric.csv` top_winner_bias) = 위쪽 선수 득점 예측률 − 정답 위쪽 득점률(정답 0.5). 백핸드: 붕괴 < 정답의 5%, 과다 > 150%(분석용 정의).', '',
      '## 3. 서비스 적합성 점수 (탐색적)', '', '점수 = 100 × Σ wᵢ·지표ᵢ / Σ wᵢ (모든 지표는 0~1, 하나라도 없으면 계산 불가).', '',
      '| 지표 | 기본 | 동일 | 득점자 중심 | 근거 |', '|---|---|---|---|---|',
      '| 해설 사실 전체 일치율 | 25 | 1 | 15 | 서비스가 사용자에게 내보내는 최종 결과물. 틀린 사실이 하나라도 있으면 해설 신뢰가 깨짐 |',
      '| 득점자 Macro-F1 | 25 | 1 | 50 | 해설의 핵심 사실이며 공식 주 지표. 서버 편향을 벌점으로 반영(Acc 대신 MF1) |',
      '| 5항목 전체 정답률 | 20 | 1 | 15 | 경기 정보 카드(5항목)가 모두 맞아야 화면 표시가 정확 |',
      '| 마지막 타구 Macro-F1 | 15 | 1 | 10 | 해설 표현의 다양성(포핸드·백핸드 마무리), 백핸드 붕괴 감지 |',
      '| 타구 수 정확 | 10 | 1 | 5 | 랠리 길이 묘사 |', '| 종료 국면 Acc | 5 | 1 | 5 | 이미 0.9 이상으로 변별력이 작음 |', '',
      '**지표 간 중복**: 5항목 정답은 득점자·마지막 타구·타구 수·종료 국면 정답을 모두 포함하고, 해설 사실 일치는 득점자·서버·타구 수·종료 국면 서술의 정답 여부로 정해진다. 따라서 득점자 정답은 가중치 25% 외에도 5항목·해설을 통해 간접 반영된다(실효 비중 > 25%).',
      f"- 클립 단위 상관(기준 모델): " + ', '.join(f'{k} {v}' for k, v in CORR_C.items()), f"- {', '.join(f'{k} = {v}' for k, v in COND.items())}",
      f"- 모델 단위 Spearman(후보 {len(cands)}개, 표본이 작아 참고용): " + ', '.join(f'{k} {v}' for k, v in CORR_M.items()), '',
      '| 모델 | 기본 | 동일 가중 | 득점자 중심 | 순위(기본/동일/득점자) | bootstrap 1위 비율(점수) | bootstrap 1위 비율(득점자 MF1) |', '|---|---|---|---|---|---|---|']
for k in cs:
    e = next(x for x in SC if x['model'] == k)
    L.append(f"| {k} | {e['서비스(기본)']:.1f} | {e['동일 가중']:.1f} | {e['득점자 중심']:.1f} | {RK['서비스(기본)'][k]}/{RK['동일 가중'][k]}/{RK['득점자 중심'][k]} | {top1['service_score'][k]:.2f} | {top1['winner_macro_f1'][k]:.2f} |")
L += ['', '**민감도**(가중치 바꿔도 순위가 유지되는가; Kendall τ 는 기본 가중 순위와 비교):', '']
L += [f"- {wn}: 1위 {s['top1']}, τ = {s['kendall_tau_vs_base']}" for wn, s in SENS.items()]
L += ['', '## 4. Pareto 후보 (득점자 MF1 · 해설 사실 · 5항목 · 마지막 타구 MF1)', '', '그림: `fig_s1_winner_vs_commentary.png`', '',
      f"- 선정 후보 중 Pareto: **{', '.join(x['model'] for x in PAR if x['pareto'])}**", f"- 중간 체크포인트 포함 시 Pareto: {', '.join(x['model'] for x in PAR_ALL if x['pareto'])}",
      f"- 지배당한 후보: " + '; '.join(f"{x['model']} ← {', '.join(x['dominated_by'])}" for x in PAR if not x['pareto']), '',
      f'**상충 관계**(득점자 MF1 은 더 높지만 다른 지표가 더 낮은 후보 쌍 {len(TRADE)}개):', '']
L += [f"- {t['higher_winner']} vs {t['vs']}: 득점자 MF1 +{t['winner_mf1_gain']:.3f}, 낮은 지표 " + ', '.join(f'{k} {v:+.3f}' for k, v in t['lower_on'].items()) for t in TRADE[:15]]
L += ['', '## 5. 학습 안정성 (seed 42 vs 43)', '', '두 seed 만으로는 분산을 추정할 수 없다. 범위는 관찰값이며 안정성의 통계적 입증이 아니다.', '',
      '| 데이터·epoch | 상태 | 득점자 MF1 (값·평균·범위) | 해설 사실 | 5항목 | 마지막 타구 MF1 | 백핸드 | 서버득점 편향 | 위치 편향(위쪽 득점 예측−정답) |', '|---|---|---|---|---|---|---|---|---|']
fs = lambda e: f"{e['values']} 평균 {e['mean']:.3f} 범위 {e['range']:.3f}" if isinstance(e, dict) and 'mean' in e else (f"{e['values']} (seed 1개)" if isinstance(e, dict) else e)
for e in SEED:
    L.append(f"| {e['group']} | {e['status']} | {fs(e['winner_macro_f1'])} | {fs(e['commentary_all_facts'])} | {fs(e['all_5_fields'])} | {fs(e['last_shot_macro_f1'])} | {', '.join(f'{k.split(chr(95))[1]} {v}' for k, v in e['backhand_flag'].items()) or '-'} | {', '.join(f'{k.split(chr(95))[1]} {v:+.3f}' for k, v in e['server_win_bias'].items()) or '-'} | {', '.join(f'{k.split(chr(95))[1]} {v:+.3f}' for k, v in e['top_winner_bias'].items()) or '-'} |")
L += ['', '최저·최고는 표의 값 목록에서 직접 읽는다. 클래스별 예측 분포는 `service_fit.json` → seed_stability.', '',
      '## 6. 상황별 성능 (취약점)', '', f'전체 표는 `situational.csv`(그룹·모델별 n·지표). n < {SMALL_N} 그룹은 탐색적. 그림 `fig_s4_situational_winner_acc.png`.',
      '- **선수 주 사용 손: 계산 불가** — val-B 데이터·메타데이터에 정보가 없다(외부 지식으로 추정하지 않음).', '- 코트: val-B 에는 잔디(윔블던) 경기가 없다(하드·클레이만).', '',
      f'| 상황 | 그룹 | n | ' + ' | '.join(f'{k} 득점자 Acc' for k in [REF] + ([official] if official != REF else []) + ([svc_top] if svc_top not in (REF, official) else [])) + ' |', '|---|---|---|' + '---|' * len([REF] + ([official] if official != REF else []) + ([svc_top] if svc_top not in (REF, official) else []))]
keym = [REF] + ([official] if official != REF else []) + ([svc_top] if svc_top not in (REF, official) else [])
for gt, gv, n in labs:
    L.append(f"| {gt} | {gv}{' (탐색적)' if n < SMALL_N else ''} | {n} | " + ' | '.join(f"{next(s['winner_acc'] for s in SIT if s.get('group_type') == gt and s['group'] == gv and s.get('model') == k):.3f}" for k in keym) + ' |')
wk = {}
for k in keym:
    sub = [s for s in SIT if s.get('model') == k and s['n'] and s['n'] >= SMALL_N and s['group_type'] != '경기']
    wk[k] = sorted(sub, key=lambda s: s['winner_acc'])[:3]
L += ['', '가장 약한 그룹(n ≥ 30, 득점자 Acc 기준): ' + '; '.join(f"{k}: " + ', '.join(f"{s['group_type']}={s['group']} {s['winner_acc']:.2f}(n={s['n']})" for s in v) for k, v in wk.items()), '',
      '## 7. 통계적 비교', '', f'- 공식: compare_models.py 의 득점자 Acc·MF1 차이 CI 와 McNemar(§1 표). 공식 개선 인정은 §1 조건으로만 판단.',
      f'- 탐색적: 같은 경기 군집 bootstrap(numpy, B={B}, seed 0; 난수 생성 방식이 달라 공식 CI 와 소수점 셋째 자리가 다를 수 있음)으로 해설·5항목·마지막 타구·종합 점수 차이를 계산. 후보 {m_cmp}개를 같은 val-B 로 반복 비교했으므로 Bonferroni 보정 구간(1−0.05/{m_cmp})도 함께 적었다. 보정 없는 CI 가 0을 넘어도 다중 비교 때문에 우연일 수 있다.', '',
      '| 모델 | 득점자 MF1 | 해설 사실 | 5항목 | 마지막 타구 MF1 | 서비스 점수 |', '|---|---|---|---|---|---|']
for k in [x for x in cs if x != REF]:
    b_ = BOOT[k]; L.append(f"| {k} | " + ' | '.join(f"{b_[kk]['diff']:+.3f} {b_[kk]['ci95']} (보정 {b_[kk][f'ci_bonf(m={m_cmp})']})" for kk in ['winner_macro_f1', 'commentary_all_facts', 'all_5_fields', 'last_shot_macro_f1']) + f" | {b_['service_score']['diff']:+.1f} {b_['service_score']['ci95']} |")
L += ['', '## 8. 실제 웹 추론 가능 여부·추론 비용', '']
if WEB: L += [f"- 실측(12-02 통합 시험, {WEB['adapter']}): 학습 클립 {WEB['n']}개, Mock 아님, 평가 코드와 {WEB['parity']}, 모델 로딩 {WEB['load_s']}s, 추론 평균 {WEB['mean_infer_s']}s/클립, 최대 {WEB['peak_GiB']} GiB(reserved)."]
L += ['- 다른 후보는 같은 기반 모델·같은 LoRA 구조(r16)·같은 추론 설정이므로 어댑터 경로만 바꾸면 같은 방식으로 동작할 것으로 예상되나 **웹 실측은 r1 epoch2 만** 했다. 최종 모델 연결 시 같은 3클립 시험을 다시 해야 한다.',
      '- 평가 배치 기준 추론 시간·GPU 는 §2 표(평가 1회에 여러 체크포인트를 함께 돌려 나눈 근사값).', '',
      '## 9. 공식 선정과 서비스 적합성 결과의 차이', '']
if svc_top == official: L.append(f'- 기본 가중 서비스 점수 1위({svc_top})가 공식 선정과 같다.')
else:
    L += [f'- 공식 선정: {official}, 서비스 점수 1위: {svc_top} → **다르다.**',
          f"- 원인 후보: 공식 기준은 득점자 MF1 과 허용 범위만 보지만 서비스 점수는 해설·5항목·마지막 타구를 함께 본다. {svc_top} 지표: " + ', '.join(f'{k} {PT[svc_top][k]:.3f}' for k in SCORE_KEYS) + f"; {official}: " + ', '.join(f'{k} {PT[official][k]:.3f}' for k in SCORE_KEYS) + '.']
L += ['- **최종 모델은 임의로 바꾸지 않는다.** 공식 선정과 다를 경우 어느 쪽을 서비스에 연결할지는 별도 의사결정 사항이다.', '',
      '## 10. 연구 한계', '',
      '- 서비스 적합성 점수·가중치·Pareto·상황별 분석은 val-B 일부 결과를 본 뒤 정한 탐색적 분석이다. 공식 기준이 아니며, 가중치를 바꾸면 순위가 달라질 수 있다(§3 민감도).',
      '- 같은 val-B 680개로 여러 후보를 반복 비교했다(다중 비교). 일반화 근거는 test-B 1회 평가뿐이며, test-B 결과는 모델 선택·가중치 조정에 쓰지 않는다.',
      '- seed 는 데이터 규모마다 최대 2개 → 학습 안정성을 통계적으로 입증할 수 없다.',
      f'- val-B 는 {len(ms)}경기·3대회(하드·클레이)뿐이다. 경기 단위 bootstrap 의 군집 수가 작아 CI 가 넓다. 잔디·사용 손·다른 중계 화면 일반화는 확인 불가.',
      '- B·C·D 는 데이터와 optimizer step 이 함께 늘어나 데이터 효과와 학습량 효과가 완전히 분리되지 않는다.',
      '- 해설 사실 일치는 위치 표기(위쪽/아래쪽) 해설 기준이며, 사람의 해설 품질 평가는 아니다.', '',
      '## 11. 의사결정이 필요한 사항', '', '- 공식 선정 모델과 서비스 점수 1위가 다르면 어느 모델을 서비스에 연결할지.', '- 최종 확정 후 test-B 1회 평가 실행 승인.', '- 최종 모델의 웹 3클립 실측 재시험 승인(GPU 필요).']
(OUT / 'MODEL_SELECTION_REPORT.md').write_text('\n'.join(L) + '\n')
print(json.dumps({'have': len(have), 'final': final, 'missing_required': missing_req, 'official': official, 'service_top': svc_top, 'pareto': [x['model'] for x in PAR if x['pareto']], 'sens': SENS}, ensure_ascii=False))
