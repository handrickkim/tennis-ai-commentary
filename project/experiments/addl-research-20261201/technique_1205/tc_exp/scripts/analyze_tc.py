"""CPU 분석(사전 고정, 평가 결과 보기 전 작성). 입력 results/eval/*.jsonl → results/analysis.json, figures/*.png. 있으면 거부.
정의
- 예측 = JSON의 "technique" 문자열. 6종 밖이거나 파싱 실패면 오답(어느 클래스도 예측하지 않은 것으로 계산: FN만 생김).
- 파싱 성공 = JSON 객체 파싱 + "technique" 문자열 존재(S4). 6종 안의 답 비율(in_vocab)은 따로 보고.
- Macro-F1 = 6종 F1 평균(F1 = 2TP/(2TP+FP+FN), TP=0이면 0). Accuracy = 정답/240.
- 불확실성: 평가 경기(40) 단위 bootstrap 1,000회, seed 0, 95% 백분위 CI. 차이는 같은 재표본에서 계산.
  S1 차이 = 재표본마다 TC(C1) − max(M0(C1), MB(C1)).
- 성공 기준(변경 없음): S1 TC(C1) − max(M0(C1),MB(C1)) ≥ 0.15 그리고 CI 하한 > 0 / S2 TC(C1) − TS(C1) ≥ 0.15 /
  S3 TC(C1) 발리·스매시 Recall ≥ 0.5 / S4 TC(C1) 6종 모두 Recall > 0 그리고 파싱 성공률 ≥ 0.98.
- 보조(판정 미사용): 검수 확인 부분집합(source ≠ meta_unverified, 101) / 로브 제외 5종(정답 로브 200→ 제외, '로브' 예측은 오답) / Z0 기준선.
- B8 = 메타 타구 시각 기준, 타구 시각 미검증 진단용."""
import json, random, sys
from collections import Counter, defaultdict
from pathlib import Path
E = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(E / 'scripts'))
from prompt_tc import CLASSES  # noqa: E402
OUT = E / 'results/analysis.json'
if OUT.exists(): sys.exit('analysis.json 이미 있음 — 덮어쓰지 않음')
RUNS = [('M0', 'A8'), ('MB', 'A8'), ('TC', 'A8'), ('M0', 'C1'), ('MB', 'C1'), ('TC', 'C1'), ('TS', 'C1'), ('TC', 'B8')]
R = {f'{s}|{m}': [json.loads(l) for l in (E / f'results/eval/{s}__{m}.jsonl').read_text().splitlines()] for s, m in RUNS}
ids = [r['clip'] for r in R['TC|C1']]; assert all([r['clip'] for r in v] == ids for v in R.values())
gold = [r['gold'] for r in R['TC|C1']]; match = [r['match_id'] for r in R['TC|C1']]; src = [r['source'] for r in R['TC|C1']]
pred = {k: [(r['pred'] if r['in_vocab'] else None) for r in v] for k, v in R.items()}


def scores(idx, k, classes=CLASSES):
    g = [gold[i] for i in idx]; p = [pred[k][i] if pred[k][i] in classes else None for i in idx]
    per = {}
    for c in classes:
        tp = sum(a == c and b == c for a, b in zip(g, p)); fp = sum(a != c and b == c for a, b in zip(g, p)); fn = sum(a == c and b != c for a, b in zip(g, p))
        per[c] = {'precision': round(tp / (tp + fp), 4) if tp + fp else 0.0, 'recall': round(tp / (tp + fn), 4) if tp + fn else 0.0, 'f1': round(2 * tp / (2 * tp + fp + fn), 4) if tp else 0.0,
                  'support': tp + fn, 'predicted': tp + fp}
    return {'n': len(idx), 'accuracy': round(sum(a == b for a, b in zip(g, p)) / len(idx), 4), 'macro_f1': round(sum(per[c]['f1'] for c in classes) / len(classes), 4), 'per_class': per}


ALL = list(range(len(ids)))
res = {'n': len(ids), 'runs': {}}
for k in R:
    sc = scores(ALL, k); v = R[k]
    sc['parse_rate'] = round(sum(r['json_parsed'] and r['has_key'] for r in v) / len(v), 4); sc['in_vocab_rate'] = round(sum(r['in_vocab'] for r in v) / len(v), 4)
    sc['out_of_vocab_examples'] = dict(Counter(r['pred'] for r in v if r['has_key'] and not r['in_vocab']).most_common(8))
    sc['confusion_gold_x_pred'] = {g_: dict(Counter((pred[k][i] or '무효') for i in ALL if gold[i] == g_)) for g_ in CLASSES}
    sc['pred_distribution'] = dict(Counter(pred[k][i] or '무효' for i in ALL))
    sc['mean_gen_seconds'] = round(sum(r['seconds'] for r in v) / len(v), 3)
    res['runs'][k] = sc
# 부트스트랩(경기 단위)
by_m = defaultdict(list)
for i, m in enumerate(match): by_m[m].append(i)
M = sorted(by_m); rng = random.Random(0); B = 1000; boot = defaultdict(list)
for _ in range(B):
    idx = [i for m in (rng.choice(M) for _ in M) for i in by_m[m]]
    f = {k: scores(idx, k)['macro_f1'] for k in R}
    for k in R: boot[k].append(f[k])
    boot['S1_diff'].append(f['TC|C1'] - max(f['M0|C1'], f['MB|C1'])); boot['S2_diff'].append(f['TC|C1'] - f['TS|C1'])
    boot['TC_B8_minus_C1'].append(f['TC|B8'] - f['TC|C1']); boot['TC_C1_minus_A8'].append(f['TC|C1'] - f['TC|A8'])
ci = lambda v: [round(sorted(v)[int(0.025 * B)], 4), round(sorted(v)[int(0.975 * B) - 1], 4)]
res['bootstrap'] = {'B': B, 'seed': 0, 'unit': f'eval match ({len(M)})', 'macro_f1_ci95': {k: ci(boot[k]) for k in R},
                    'diff_ci95': {k: ci(boot[k]) for k in ('S1_diff', 'S2_diff', 'TC_B8_minus_C1', 'TC_C1_minus_A8')}}
F = {k: res['runs'][k]['macro_f1'] for k in R}; tc = res['runs']['TC|C1']
d1 = F['TC|C1'] - max(F['M0|C1'], F['MB|C1']); d2 = F['TC|C1'] - F['TS|C1']
res['criteria'] = {
    'S1': {'diff': round(d1, 4), 'ci95': res['bootstrap']['diff_ci95']['S1_diff'], 'baseline': 'M0|C1' if F['M0|C1'] >= F['MB|C1'] else 'MB|C1',
           'pass': d1 >= 0.15 and res['bootstrap']['diff_ci95']['S1_diff'][0] > 0},
    'S2': {'diff': round(d2, 4), 'ci95': res['bootstrap']['diff_ci95']['S2_diff'], 'pass': d2 >= 0.15},
    'S3': {'volley_recall': tc['per_class']['발리']['recall'], 'smash_recall': tc['per_class']['스매시']['recall'],
           'pass': tc['per_class']['발리']['recall'] >= 0.5 and tc['per_class']['스매시']['recall'] >= 0.5},
    'S4': {'min_recall': min(tc['per_class'][c]['recall'] for c in CLASSES), 'parse_rate': tc['parse_rate'],
           'pass': all(tc['per_class'][c]['recall'] > 0 for c in CLASSES) and tc['parse_rate'] >= 0.98}}
res['criteria']['all_pass'] = all(res['criteria'][s]['pass'] for s in ('S1', 'S2', 'S3', 'S4'))
AUD = [i for i in ALL if src[i] != 'meta_unverified']; NOLOB = [i for i in ALL if gold[i] != '로브']; C5 = [c for c in CLASSES if c != '로브']
res['aux'] = {'audit_subset': {'n': len(AUD), 'by_class': dict(Counter(gold[i] for i in AUD)), 'runs': {k: {x: scores(AUD, k)[x] for x in ('accuracy', 'macro_f1')} for k in R}},
              'five_class_no_lob': {'n': len(NOLOB), 'runs': {k: {x: scores(NOLOB, k, C5)[x] for x in ('accuracy', 'macro_f1')} for k in R}},
              'Z0': {'constant_one_class_macro_f1': round((2 * 40 / (40 + 240)) / 6, 4), 'constant_accuracy': round(40 / 240, 4), 'uniform_random_expected_macro_f1_approx': round(1 / 6, 4)}}
res['aux']['audit_subset']['S1_like_diff'] = round(res['aux']['audit_subset']['runs']['TC|C1']['macro_f1'] - max(res['aux']['audit_subset']['runs']['M0|C1']['macro_f1'], res['aux']['audit_subset']['runs']['MB|C1']['macro_f1']), 4)
res['aux']['five_class_no_lob']['S1_like_diff'] = round(res['aux']['five_class_no_lob']['runs']['TC|C1']['macro_f1'] - max(res['aux']['five_class_no_lob']['runs']['M0|C1']['macro_f1'], res['aux']['five_class_no_lob']['runs']['MB|C1']['macro_f1']), 4)
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps({k: {x: res['runs'][k][x] for x in ('accuracy', 'macro_f1', 'parse_rate', 'in_vocab_rate')} for k in R}, ensure_ascii=False, indent=0))
print(json.dumps(res['criteria'], ensure_ascii=False)); print(json.dumps(res['bootstrap'], ensure_ascii=False)); print(json.dumps(res['aux'], ensure_ascii=False))
