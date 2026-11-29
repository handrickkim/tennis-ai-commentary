"""point_table.csv → error_summary.csv, rally_breakdown.csv, label_quality_review.csv, error_cases.csv, stats.json (CPU)."""
import csv, json, random, statistics as st
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
R = list(csv.DictReader(open(ROOT / 'point_table.csv', encoding='utf-8-sig')))
B = lambda x: x == 'True'
for r in R: r['ok'] = B(r['correct'])
def prf(rows, l):
    tp = sum(r['gold_role'] == l and r['pred_role'] == l for r in rows); fp = sum(r['gold_role'] != l and r['pred_role'] == l for r in rows); fn = sum(r['gold_role'] == l and r['pred_role'] != l for r in rows)
    p = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0; return p, rc, (2 * p * rc / (p + rc) if p + rc else 0), tp + fn
def block(rows):
    n = len(rows); s = prf(rows, 'server'); v = prf(rows, 'returner'); base_acc = sum(r['gold_role'] == 'server' for r in rows) / n
    bs = (lambda tp, n_s: (2 * (tp / n) * 1 / ((tp / n) + 1)) if tp else 0)(sum(r['gold_role'] == 'server' for r in rows), n)
    return {'n': n, 'acc': sum(r['ok'] for r in rows) / n, 'err_rate': 1 - sum(r['ok'] for r in rows) / n, 'macro_f1': (s[2] + v[2]) / 2,
            'server_P': s[0], 'server_R': s[1], 'server_F1': s[2], 'n_gold_server': s[3], 'receiver_P': v[0], 'receiver_R': v[1], 'receiver_F1': v[2], 'n_gold_receiver': v[3],
            'pred_server_rate': sum(r['pred_role'] == 'server' for r in rows) / n, 'gold_server_rate': base_acc,
            'baseline_always_server_acc': base_acc, 'baseline_macro_f1': bs / 2, 'r1_minus_baseline_acc': sum(r['ok'] for r in rows) / n - base_acc}
fmt = lambda d: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}
out = {'all': fmt(block(R))}
out['confusion(gold→pred)'] = dict(Counter(f"{r['gold_role']}→{r['pred_role']}" for r in R))
wrong = [r for r in R if not r['ok']]
out['error_direction'] = {k: f'{v}/{len(wrong)} ({v / len(wrong):.1%})' for k, v in Counter(r['error_direction'] for r in wrong).items()}
# 랠리 길이
rb = []
for b in ('1-2', '3-4', '5+'):
    rows = [r for r in R if r['len_bucket'] == b]; d = fmt(block(rows)); d['bucket'] = b; rb.append(d)
    for role in ('server', 'returner'):
        g = [r for r in rows if r['gold_role'] == role]; d[f'acc_when_gold_{role}'] = round(sum(r['ok'] for r in g) / len(g), 4) if g else ''
out['rally'] = rb
with open(ROOT / 'rally_breakdown.csv', 'w', newline='', encoding='utf-8-sig') as f:
    cols = ['bucket', 'n', 'acc', 'err_rate', 'macro_f1', 'acc_when_gold_server', 'acc_when_gold_returner', 'server_R', 'receiver_R', 'receiver_P', 'pred_server_rate', 'gold_server_rate',
            'baseline_always_server_acc', 'baseline_macro_f1', 'r1_minus_baseline_acc']
    w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore'); w.writeheader(); w.writerows(rb + [{**out['all'], 'bucket': 'ALL', 'acc_when_gold_server': round(sum(r['ok'] for r in R if r['gold_role'] == 'server') / sum(r['gold_role'] == 'server' for r in R), 4),
                                                                                                      'acc_when_gold_returner': round(sum(r['ok'] for r in R if r['gold_role'] == 'returner') / sum(r['gold_role'] == 'returner' for r in R), 4)}])
# 오류 요약(종료 유형·라벨 상태·점수 상황·바운스 포착)
es = []
def add(group, key, rows):
    if not rows: return
    gs = sum(r['gold_role'] == 'server' for r in rows); es.append({'group': group, 'value': key, 'n': len(rows), 'acc': round(sum(r['ok'] for r in rows) / len(rows), 4),
        'gold_server': gs, 'gold_receiver': len(rows) - gs, 'server_to_receiver_err': sum(r['error_direction'] == 'server→returner' for r in rows),
        'receiver_to_server_err': sum(r['error_direction'] == 'returner→server' for r in rows), 'baseline_always_server_acc': round(gs / len(rows), 4)})
for k in sorted({r['end_type'] for r in R}): add('종료 유형(원본 주석 규칙)', k, [r for r in R if r['end_type'] == k])
for k in ('winner', 'forced-error', 'unforced-error'): add('마지막 타구 기술 결과', k, [r for r in R if r['last_shot_outcome(기술)'] == k])
for k in ('A=C', 'A≠C', 'C_undecided'): add('라벨 상태(점수 전이 대조)', k, [r for r in R if r['label_status'] == k])
for k in ('other', 'game_point', 'deuce', 'AD', 'tiebreak'): add('포인트 전 점수 상황', k, [r for r in R if r['score_situation'] == k])
add('AD→듀스 모순', 'True', [r for r in R if r['AD_to_deuce_contradiction'] == 'True'])
add('바운스 주석', '없음', [r for r in R if r['bounce_annotated'] == 'False'])
for k, lab in (('True', '±0.08초 포착'), ('False', '±0.08초 미포착')): add('균등 프레임 바운스 포착(주석 있는 클립만)', lab, [r for r in R if r['bounce_annotated'] == 'True' and r['uniform_bounce_within_0.08'] == k])
with open(ROOT / 'error_summary.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(es[0])); w.writeheader(); w.writerows(es)
out['error_summary'] = es
# 정답 vs 오답 영상 특성
def med(rows, k):
    v = [float(r[k]) for r in rows if r[k] not in ('', None)]; return (round(st.median(v), 3), len(v)) if v else ('', 0)
feat = {}
for k in ('clip_len_s', 'shot_count', 'end_minus_last_hit_s', 'bounce_after_last_hit_s', 'uniform_bounce_err_s'):
    feat[k] = {'correct(median,n)': med([r for r in R if r['ok']], k), 'wrong(median,n)': med(wrong, k)}
ann = [r for r in R if r['bounce_annotated'] == 'True']
feat['bounce_xy_present'] = {'correct': f"{sum(r['bounce_xy'] != '' for r in R if r['ok'])}/{sum(r['ok'] for r in R)}", 'wrong': f"{sum(r['bounce_xy'] != '' for r in wrong)}/{len(wrong)}"}
out['features_correct_vs_wrong'] = feat
out['bounce_annotated_n'] = len(ann)
# 라벨 의심(모델 오답 중)
lq = []
for r in R:
    reasons = []
    if r['label_status'] == 'A≠C': reasons.append('점수 전이와 정답 불일치')
    if r['AD_to_deuce_contradiction'] == 'True': reasons.append('AD→듀스인데 정답은 AD 보유자 득점(규칙상 불가)')
    if reasons: lq.append({'clip_id': r['clip_id'], 'model_correct': r['ok'], 'gold_role': r['gold_role'], 'pred_role': r['pred_role'], 'C_score': r['C_score'],
                           'model_agrees_with_C': r['pred_eq_C'], 'score_situation': r['score_situation'], 'end_type': r['end_type'], 'shot_count': r['shot_count'],
                           'reason': ' / '.join(reasons), 'status': '라벨 의심 — 자동 수정 안 함, 영상 확인 필요'})
with open(ROOT / 'label_quality_review.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(lq[0])); w.writeheader(); w.writerows(lq)
out['label_suspect'] = {'n': len(lq), 'model_wrong_among': sum(not x['model_correct'] for x in lq), 'model_agrees_C_among_wrong': sum((not x['model_correct']) and x['model_agrees_with_C'] == 'True' for x in lq),
                        'label_status_counts': dict(Counter(r['label_status'] for r in R))}
wA = [r for r in wrong if r['label_status'] == 'A=C']; out['wrong_with_A=C(라벨 신뢰 높은 오답)'] = len(wA)
# 클린 부분집합 정확도(보조, 탐색적)
cl = [r for r in R if r['label_status'] == 'A=C']; out['clean_subset_A=C'] = fmt(block(cl))
# 다른 필드
out['other_fields'] = {'server_acc': round(sum(r['pred_server'] == r['gold_server'] for r in R) / 340, 4),
                       'end_phase_acc': round(sum(r['pred_end_phase'] == r['gold_end_phase'] for r in R) / 340, 4),
                       'last_shot_acc': round(sum(r['pred_last_shot'] == r['gold_last_shot'] for r in R) / 340, 4),
                       'pw_acc_when_shot_count_exact': round(sum(r['ok'] for r in R if r['pred_shot_count'] == r['shot_count']) / max(1, sum(r['pred_shot_count'] == r['shot_count'] for r in R)), 4),
                       'pw_acc_when_shot_count_wrong': round(sum(r['ok'] for r in R if r['pred_shot_count'] != r['shot_count']) / max(1, sum(r['pred_shot_count'] != r['shot_count'] for r in R)), 4),
                       'n_shot_exact': sum(r['pred_shot_count'] == r['shot_count'] for r in R)}
# 대표 오답 사례
rng = random.Random(42); used = set(); cases = []
CAT = [('라벨 의심(점수 전이 불일치)', lambda r: r['label_status'] == 'A≠C', 3),
       ('긴 랠리 리시버→서버 오답(라벨 신뢰)', lambda r: r['len_bucket'] == '5+' and r['error_direction'] == 'returner→server' and r['label_status'] == 'A=C', 3),
       ('서버→리시버 오답(라벨 신뢰)', lambda r: r['error_direction'] == 'server→returner' and r['label_status'] == 'A=C', 2),
       ('서브 득점·더블폴트 관련 오답', lambda r: r['end_type'] in ('더블폴트', '서브 득점(에이스·서비스 위너 구분 불가)'), 2),
       ('바운스 주석 있음·균등 프레임 미포착 오답(라벨 신뢰)', lambda r: r['uniform_bounce_within_0.08'] == 'False' and r['label_status'] == 'A=C', 2),
       ('바운스 포착됐는데도 오답(라벨 신뢰)', lambda r: r['uniform_bounce_within_0.08'] == 'True' and r['label_status'] == 'A=C', 2)]
for name, cond, k in CAT:
    pool = [r for r in wrong if cond(r) and r['clip_id'] not in {c['clip_id'] for c in cases}]; rng.shuffle(pool); got = 0
    for r in pool:
        if got == k: break
        if r['match_id'] in used: continue
        used.add(r['match_id']); got += 1
        ev = []
        if r['label_status'] == 'A≠C': ev.append(f"점수 전이는 {r['C_score']} 득점 → 정답 의심(모델 예측 {'=' if r['pred_eq_C'] == 'True' else '≠'} 점수 전이)")
        if r['AD_to_deuce_contradiction'] == 'True': ev.append('AD→듀스 모순 패턴')
        if r['uniform_bounce_within_0.08'] == 'False': ev.append(f"균등 16장 중 바운스와 가장 가까운 프레임 {r['uniform_bounce_err_s']}초 차이")
        if r['uniform_bounce_within_0.08'] == 'True': ev.append('바운스 ±0.08초 프레임이 입력에 있었음 → 프레임 누락만으로 설명 안 됨')
        if r['bounce_annotated'] == 'False': ev.append('바운스 주석 없음')
        if r['end_type'] in ('더블폴트', '서브 득점(에이스·서비스 위너 구분 불가)'): ev.append('1구 클립 — 서브 순서(첫/두 번째)가 영상에 없을 수 있음')
        unc = '영상 직접 확인 전 원인 미확정' + ('; 라벨 자체가 틀렸을 가능성' if r['label_status'] != 'A=C' else '')
        cases.append({'category': name, 'clip_id': r['clip_id'], 'gold_point_winner': f"{r['gold_point_winner']}({r['gold_role']})", 'pred_point_winner': f"{r['pred_point_winner']}({r['pred_role']})",
                      'shot_count': r['shot_count'], 'pred_shot_count': r['pred_shot_count'], 'end_type': r['end_type'], 'score_situation': r['score_situation'],
                      'label_status': r['label_status'], 'evidence': ' / '.join(ev) or '주석상 특이점 없음', 'uncertainty': unc, 'needs_video_review': True})
with open(ROOT / 'error_cases.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(cases[0])); w.writeheader(); w.writerows(cases)
out['error_cases'] = dict(Counter(c['category'] for c in cases))
(ROOT / 'stats.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str)); print(json.dumps({k: v for k, v in out.items() if k != 'error_summary'}, ensure_ascii=False, indent=1, default=str))
for e in es: print(e['group'][:14], '|', e['value'][:26], '| n', e['n'], 'acc', e['acc'], 'base', e['baseline_always_server_acc'], 'S→R', e['server_to_receiver_err'], 'R→S', e['receiver_to_server_err'])
