"""검증 340 적용(규칙·임계값은 link.py 에서 학습 경기로 고정 — 여기서 조정하지 않음).
(1) 1구·2구 서브 관련 포인트의 맥락 복원, (2) 더블폴트 8건 근거표, (3) 규칙 보조 판정(1구 + 두 번째 서브 맥락 → 리시버) vs r1,
(4) 다구 포인트(첫 서브 폴트 후 두 번째 서브 정상 랠리) 점검, (5) 라벨 의심 7건 수동 검토 목록. 출력: results/*.csv, results/val_eval.json"""
import csv, json
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent; EA = EXP / 'tennisvl-r1-error-analysis-20261128'; R1 = EXP / 'tennisvl-qlora-20261128'
F = {json.loads(l)['clip_id']: json.loads(l) for l in open(ROOT / 'results/val_match_features.jsonl')}
PT = {r['clip_id']: r for r in csv.DictReader(open(EA / 'point_table.csv', encoding='utf-8-sig'))}
link = json.loads((ROOT / 'results/link_rule.json').read_text())
assert len(PT) == 340 and all(c in F for c in PT)
rows = [{**PT[c], **{k: F[c].get(k) for k in ('serve_type', 'context', 'has_prev', 'prev_clip', 'same_score', 'same_server', 'prev_is_first_serve_fault', 'gap_s', 'repeatable_state')}} for c in PT]
ok = lambda r: r['correct'] == 'True'
res = {'G_gap_s': link['G_gap_s(학습 99백분위)']}
res['val340_context_vs_annotated_serve'] = {f'{a} | {b}': v for (a, b), v in sorted(Counter((r['context'], r['serve_type']) for r in rows).items())}
serve_rel = [r for r in rows if r['shot_count'] in ('1', '2')]
res['serve_related(1–2구)'] = {'n': len(serve_rel), 'context': dict(Counter(r['context'] for r in serve_rel)),
                               'annotated_second_serve_recovered': f"{sum(r['context'].startswith('second') for r in serve_rel if r['serve_type'] == 'second serve')}/{sum(r['serve_type'] == 'second serve' for r in serve_rel)}"}
one = [r for r in rows if r['shot_count'] == '1']
res['1shot'] = {'n': len(one), 'by(end_type, context)': {f'{a} | {b}': v for (a, b), v in Counter((r['end_type'], r['context']) for r in one).items()},
                'first_vs_double_fault_distinguishable(두 번째 서브 맥락 or 첫 서브 확정)': f"{sum(r['context'] != 'unknown' for r in one)}/{len(one)}"}
# 더블폴트 근거표
df = [r for r in rows if r['end_type'] == '더블폴트']
with open(ROOT / 'results/double_fault_evidence.csv', 'w', newline='', encoding='utf-8-sig') as f:
    cols = ['clip_id', 'gold_role', 'pred_role', 'serve_type', 'has_prev', 'prev_clip', 'same_score', 'same_server', 'prev_is_first_serve_fault', 'gap_s', 'repeatable_state', 'context', 'label_status', 'C_score']
    w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore'); w.writeheader(); w.writerows(df)
res['double_faults'] = {'n': len(df), 'context': dict(Counter(r['context'] for r in df)), 'r1_correct': sum(ok(r) for r in df)}
# 규칙 보조 판정(학습에서 정한 사전: 1구 & 두 번째 서브 맥락 → 폴트 468 vs 위너 60 = 리시버 88.6%)
tr = link['train_1shot_by_context']['second_serve']; prior = tr['fault'] / (tr['fault'] + tr['winner'])
def rule(r, strong_only):
    c = r['context']
    if r['shot_count'] == '1' and (c == 'second_serve(강)' or (not strong_only and c.startswith('second'))): return 'returner'
    return r['pred_role']
def score(pred_fn, R):
    acc = sum(pred_fn(r) == r['gold_role'] for r in R) / len(R)
    rec = sum(pred_fn(r) == 'returner' for r in R if r['gold_role'] == 'returner') / max(1, sum(r['gold_role'] == 'returner' for r in R))
    f1 = []
    for l in ('server', 'returner'):
        tp = sum(pred_fn(r) == l and r['gold_role'] == l for r in R); fp = sum(pred_fn(r) == l and r['gold_role'] != l for r in R); fn = sum(pred_fn(r) != l and r['gold_role'] == l for r in R)
        p = tp / (tp + fp) if tp + fp else 0; q = tp / (tp + fn) if tp + fn else 0; f1.append(2 * p * q / (p + q) if p + q else 0)
    return {'acc': round(acc, 4), 'macro_f1': round(sum(f1) / 2, 4), 'receiver_recall': round(rec, 4)}
res['rule_aid'] = {'train_prior_P(receiver | 1구, 두 번째 서브 맥락)': round(prior, 3),
                   'all340': {'r1': score(lambda r: r['pred_role'], rows), 'r1+rule(강·중)': score(lambda r: rule(r, False), rows), 'r1+rule(강만)': score(lambda r: rule(r, True), rows)},
                   '1shot': {'r1': score(lambda r: r['pred_role'], one), 'r1+rule(강·중)': score(lambda r: rule(r, False), one), 'r1+rule(강만)': score(lambda r: rule(r, True), one)},
                   'changed_predictions': {k: dict(Counter(f"{r['end_type']}: {r['pred_role']}→{rule(r, s)} (정답 {r['gold_role']})" for r in rows if rule(r, s) != r['pred_role'])) for k, s in (('강·중', False), ('강만', True))}}
# 다구 포인트(두 번째 서브 맥락인 정상 랠리) — 규칙은 바꾸지 않음, r1 성능만 비교
multi = [r for r in rows if r['shot_count'] != '1']
res['multi_shot_points'] = {k: {'n': len(g), 'r1_acc': round(sum(ok(r) for r in g) / len(g), 4) if g else None, 'gold_receiver_rate': round(sum(r['gold_role'] == 'returner' for r in g) / len(g), 4) if g else None}
                            for k, g in (('second_serve_context', [r for r in multi if r['context'].startswith('second')]), ('first_serve_context', [r for r in multi if r['context'] == 'first_serve']))}
res['label_suspect_in_serve_related'] = [r['clip_id'] for r in serve_rel if r['label_status'] == 'A≠C']
# 라벨 의심 7건 수동 검토 목록
seven = [r for r in rows if r['label_status'] == 'A≠C' and r['correct'] == 'False' and r['pred_eq_C'] == 'True']
raw = {}
need = {r['match_id'] for r in seven}
for l in open(EXP / 'tennisvl-integration-20261127/meta/rallies_train.jsonl'):
    j = json.loads(l)
    if j['match_id'] in need: raw[Path(j['video']).stem] = j
with open(ROOT / 'results/manual_review_7_label_suspects.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['no', 'clip_id', 'video_path', 'shot_count', 'gold_point_winner(현 라벨)', 'gold_role', 'r1_pred_role', 'score_transition_role(C)', 'score_situation', 'AD_to_deuce_contradiction',
                                   'last_shot(주석: hitter/type/outcome)', 'score_before', 'commentary_en(주석 텍스트, 참고만)', '상태', '입력_영상 판정 득점자(서버/리시버/판단 불가)', '입력_메모'])
    for i, r in enumerate(seven, 1):
        m = raw[r['clip_id']]['meta']; ls = m['rally'][-1]
        w.writerow([i, r['clip_id'], str(R1 / 'data/clips' / f"{r['clip_id']}.mp4"), r['shot_count'], r['gold_point_winner'], r['gold_role'], r['pred_role'], r['C_score'], r['score_situation'],
                    r['AD_to_deuce_contradiction'], f"{ls['hitter']}/{ls['type']}/{ls['shot_outcome']}", json.dumps(m['score_state'].get('points_in_current_game'), ensure_ascii=False),
                    raw[r['clip_id']].get('commentary_en', '')[:300], '점수 변화와 모델이 일치 — 라벨 오류 미확정, 영상 확인 필요', '', ''])
res['manual_review_7'] = [r['clip_id'] for r in seven]
(ROOT / 'results/val_eval.json').write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False, indent=1))
