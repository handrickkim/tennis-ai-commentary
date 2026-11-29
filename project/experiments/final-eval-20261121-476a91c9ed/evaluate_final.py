"""Final re-evaluation of saved Qwen3-VL-4B outputs against the human-reviewed 18-point dataset.

* No GPU, no model loading, no new inference. Reads saved prediction files only.
* Reuses the frozen evaluator (eval-20261121-9a6374022a/evaluate_outputs.py): validated_parse, norm, WINNER, FINISH, types.
* Adds ONE strict rule applied identically to every condition: an output is "valid" only if the frozen parser finds a
  complete root JSON object AND every required schema field is present with the right type AND commentary is non-empty.
  Invalid outputs receive no credit on any metric (no partial credit from fields of a broken output).
* Oracle (gold events given to the model) results are reported in a separate table, never mixed with video-only results.
All outputs are written with mode 'x' (never overwrite).
"""
from __future__ import annotations
from collections import Counter, defaultdict
from math import comb, sqrt
from pathlib import Path
import hashlib, json, os, re, sys

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get('FINAL_EVAL_OUT', HERE))  # 시험 실행용 출력 경로(기본: 이 폴더)
PROJECT = HERE.parents[1]
EXP = PROJECT / 'experiments'
GOLD_DIR = PROJECT / 'datasets/gold-reviewed-20261121-210646-476a91c9'
GOLD = GOLD_DIR / 'tennis_commentary_reviewed.jsonl'
SOURCE_GOLD = PROJECT / 'datasets/gold-final-20261121-b49eab7142/tennis_commentary_gold_final.jsonl'
sys.path.insert(0, str(EXP / 'eval-20261121-9a6374022a'))
sys.path.insert(1, str(PROJECT / 'semiauto-commentary'))
from evaluate_outputs import validated_parse, norm, WINNER, FINISH, types  # frozen evaluator (reused, unmodified)
from xlsx_utils import create_workbook                                  # existing stdlib OOXML writer
from domain import generate_template, normalized_shot, base_shot        # final rule template (unmodified)

MAIN_REQUIRED = {'point_winner': str, 'finish_type': str, 'observed_shots': list, 'result_evidence': str,
                 'commentary': str, 'uncertain': str}
CONDITIONS = [
    # key, label, file, schema, role
    ('baseline', 'Baseline (균등 64프레임 · 기본 프롬프트)', 'eval-20261121-9a6374022a/baseline_predictions.jsonl', 'main', 'video_only_main'),
    ('improved', '프롬프트 개선 (균등 64프레임)', 'eval-20261121-9a6374022a/improved_predictions.jsonl', 'main', 'video_only_main'),
    ('endfocus', '종료 장면 집중 프레임 (기본 프롬프트)', 'endfocus-20261121-f6432a0b54/B_endfocus_predictions.jsonl', 'main', 'video_only_main'),
    ('two_stage', '2단계 관찰→해설 (최종 출력=2단계)', None, 'two_stage', 'video_only_supplementary'),
]
DUPLICATES_OF_BASELINE = ['endfocus-20261121-f6432a0b54/A_uniform_predictions.jsonl',
                          'two-stage-20261121-c3974ba983/baseline_predictions.jsonl']
LEGACY_RECORDED = {  # 기존 실험이 기록한 11개 평가(초기 검수 스냅샷 기준) → 재현 확인용
    'baseline': ('eval-20261121-9a6374022a/comparison_summary.json', 'baseline'),
    'improved': ('eval-20261121-9a6374022a/comparison_summary.json', 'improved'),
    'endfocus': ('endfocus-20261121-f6432a0b54/comparison_summary.json', 'B_endfocus'),
}
GROUPS = [('orig11', '기존 탐색용 검수 11개'), ('new7', '새로 검수한 7개'), ('all18', '전체 18개')]
ABSTAIN = {norm('확인 불가'), norm('판단불가'), norm('판단 불가')}


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- 1. final dataset gate
def verify_gold():
    rows = load_jsonl(GOLD)
    manifest = json.loads((GOLD_DIR / 'manifest.json').read_text())
    ids = [r['clip_id'] for r in rows]
    checks = {
        'export_file_hashes_match_manifest': all(sha(GOLD_DIR / f) == h for f, h in manifest['files'].items()),
        'total_18': len(rows) == 18,
        'clip_id_unique': len(set(ids)) == len(ids),
        'reviewed_18': sum(r['commentary_reviewed'] is True for r in rows) == 18,
        'no_draft': not any(r['final_commentary_is_draft'] for r in rows),
        'no_open_event_issues': sum(r['open_event_issue_count'] for r in rows) == 0
                                 and not any(i['status'] == 'open' for r in rows for i in r['event_issues']),
    }
    by = {r['clip_id']: r for r in rows}
    m05 = by.get('M01_P05', {})
    checks['M01_P05_override_applied'] = (m05.get('provenance', {}).get('events') == 'human_event_override'
                                          and m05['shot_sequence'][3]['shot'] == '백핸드 크로스 패싱샷 위너'
                                          and m05['point_winner'] == '아래쪽' and m05['finish_type'] == '위너' and m05['shot_count'] == 4)
    checks['M01_P05_history_preserved'] = (m05['provenance']['original_events']['shot_sequence'][3]['shot'] == '백핸드 크로스 앵글샷 위너'
                                           and len(m05['event_override']['history']) >= 1
                                           and m05['event_override']['history'][-1]['video_rechecked_and_approved'] is True)
    source = {r['clip_id']: r for r in load_jsonl(SOURCE_GOLD)}
    event_keys = ('server_position', 'receiver_position', 'point_winner', 'finish_type', 'shot_count', 'shot_sequence')
    changed = sorted(c for c in source if any(source[c].get(k) != by[c].get(k) for k in event_keys))
    checks['only_M01_P05_events_differ_from_source'] = changed == ['M01_P05']
    checks['source_dataset_sha_matches_manifest'] = sha(SOURCE_GOLD) == manifest['source_dataset_sha256']
    failed = [k for k, v in checks.items() if not v]
    return rows, {'dataset': str(GOLD_DIR), 'jsonl_sha256': sha(GOLD), 'manifest_created_at': manifest['created_at'],
                  'checks': checks, 'passed': not failed, 'failed': failed, 'event_changes_vs_source': changed,
                  'group_ids': {'orig11': [r['clip_id'] for r in rows if r['provenance']['original_commentary_reviewed']],
                                'new7': [r['clip_id'] for r in rows if not r['provenance']['original_commentary_reviewed']]}}


# ---------------------------------------------------------------- 2. strict validity
def strict_main(output):
    parsed = validated_parse(output or '')
    if parsed is None:
        return None, ['unparseable_or_truncated_json']
    reasons = [f'missing_{k}' for k in MAIN_REQUIRED if k not in parsed]
    reasons += [f'wrong_type_{k}' for k, t in MAIN_REQUIRED.items() if k in parsed and not isinstance(parsed[k], t)]
    if isinstance(parsed.get('commentary'), str) and not parsed['commentary'].strip():
        reasons.append('empty_commentary')
    if isinstance(parsed.get('observed_shots'), list) and not all(isinstance(e, dict) for e in parsed['observed_shots']):
        reasons.append('observed_shots_item_not_object')
    return (parsed if not reasons else None), reasons


def strict_stage1(output):
    parsed = validated_parse(output or '')
    if parsed is None:
        return None, ['unparseable_or_truncated_json']
    req = {'server_position': str, 'observed_shots': list, 'finish_type': str, 'point_winner': str, 'uncertainty': str}
    reasons = [f'missing_{k}' for k in list(req) + ['last_shot', 'confirmed_rally_shot_count'] if k not in parsed]
    reasons += [f'wrong_type_{k}' for k, t in req.items() if k in parsed and not isinstance(parsed[k], t)]
    return (parsed if not reasons else None), reasons


def classify(raw, mapping, gold):
    if raw is None:
        return None, 'invalid_output'
    value = mapping.get(norm(raw))
    if value is None:
        return None, 'abstain' if norm(raw) in ABSTAIN else 'unrecognized'
    return value, 'correct' if value == gold else 'incorrect'


def score_clip(gold, parsed, reasons, meta):
    gw, gf = WINNER.get(norm(gold['point_winner'])), FINISH.get(norm(gold['finish_type']))
    ref_types = set().union(*(types(s.get('shot', '')) for s in gold['shot_sequence']))
    valid = parsed is not None
    pw, wstat = classify(parsed.get('point_winner') if valid else None, WINNER, gw)
    pf, fstat = classify(parsed.get('finish_type') if valid else None, FINISH, gf)
    pred_types = set()
    if valid:
        for e in parsed['observed_shots']:
            pred_types |= types(e.get('shot', '') if isinstance(e, dict) else e, True)
    tp, fp, fn = len(ref_types & pred_types), len(pred_types - ref_types), len(ref_types - pred_types)
    return {'clip_id': gold['clip_id'], 'valid_output': valid, 'invalid_reasons': reasons,
            'reached_token_limit': bool(meta.get('reached_token_limit')), 'ended_with_eos': bool(meta.get('ended_with_eos')),
            'gold_winner': gw, 'pred_winner': pw, 'raw_pred_winner': parsed.get('point_winner') if valid else None, 'winner_status': wstat,
            'gold_finish': gf, 'pred_finish': pf, 'raw_pred_finish': parsed.get('finish_type') if valid else None, 'finish_status': fstat,
            'reference_types': sorted(ref_types), 'predicted_types': sorted(pred_types), 'type_tp': tp, 'type_fp': fp, 'type_fn': fn,
            'hallucinated_types': sorted(pred_types - ref_types), 'missed_types': sorted(ref_types - pred_types),
            'commentary_excerpt': (parsed.get('commentary') or '')[:160] if valid else None}


def wilson(k, n, z=1.959964):
    if n == 0:
        return None
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 4), round(min(1, c + h), 4)]


def aggregate(items):
    n = len(items)
    out = {'n': n, 'valid_outputs': sum(i['valid_output'] for i in items)}
    out['valid_rate'] = out['valid_outputs'] / n if n else None
    for key in ('winner', 'finish'):
        st = Counter(i[f'{key}_status'] for i in items)
        correct = st['correct']
        valid_n = out['valid_outputs']
        out[key] = {'correct': correct, 'n': n, 'accuracy': correct / n if n else None, 'wilson95': wilson(correct, n),
                    'incorrect': st['incorrect'], 'abstain': st['abstain'], 'unrecognized': st['unrecognized'],
                    'invalid_output': st['invalid_output'],
                    'accuracy_among_valid': correct / valid_n if valid_n else None,
                    'confusion': dict(Counter(f"{i[f'gold_{key}']} -> {i[f'pred_{key}'] if i[f'{key}_status'] in ('correct', 'incorrect') else i[f'{key}_status']}" for i in items))}
    tp, fp, fn = (sum(i[k] for i in items) for k in ('type_tp', 'type_fp', 'type_fn'))
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    per = []
    for i in items:
        pp = i['type_tp'] / (i['type_tp'] + i['type_fp']) if i['type_tp'] + i['type_fp'] else 0.0
        rr = i['type_tp'] / (i['type_tp'] + i['type_fn']) if i['type_tp'] + i['type_fn'] else 0.0
        per.append(2 * pp * rr / (pp + rr) if pp + rr else 0.0)
    out['shot_types'] = {'tp': tp, 'fp': fp, 'fn': fn, 'micro_precision': p, 'micro_recall': r,
                         'micro_f1': 2 * p * r / (p + r) if p + r else 0.0, 'macro_f1': sum(per) / n if n else None,
                         'note': '주요 타구 "종류 집합" 일치(서브/포핸드/백핸드/발리/스매시/슬라이스/로브/드롭샷). 프레임 정렬된 개별 타구 인식 정확도가 아님'}
    return out


def legacy_reproduce(cond_key, preds):
    """기존 평가기 규칙(파싱만, 필드 검증 없음) + 초기 검수 스냅샷 11개로 기존 기록 수치를 재현한다."""
    snap = [g for g in load_jsonl(EXP / 'eval-20261121-9a6374022a/dataset-snapshot.jsonl') if g['commentary_reviewed'] is True]
    wc = fc = tp = fp = fn = 0
    for g in snap:
        p = validated_parse(preds[g['clip_id']].get('output', '')) or {}
        wc += WINNER.get(norm(p.get('point_winner'))) == WINNER.get(norm(g['point_winner'])) and p.get('point_winner') is not None and WINNER.get(norm(p.get('point_winner'))) is not None
        fc += FINISH.get(norm(p.get('finish_type'))) == FINISH.get(norm(g['finish_type'])) and FINISH.get(norm(p.get('finish_type'))) is not None
        ref = set().union(*(types(s.get('shot', '')) for s in g['shot_sequence']))
        ev = p.get('observed_shots', []); ev = ev if isinstance(ev, list) else []
        pr = set()
        for e in ev:
            pr |= types(e.get('shot', '') if isinstance(e, dict) else e, True)
        tp += len(ref & pr); fp += len(pr - ref); fn += len(ref - pr)
    pr_ = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
    mine = {'winner_correct': wc, 'finish_correct': fc, 'micro_f1': round(2 * pr_ * rc / (pr_ + rc) if pr_ + rc else 0, 6)}
    path, key = LEGACY_RECORDED[cond_key]
    rec = json.loads((EXP / path).read_text())[key]
    recorded = {'winner_correct': rec['winner']['correct'], 'finish_correct': rec['finish']['correct'],
                'micro_f1': round(rec['shot_type_set']['micro_f1'], 6)}
    return {'reproduced': mine, 'recorded_in_experiment': recorded, 'match': mine == recorded}


def paired_exact(a_items, b_items, key):
    """같은 포인트 쌍 비교(정확 이항 부호 검정, 양측). b=기준만 정답, c=비교만 정답."""
    a = {i['clip_id']: i[f'{key}_status'] == 'correct' for i in a_items}
    b = {i['clip_id']: i[f'{key}_status'] == 'correct' for i in b_items}
    only_base = sum(a[c] and not b[c] for c in a); only_other = sum(b[c] and not a[c] for c in a)
    n = only_base + only_other
    p = min(1.0, 2 * sum(comb(n, k) for k in range(0, min(only_base, only_other) + 1)) / 2 ** n) if n else 1.0
    return {'baseline_only_correct': only_base, 'other_only_correct': only_other, 'exact_two_sided_p': round(p, 4)}


# ---------------------------------------------------------------- 4. final template consistency
def template_checks(rows):
    out = []
    for r in rows:
        t = generate_template(r); text = t['text']; seq = r['shot_sequence']; fin = r['finish_type']; win = r['point_winner']
        ending = t['statements'][-1]['text'] if t['statements'] else text
        df = fin == '더블폴트'
        last = seq[-1]; actor = last.get('player_position'); shot = base_shot(last.get('shot'))
        long_expected = (not df) and isinstance(r.get('shot_count'), int) and r['shot_count'] >= 10
        finish_phrase = {'위너': '위너로 득점', '아웃': '아웃되면서', '네트 실수': '네트에 걸리면서', '더블폴트': '더블폴트로'}[fin]
        if df:
            last_ok = f"{r['server_position']} 선수의 첫 번째 서브에 이어 두 번째 서브도 폴트" in text
        elif fin == '위너':
            last_ok = f"{actor} 선수가 {r['shot_count']}구째 {shot} 위너" in ending
        else:
            last_ok = f'{actor} 선수의 {shot}' in ending
        checks = {
            'no_validation_issue': not t['validation']['errors'] and not t['validation']['warnings'],
            'matches_exported_template': text == r['template_commentary'],
            'final_commentary_is_template': r['final_commentary'] == text,
            'winner': f'{win} 선수가 득점' in ending or (fin == '위너' and ending.startswith(('긴 랠리 끝에 ' + win, win)) and '득점' in ending),
            'finish_type': finish_phrase in ending,
            'last_shot_and_actor': last_ok,
            'long_rally_phrase': ('긴 랠리 끝에' in text) == long_expected,
            'double_fault_handling': (('랠리 없이' in text and '긴 랠리' not in text) if df else ('더블폴트' not in text)),
        }
        out.append({'clip_id': r['clip_id'], 'group': 'orig11' if r['provenance']['original_commentary_reviewed'] else 'new7',
                    'finish_type': fin, 'shot_count': r.get('shot_count'), 'long_expected': long_expected,
                    'template': text, 'checks': checks, 'all_pass': all(checks.values())})
    return out


def excerpt(text, n=110):
    text = re.sub(r'\s+', ' ', text or '').strip()
    return text if len(text) <= n else text[:n] + '…'


def main():
    rows, gate = verify_gold()
    if not gate['passed']:
        print(json.dumps(gate, ensure_ascii=False, indent=2))
        raise SystemExit('최종 데이터셋 검증 실패: 평가를 진행하지 않습니다 → ' + ', '.join(gate['failed']))
    gold = {r['clip_id']: r for r in rows}
    group_of = {c: g for g, ids in gate['group_ids'].items() for c in ids}

    preds, per_clip, provenance = {}, {}, {}
    for key, label, path, schema, role in CONDITIONS:
        if schema == 'main':
            recs = {r['clip_id']: r for r in load_jsonl(EXP / path)}
            assert set(recs) == set(gold), key
            preds[key] = recs; provenance[key] = {'file': path, 'sha256': sha(EXP / path),
                                                   'prompt_sha256': sorted({r['prompt_sha256'] for r in recs.values()})}
            items = []
            for cid in gold:
                r = recs[cid]
                parsed, reasons = strict_main(r.get('output', '')) if r.get('status') == 'success' else (None, ['inference_not_success'])
                items.append(score_clip(gold[cid], parsed, reasons, r.get('generation_stats', {})))
        else:
            s1p, s2p = 'two-stage-20261121-c3974ba983/stage1_predictions.jsonl', 'two-stage-20261121-c3974ba983/stage2_predictions.jsonl'
            s1 = {r['clip_id']: r for r in load_jsonl(EXP / s1p)}; s2 = {r['clip_id']: r for r in load_jsonl(EXP / s2p)}
            provenance[key] = {'files': [s1p, s2p], 'sha256': [sha(EXP / s1p), sha(EXP / s2p)]}
            items, stage1_items = [], []
            for cid in gold:
                p1, r1 = strict_stage1(s1[cid].get('output', ''))
                p2, r2 = strict_main(s2[cid].get('output', ''))
                reasons = [f'stage1:{x}' for x in r1] + [f'stage2:{x}' for x in r2]
                items.append(score_clip(gold[cid], p2 if (p1 is not None and p2 is not None) else None, reasons, s2[cid].get('generation_stats', {})))
                stage1_items.append(score_clip(gold[cid], p1, r1, s1[cid].get('generation_stats', {})))
            per_clip['two_stage_stage1_only'] = stage1_items
            preds[key] = s2  # 대표 사례에 2단계 최종 출력 원문을 보여 주기 위함(평가는 위 규칙대로)
        per_clip[key] = items

    duplicate_check = {p: sha256_outputs(EXP / p) == sha256_outputs(EXP / CONDITIONS[0][2]) for p in DUPLICATES_OF_BASELINE}

    metrics = {}
    for key in per_clip:
        metrics[key] = {g: aggregate([i for i in per_clip[key] if g == 'all18' or group_of[i['clip_id']] == g]) for g, _ in GROUPS}
    paired = {k: {g: {m: paired_exact([i for i in per_clip['baseline'] if g == 'all18' or group_of[i['clip_id']] == g],
                                       [i for i in per_clip[k] if g == 'all18' or group_of[i['clip_id']] == g], m)
                      for m in ('winner', 'finish')} for g, _ in GROUPS} for k in ('improved', 'endfocus', 'two_stage')}
    legacy = {k: legacy_reproduce(k, preds[k]) for k in LEGACY_RECORDED}
    # 조건별 예측 분포(전체 18개): 한 가지 답으로 쏠렸는지 확인 → 정확도 차이가 인식인지 편향인지 해석
    distribution = {k: {'winner': dict(Counter(i['pred_winner'] if i['valid_output'] and i['pred_winner'] else ('비정상 출력' if not i['valid_output'] else '회피/형식외') for i in per_clip[k])),
                        'finish': dict(Counter(i['pred_finish'] if i['valid_output'] and i['pred_finish'] else ('비정상 출력' if not i['valid_output'] else '회피/형식외') for i in per_clip[k]))}
                    for k in per_clip}
    # 상수 응답 기준(모델 없이 한 가지만 답할 때). 2지선다·불균형 분포에서 모델 수치를 해석하기 위한 참고선
    constant = {}
    for g, _ in GROUPS:
        ids = [c for c in gold if g == 'all18' or group_of[c] == g]
        constant[g] = {'n': len(ids), 'always_top_winner': sum(gold[c]['point_winner'] == '위쪽' for c in ids),
                       'always_bottom_winner': sum(gold[c]['point_winner'] == '아래쪽' for c in ids),
                       'always_winner_finish': sum(gold[c]['finish_type'] == '위너' for c in ids),
                       'finish_distribution': dict(Counter(gold[c]['finish_type'] for c in ids))}

    # error taxonomy
    errors = defaultdict(lambda: defaultdict(list))
    for key in [c[0] for c in CONDITIONS]:
        for i in per_clip[key]:
            if not i['valid_output']:
                tag = '출력 비정상: 토큰 한도에서 잘림(반복 생성)' if i['reached_token_limit'] and 'unparseable_or_truncated_json' in ''.join(i['invalid_reasons']) \
                    else ('출력 비정상: 빈 해설/필수 필드 누락' if any('empty_commentary' in x or 'missing_' in x for x in i['invalid_reasons'])
                          else '출력 비정상: JSON 파싱 실패')
                errors[key][tag].append(i['clip_id']); continue
            if i['winner_status'] == 'incorrect':
                errors[key]['득점 선수 반대로 판단'].append(i['clip_id'])
            elif i['winner_status'] in ('abstain', 'unrecognized'):
                errors[key]['득점 선수 판단 회피/형식 외 값'].append(i['clip_id'])
            if i['finish_status'] == 'incorrect':
                errors[key][f"종료 방식 오분류: {i['gold_finish']}→{i['pred_finish']}"].append(i['clip_id'])
            elif i['finish_status'] in ('abstain', 'unrecognized'):
                errors[key]['종료 방식 판단 회피/형식 외 값'].append(i['clip_id'])
            if i['hallucinated_types']:
                errors[key]['정답에 없는 타구 종류 생성'].append(i['clip_id'])
            if i['missed_types']:
                errors[key]['정답 타구 종류 누락'].append(i['clip_id'])
    errors = {k: {t: v for t, v in sorted(d.items(), key=lambda x: -len(x[1]))} for k, d in errors.items()}

    oracle = oracle_table(gold)
    tmpl = template_checks(rows)
    tmpl_summary = {g: {name: sum(t['checks'][name] for t in tmpl if g == 'all18' or t['group'] == g)
                        for name in tmpl[0]['checks']} | {'n': sum(1 for t in tmpl if g == 'all18' or t['group'] == g),
                                                          'all_pass': sum(t['all_pass'] for t in tmpl if g == 'all18' or t['group'] == g)}
                    for g, _ in GROUPS}
    cases = representative_cases(per_clip, preds, gold)

    result = {'created_for': '최종 검수 18개 기준 기존 Qwen3-VL-4B 출력 재평가 (GPU 추론 없음)',
              'gold_gate': gate, 'evaluator_reused': {'file': 'experiments/eval-20261121-9a6374022a/evaluate_outputs.py',
                                                      'sha256': sha(EXP / 'eval-20261121-9a6374022a/evaluate_outputs.py'),
                                                      'functions': ['validated_parse', 'norm', 'WINNER', 'FINISH', 'types']},
              'strict_rule': '완결된 루트 JSON(기존 파서, 잘린 JSON 복구 없음) + 스키마 필수 필드 6개 존재·타입 일치 + 비어 있지 않은 commentary. '
                             '2단계는 1단계 관찰 스키마와 2단계 최종 스키마가 모두 정상이어야 정상. 비정상 출력은 모든 지표에서 오답 처리.',
              'conditions': {k: {'label': l, 'role': role, **provenance[k]} for k, l, _, _, role in CONDITIONS},
              'baseline_duplicates_identical_outputs': duplicate_check,
              'legacy_evaluator_reproduction_11': legacy,
              'metrics': metrics, 'constant_answer_reference': constant, 'prediction_distribution_all18': distribution, 'paired_vs_baseline': paired, 'error_taxonomy': errors,
              'oracle_separate': oracle, 'template_consistency': {'summary': tmpl_summary, 'per_clip': tmpl},
              'representative_failures': cases,
              'excluded': {'natural-language-20261121-1890c97123': '2개 영상·자유 문장 출력(구조화 필드 없음)으로 정확도 표에서 제외, 정성 참고만'}}
    write_outputs(result, per_clip, group_of)


def sha256_outputs(path):
    rows = sorted(load_jsonl(path), key=lambda r: r['clip_id'])
    return hashlib.sha256(json.dumps([(r['clip_id'], r['output']) for r in rows], ensure_ascii=False).encode()).hexdigest()


def oracle_table(gold):
    base = EXP / 'oracle-events-20261121-c0ea871615'
    a = json.loads((base / 'text_event_assessment.json').read_text())
    snap = {r['clip_id']: r for r in load_jsonl(SOURCE_GOLD)}
    keys = ('server_position', 'point_winner', 'finish_type', 'shot_sequence', 'shot_count')
    rows = []
    for r in a['reviews']:
        rows.append({'clip_id': r['clip_id'], 'condition': r['condition'], 'winner_correct': r['winner_correct'],
                     'finish_type_term_match': r.get('finish_type_term_match'), 'ending_description_faithful': r['ending_description_faithful'],
                     'shot_flow': r['shot_flow'], 'overall': r.get('overall'),
                     'final_gold_events_same_as_assessed': all(gold[r['clip_id']][k] == snap[r['clip_id']][k] for k in keys)})
    summ = {}
    for cond in ('A_events_text', 'B_events_video'):
        sub = [x for x in rows if x['condition'] == cond]
        summ[cond] = {'n': len(sub), 'winner_correct': sum(x['winner_correct'] is True for x in sub),
                      'ending_faithful': sum(x['ending_description_faithful'] is True for x in sub),
                      'shot_flow_fully_correct': sum(x['shot_flow'].startswith('correct') for x in sub)}
    return {'experiment_type': a['experiment_type'], 'method': a['method'], 'human_caption_review_status': a.get('human_caption_review_status'),
            'warning': '정답 이벤트를 모델에 제공한 조건. 영상만으로 인식한 성능이 아니며 영상-only 정확도 표와 합치지 않음. 기존 AI 보조 문장 대조 평가를 재사용(3개 포인트 모두 최종 정답에서 이벤트 변경 없음 확인).',
            'summary': summ, 'rows': rows}


def representative_cases(per_clip, preds, gold):
    picks = []
    def add(cond, cid, kind, why):
        item = next(i for i in per_clip[cond] if i['clip_id'] == cid)
        raw = preds[cond][cid]['output'] if cond in preds else ''
        picks.append({'condition': cond, 'clip_id': cid, 'type': kind, 'why': why,
                      'gold': f"득점 {gold[cid]['point_winner']} · {gold[cid]['finish_type']} · " + (f"{gold[cid]['shot_count']}구" if gold[cid].get('shot_count') else '서브 2회'),
                      'prediction': f"득점 {item['raw_pred_winner']} · 종료 {item['raw_pred_finish']}" if item['valid_output'] else '비정상 출력: ' + ', '.join(item['invalid_reasons']),
                      'output_head': excerpt(raw[:300]) or '(빈 출력)', 'output_tail': excerpt(raw[-140:], 140) if item['reached_token_limit'] else ''})
    def first(cond, pred):
        return next((i['clip_id'] for i in per_clip[cond] if pred(i)), None)
    c = first('baseline', lambda i: i['reached_token_limit'] and not i['valid_output'])
    if c: add('baseline', c, '출력 비정상(반복 생성으로 토큰 한도 도달)', '같은 문장을 반복하다 JSON을 닫지 못함 → 잘린 JSON은 복구하지 않고 오답 처리')
    c = first('endfocus', lambda i: not i['valid_output'])
    if c: add('endfocus', c, '출력 비정상(반복 생성)', '종료 장면 집중 입력에서도 같은 단어 반복으로 JSON 미완결')
    c = first('improved', lambda i: i['pred_finish'] == '더블폴트' and i['gold_finish'] != '더블폴트')
    if c:
        n = sum(i['pred_finish'] == '더블폴트' for i in per_clip['improved'])
        add('improved', c, '종료 방식 편향(더블폴트 과다)', f'프롬프트 개선 조건은 18개 중 {n}개를 더블폴트로 답함 (추정 원인: 프롬프트의 더블폴트 판단 지시 문구에 끌려감)')
    c = first('baseline', lambda i: i['gold_finish'] in ('네트 실수', '아웃') and i['pred_finish'] == '위너')
    if c: add('baseline', c, '종료 방식 편향(실수를 위너로)', '상대 실수로 끝난 포인트를 위너로 판단 → 득점 원인 구분 실패')
    c = first('baseline', lambda i: i['gold_finish'] == '더블폴트')
    if c: add('baseline', c, '더블폴트 인식 실패', '두 번의 서브 폴트를 랠리/위너로 서술')
    c = first('baseline', lambda i: i['winner_status'] == 'incorrect' and i['finish_status'] == 'correct')
    if c: add('baseline', c, '득점 선수 반대(종료 유형은 맞음)', '위쪽/아래쪽 선수 구분 또는 득점 주체 판단 오류')
    c = first('two_stage', lambda i: not i['valid_output'])
    if c:
        add('two_stage', c, '2단계 해설 빈 문자열', '2단계 출력 commentary=""·결과 필드 누락 → 실행 성공이어도 유효 해설 0/18')
    return picks


# ---------------------------------------------------------------- 5. outputs
def pct(x):
    return '—' if x is None else f'{x * 100:.1f}%'


def write_outputs(result, per_clip, group_of):
    labels = {k: l for k, l, *_ in CONDITIONS}; labels['two_stage_stage1_only'] = '(참고) 2단계 중 1단계 관찰만'
    M = result['metrics']
    (OUT / 'final_metrics.json').open('x', encoding='utf-8').write(json.dumps(result, ensure_ascii=False, indent=2))
    with (OUT / 'per_clip_results.jsonl').open('x', encoding='utf-8') as f:
        for key, items in per_clip.items():
            for i in items:
                f.write(json.dumps({'condition': key, 'group': group_of[i['clip_id']], **i}, ensure_ascii=False) + '\n')

    # ----- Excel
    head = ['조건', '역할', '그룹', 'N', '정상 출력', '정상 출력 비율', '득점 정답', '득점 정확도', '득점 95% CI', '득점 반대', '득점 회피/형식외', '득점 비정상출력',
            '종료 정답', '종료 정확도', '종료 95% CI', '종료 오답', '종료 회피/형식외', '종료 비정상출력', '타구 TP', '타구 FP', '타구 FN', '타구 micro P', '타구 micro R', '타구 micro F1', '타구 macro F1']
    table = [head]
    for key in M:
        role = result['conditions'].get(key, {}).get('role', 'video_only_reference')
        for g, gl in GROUPS:
            m = M[key][g]; w = m['winner']; fi = m['finish']; s = m['shot_types']
            table.append([labels[key], role, gl, m['n'], m['valid_outputs'], round(m['valid_rate'], 4), w['correct'], round(w['accuracy'], 4), str(w['wilson95']),
                          w['incorrect'], w['abstain'] + w['unrecognized'], w['invalid_output'], fi['correct'], round(fi['accuracy'], 4), str(fi['wilson95']),
                          fi['incorrect'], fi['abstain'] + fi['unrecognized'], fi['invalid_output'], s['tp'], s['fp'], s['fn'],
                          round(s['micro_precision'], 4), round(s['micro_recall'], 4), round(s['micro_f1'], 4), round(s['macro_f1'], 4)])
    clip_rows = [['조건', 'clip_id', '그룹', '정상 출력', '비정상 사유', '토큰 한도', '정답 득점', '예측 득점(원문)', '득점 판정', '정답 종료', '예측 종료(원문)', '종료 판정',
                  '정답 타구 종류', '예측 타구 종류', '생성(오류) 종류', '누락 종류', '해설 앞부분']]
    for key, items in per_clip.items():
        for i in items:
            clip_rows.append([labels[key], i['clip_id'], dict(GROUPS)[group_of[i['clip_id']]], 'O' if i['valid_output'] else 'X', ', '.join(i['invalid_reasons']),
                              'O' if i['reached_token_limit'] else '', i['gold_winner'], i['raw_pred_winner'] or '', i['winner_status'], i['gold_finish'],
                              i['raw_pred_finish'] or '', i['finish_status'], ', '.join(i['reference_types']), ', '.join(i['predicted_types']),
                              ', '.join(i['hallucinated_types']), ', '.join(i['missed_types']), i['commentary_excerpt'] or ''])
    err_rows = [['조건', '오류 유형', '포인트 수', 'clip_id']]
    for key, d in result['error_taxonomy'].items():
        for t, ids in d.items():
            err_rows.append([labels[key], t, len(ids), ', '.join(ids)])
    case_rows = [['조건', 'clip_id', '유형', '정답', '예측', '설명', '출력 앞부분', '출력 끝부분']]
    for c in result['representative_failures']:
        case_rows.append([labels[c['condition']], c['clip_id'], c['type'], c['gold'], c['prediction'], c['why'], c['output_head'], c['output_tail']])
    t_rows = [['clip_id', '그룹', '종료 방식', '타구 수', '긴 랠리 기대'] + list(result['template_consistency']['per_clip'][0]['checks']) + ['전체 통과', '템플릿 해설']]
    for t in result['template_consistency']['per_clip']:
        t_rows.append([t['clip_id'], dict(GROUPS)[t['group']], t['finish_type'], t['shot_count'] if t['shot_count'] is not None else '서브 2회',
                       'O' if t['long_expected'] else '', *['O' if v else 'X' for v in t['checks'].values()], 'O' if t['all_pass'] else 'X', t['template']])
    o = result['oracle_separate']
    o_rows = [['clip_id', '조건', '득점 주체 일치', '종료 유형 표현 일치', '종료 서술 정합', '타구 흐름', '종합', '최종 정답 이벤트 동일']]
    for r in o['rows']:
        o_rows.append([r['clip_id'], r['condition'], str(r['winner_correct']), str(r['finish_type_term_match']), str(r['ending_description_faithful']),
                       r['shot_flow'], r['overall'] or '', 'O' if r['final_gold_events_same_as_assessed'] else 'X'])
    gate = result['gold_gate']
    v_rows = [['검증 항목', '결과']] + [[k, 'PASS' if v else 'FAIL'] for k, v in gate['checks'].items()] + \
             [['기존 평가기 재현: ' + k, ('일치 ' if v['match'] else '불일치 ') + json.dumps(v['reproduced'], ensure_ascii=False)] for k, v in result['legacy_evaluator_reproduction_11'].items()] + \
             [['Baseline 중복 파일 동일: ' + k, 'O' if v else 'X'] for k, v in result['baseline_duplicates_identical_outputs'].items()] + \
             [['정답 데이터셋', gate['dataset']], ['정답 JSONL sha256', gate['jsonl_sha256']], ['엄격 규칙', result['strict_rule']]]
    pair_rows = [['비교 조건', '그룹', '항목', 'Baseline만 정답', '비교 조건만 정답', '정확 부호검정 p(양측)']]
    for k, d in result['paired_vs_baseline'].items():
        for g, gl in GROUPS:
            for m in ('winner', 'finish'):
                x = d[g][m]; pair_rows.append([labels[k], gl, '득점' if m == 'winner' else '종료', x['baseline_only_correct'], x['other_only_correct'], x['exact_two_sided_p']])
    C = result['constant_answer_reference']
    c_rows = [['그룹', 'N', "득점 '항상 위쪽'", "득점 '항상 아래쪽'", "종료 '항상 위너'", '종료 분포']]
    for g, gl in GROUPS:
        c = C[g]; c_rows.append([gl, c['n'], c['always_top_winner'], c['always_bottom_winner'], c['always_winner_finish'], json.dumps(c['finish_distribution'], ensure_ascii=False)])
    D = result['prediction_distribution_all18']
    d_rows = [['조건', '항목', '예측 분포(전체 18개)']]
    for k in D:
        for m in ('winner', 'finish'):
            d_rows.append([labels[k], '득점' if m == 'winner' else '종료', json.dumps(D[k][m], ensure_ascii=False)])
    sheets = [{'name': '성능표(영상만)', 'rows': table, 'widths': [30, 22, 18, 5] + [10] * 21, 'freeze_cols': 3, 'row_height': 20},
              {'name': '포인트별', 'rows': clip_rows, 'widths': [30, 10, 18, 8, 34, 8, 8, 12, 14, 9, 12, 14, 26, 26, 18, 18, 60], 'freeze_cols': 2, 'row_height': 30},
              {'name': '오류유형', 'rows': err_rows, 'widths': [30, 36, 9, 80], 'row_height': 20},
              {'name': '대표실패사례', 'rows': case_rows, 'widths': [26, 10, 28, 24, 30, 50, 60, 50]},
              {'name': '예측분포', 'rows': d_rows, 'widths': [34, 8, 80], 'row_height': 20},
              {'name': '상수응답기준', 'rows': c_rows, 'widths': [18, 5, 14, 14, 14, 50], 'row_height': 20},
              {'name': 'Baseline대비', 'rows': pair_rows, 'widths': [30, 18, 8, 12, 14, 14], 'row_height': 20},
              {'name': '템플릿정합성', 'rows': t_rows, 'widths': [10, 16, 9, 7, 9] + [11] * 8 + [8, 80]},
              {'name': 'Oracle(별도)', 'rows': o_rows, 'widths': [10, 16, 10, 10, 10, 34, 50, 10]},
              {'name': '검증', 'rows': v_rows, 'widths': [44, 100], 'row_height': 24, 'filter': False}]
    create_workbook(OUT / 'final_evaluation.xlsx', sheets)

    # ----- text report & presentation summary
    def line(key, g):
        m = M[key][g]
        return (f"{labels[key]:<34} 정상출력 {m['valid_outputs']:>2}/{m['n']:<2} ({pct(m['valid_rate'])})  "
                f"득점 {m['winner']['correct']:>2}/{m['n']} ({pct(m['winner']['accuracy'])})  "
                f"종료 {m['finish']['correct']:>2}/{m['n']} ({pct(m['finish']['accuracy'])})  타구F1 {m['shot_types']['micro_f1']:.3f}")
    rep = ['테니스 AI 중계 — 최종 검수 18개 기준 Qwen3-VL-4B 재평가 보고', '2026-11-21 (Asia/Seoul) · GPU 추론/학습 없음 · 저장된 출력만 재평가', '',
           '[1] 정답 데이터셋 검증', f"  {gate['dataset']}", f"  JSONL sha256 {gate['jsonl_sha256']}"]
    rep += [f"  {'PASS' if v else 'FAIL'}  {k}" for k, v in gate['checks'].items()]
    rep += [f"  원본 대비 이벤트가 바뀐 포인트: {', '.join(gate['event_changes_vs_source'])} (4구 앵글샷→패싱샷, 득점·종료·타구 수 동일)",
            f"  그룹: 기존 11개 {', '.join(gate['group_ids']['orig11'])}", f"        새 7개 {', '.join(gate['group_ids']['new7'])}", '',
            '[2] 평가 방식', '  기존 평가기(eval-20261121-9a6374022a/evaluate_outputs.py)의 validated_parse·정규화·타구 종류 추출을 수정 없이 재사용.',
            '  엄격 규칙: ' + result['strict_rule'],
            '  기존 평가기 재현(초기 스냅샷 11개): ' + ', '.join(f"{k}={'일치' if v['match'] else '불일치'}" for k, v in result['legacy_evaluator_reproduction_11'].items()),
            '  Baseline 출력은 eval/baseline, endfocus/A_uniform, two-stage/baseline 3곳이 동일(해시 일치) → 1개 조건으로 평가.',
            '  정확도 분모는 그룹 전체 포인트 수. 판단 회피·형식 외 값·비정상 출력은 모두 정답이 아님. 95% CI는 Wilson.', '',
            '[3] 영상만 사용한 조건 성능 (Oracle 제외)']
    for g, gl in GROUPS:
        rep.append(f'  ◆ {gl}')
        rep += ['    ' + line(k, g) for k in ('baseline', 'improved', 'endfocus', 'two_stage', 'two_stage_stage1_only')]
    C = result['constant_answer_reference']
    rep += ['', '  참고 기준(모델 없이 한 가지로만 답할 때):']
    for g, gl in GROUPS:
        c = C[g]; rep.append(f"    {gl}: 득점 '항상 위쪽' {c['always_top_winner']}/{c['n']} · '항상 아래쪽' {c['always_bottom_winner']}/{c['n']} · 종료 '항상 위너' {c['always_winner_finish']}/{c['n']} ({pct(c['always_winner_finish'] / c['n'])}) · 종료 분포 {c['finish_distribution']}")
    D = result['prediction_distribution_all18']
    rep += ['', '  예측 분포(전체 18개) — 정확도 차이가 인식인지 한 답으로 쏠린 결과인지 확인:']
    for k in ('baseline', 'improved', 'endfocus', 'two_stage_stage1_only'):
        rep.append(f"    {labels[k]}: 득점 {D[k]['winner']} · 종료 {D[k]['finish']}")
    rep += ['  → 종료 방식은 모든 조건에서 사실상 한 가지 답(위너 또는 더블폴트)만 출력했다. 종료 장면 집중의 12/18은 정상 출력 17개를 모두 "위너"로 답한 결과로,',
            '    "항상 위너"(13/18)보다 낮으며 종료 유형을 구분한 증거가 아니다. 프롬프트 개선의 1/18은 18개를 모두 "더블폴트"로 답해 더블폴트 1개만 맞은 것이다.']
    rep += ['', '  Baseline 대비 쌍 비교(같은 포인트, 정확 부호검정, 전체 18개):']
    for k in ('improved', 'endfocus', 'two_stage'):
        d = result['paired_vs_baseline'][k]['all18']
        rep.append(f"    {labels[k]}: 득점 Baseline만 {d['winner']['baseline_only_correct']} / 비교만 {d['winner']['other_only_correct']} (p={d['winner']['exact_two_sided_p']}), "
                   f"종료 Baseline만 {d['finish']['baseline_only_correct']} / 비교만 {d['finish']['other_only_correct']} (p={d['finish']['exact_two_sided_p']})")
    rep += ['', '[4] 오류 유형 (포인트 수, 18개 기준)']
    for k in ('baseline', 'improved', 'endfocus', 'two_stage'):
        rep.append(f'  ◆ {labels[k]}')
        rep += [f"    {len(ids):>2}  {t}: {', '.join(ids)}" for t, ids in result['error_taxonomy'][k].items()]
    rep += ['', '[5] 대표 실패 사례']
    for c in result['representative_failures']:
        rep += [f"  - [{labels[c['condition']]}] {c['clip_id']} · {c['type']}", f"    정답: {c['gold']} / 예측: {c['prediction']}", f"    {c['why']}",
                f"    출력: {c['output_head']}" + (f"  …끝: {c['output_tail']}" if c['output_tail'] else '')]
    o = result['oracle_separate']
    rep += ['', '[6] Oracle 실험 (정답 이벤트 제공 — 영상-only 표와 분리)', '  ' + o['warning']]
    for cond, s in o['summary'].items():
        rep.append(f"  {cond}: {s['n']}개 출력 · 득점 주체 일치 {s['winner_correct']}/{s['n']} · 종료 서술 정합 {s['ending_faithful']}/{s['n']} · 타구 흐름 완전 일치 {s['shot_flow_fully_correct']}/{s['n']}")
    ts = result['template_consistency']['summary']
    rep += ['', '[7] 최종 규칙 템플릿 정합성 (이벤트→문장 일관성 검사, 영상 인식 정확도가 아님)']
    for g, gl in GROUPS:
        s = ts[g]; rep.append(f"  {gl}: 전체 통과 {s['all_pass']}/{s['n']} · " + ' · '.join(f"{k} {s[k]}/{s['n']}" for k in result['template_consistency']['per_clip'][0]['checks']))
    rep += ['', '[8] 해석 시 주의', '  - 표본이 작다(11/7/18). 조건 간 차이는 쌍 비교 p값과 신뢰구간을 함께 보고하며 통계적으로 확정된 개선으로 말하지 않는다.',
            '  - 새로 검수한 7개는 이번 앱 검수로 확정된 정답이다. 기존 11개(탐색·프롬프트 설계에 사용)와 분리해 보고했다.',
            '  - 타구 F1은 종류 집합 일치이며 개별 타구 위치·순서 인식 정확도가 아니다.',
            '  - 템플릿 100% 정합성은 "검수된 이벤트를 문장으로 옮기는 규칙이 일관된다"는 뜻이지 영상 인식 성능이 아니다.',
            '  - 자연어 실험(2개 영상·자유 문장)은 구조화 필드가 없어 정확도 표에서 제외했다.']
    (OUT / 'final_report.txt').open('x', encoding='utf-8').write('\n'.join(rep) + '\n')

    md = ['# 최종 성능 재평가 요약 (발표용)', '', '> 최종 검수 18개(기존 11 + 새로 검수 7) 기준 · 저장된 Qwen3-VL-4B 출력 재평가 · GPU 추론 없음  ',
          '> 엄격 기준: 완결 JSON + 필수 필드 + 비어 있지 않은 해설만 정상. 비정상 출력은 모든 항목 오답.', '',
          '## 영상만 사용한 조건 — 전체 18개', '', '| 조건 | 정상 출력 | 득점 선수 | 종료 방식 | 타구 종류 F1 |', '|---|---|---|---|---|']
    for k in ('baseline', 'improved', 'endfocus', 'two_stage'):
        m = M[k]['all18']
        md.append(f"| {labels[k]} | {m['valid_outputs']}/18 ({pct(m['valid_rate'])}) | {m['winner']['correct']}/18 ({pct(m['winner']['accuracy'])}) | "
                  f"{m['finish']['correct']}/18 ({pct(m['finish']['accuracy'])}) | {m['shot_types']['micro_f1']:.2f} |")
    md += ['', '## 그룹별 (득점 / 종료 / 타구 F1)', '', '| 조건 | 기존 11개 | 새 7개 | 전체 18개 |', '|---|---|---|---|']
    for k in ('baseline', 'improved', 'endfocus', 'two_stage'):
        md.append(f"| {labels[k]} | " + ' | '.join(f"{M[k][g]['winner']['correct']}/{M[k][g]['n']} · {M[k][g]['finish']['correct']}/{M[k][g]['n']} · {M[k][g]['shot_types']['micro_f1']:.2f}" for g, _ in GROUPS) + ' |')
    C = result['constant_answer_reference']
    md += ['', '| 참고: 한 가지로만 답할 때(득점은 더 많은 쪽, 종료는 위너) | ' + ' | '.join(f"득점 {max(C[g]['always_top_winner'], C[g]['always_bottom_winner'])}/{C[g]['n']} · 종료 {C[g]['always_winner_finish']}/{C[g]['n']} · —" for g, _ in GROUPS) + ' |', '',
           f"- 득점 선수는 위쪽/아래쪽 2지선다(무작위 기대 약 50%). 종료 방식은 18개 중 {C['all18']['always_winner_finish']}개가 위너라서 '항상 위너'만으로도 {pct(C['all18']['always_winner_finish'] / 18)}입니다.",
           '- 어떤 영상-only 조건도 이 단순 기준을 넘지 못했습니다(득점 최고치는 프롬프트 개선 10/18 = "항상 위쪽"과 동일).',
           f"- 예측 분포: 종료 장면 집중은 정상 출력 17개 모두 '위너', 프롬프트 개선은 18개 모두 '더블폴트', Baseline은 14개 중 13개 '위너'. "
           "→ 종료 정확도 차이는 종료 유형을 구분한 결과가 아니라 한 답으로 쏠린 결과입니다.", '',
           '## Oracle 조건 (정답 이벤트 제공 · 위 표와 별도)', '']
    for cond, s in o['summary'].items():
        md.append(f"- {cond}: {s['n']}개 출력 · 득점 주체 일치 {s['winner_correct']}/{s['n']} · 종료 서술 정합 {s['ending_faithful']}/{s['n']}")
    md += ['- 정답을 줘도 종료 원인·주체를 바꿔 쓰는 사례가 있어, 자유 문장을 최종 해설로 쓰지 않고 규칙 템플릿을 채택한 근거', '',
           '## 최종 규칙 템플릿 (이벤트→문장 정합성, 영상 인식 아님)', '',
           f"- 18개 중 {ts['all18']['all_pass']}개 전 항목 통과: 득점 선수 {ts['all18']['winner']}/18 · 종료 방식 {ts['all18']['finish_type']}/18 · 마지막 타구 {ts['all18']['last_shot_and_actor']}/18 · "
           f"긴 랠리 표현 {ts['all18']['long_rally_phrase']}/18 · 더블폴트 처리 {ts['all18']['double_fault_handling']}/18", '',
           '## 대표 실패 사례', '']
    for c in result['representative_failures']:
        md.append(f"- **{c['type']}** — {labels[c['condition']]}, {c['clip_id']}: 정답 {c['gold']} / 예측 {c['prediction']}. {c['why']}")
    md += ['', '## 발표 메시지', '',
           '1. 영상만으로 4B VLM이 득점·종료를 판단하는 정확도는 단순 기준(항상 위쪽/항상 위너) 이하이며, 종료 방식은 한 가지 답으로 쏠림. 조건 변경(프롬프트·프레임·2단계)으로 일관된 개선을 확인하지 못함.',
           '2. 출력 형식 실패(반복 생성·빈 해설)가 정확도와 별개로 큰 문제 → 엄격 기준에서 성공으로 세지 않음.',
           '3. 그래서 사람이 검수한 이벤트를 규칙 템플릿으로 해설하는 반자동 구조로 전환 → 이벤트-문장 정합성은 검사 항목 전부 통과.',
           '4. 한계: 표본 18개, 템플릿 정합성은 인식 성능이 아님, 이벤트 입력은 사람 검수에 의존.']
    (OUT / 'presentation_summary.md').open('x', encoding='utf-8').write('\n'.join(md) + '\n')
    print(json.dumps({k: {g: (M[k][g]['valid_outputs'], M[k][g]['winner']['correct'], M[k][g]['finish']['correct'], round(M[k][g]['shot_types']['micro_f1'], 3))
                          for g, _ in GROUPS} for k in M}, ensure_ascii=False))


if __name__ == '__main__':
    main()
