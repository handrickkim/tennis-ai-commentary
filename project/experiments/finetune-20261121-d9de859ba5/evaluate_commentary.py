"""Evaluate base zero-shot / base few-shot / QLoRA outputs on the 18 held-out points (4 session folds).

Automatic (deterministic) checks + AI-assisted semantic review (evaluation/manual_review.json, NOT human review).
Groups: human_style_original11 (11) / reviewed_template_new7 (7) / all18.
Reuses: frozen evaluator types() + names/scores regex (eval-20261121-9a6374022a), xlsx_utils (stdlib OOXML).
Outputs to evaluation/ with mode 'x'.
"""
from __future__ import annotations
from collections import Counter
from math import comb
from pathlib import Path
import json, re, sys
from common import ROOT, PROJECT, FOLDS, read_jsonl, sha256_file, GOLD, GOLD_SHA256

sys.path.insert(0, str(PROJECT / 'experiments/eval-20261121-9a6374022a'))
sys.path.insert(1, str(PROJECT / 'semiauto-commentary'))
from evaluate_outputs import types   # frozen shot-family extractor
from xlsx_utils import create_workbook

OUT = ROOT / 'evaluation'
SYSTEMS = [('base', '기본 모델 Zero-shot'), ('fewshot', '기본 모델 Few-shot(학습 세션 예시 2개)'), ('lora', 'QLoRA 파인튜닝')]
GROUPS = [('human_style_original11', '기존 11개 문체'), ('reviewed_template_new7', '새 7개 문체'), ('all18', '전체 18개')]
EXTRA_CLAIMS = re.compile(r'km/?h|킬로미터|시속|[0-9]+\s*(?:대|:)\s*[0-9]+|조코비치|메드베데프|알카라스|미노르|세트|게임 포인트|브레이크|관중|환호')  # evaluator regex + 경기상황 어휘
FOREIGN = re.compile(r'[぀-ヿ一-鿿]')


def chrf(hyp, ref, n=6, beta=2.0):
    hyp, ref = hyp.replace(' ', ''), ref.replace(' ', '')
    ps, rs = [], []
    for k in range(1, n + 1):
        h = Counter(hyp[i:i + k] for i in range(len(hyp) - k + 1)); r = Counter(ref[i:i + k] for i in range(len(ref) - k + 1))
        m = sum((h & r).values())
        if sum(h.values()): ps.append(m / sum(h.values()))
        if sum(r.values()): rs.append(m / sum(r.values()))
    p = sum(ps) / len(ps) if ps else 0; r = sum(rs) / len(rs) if rs else 0
    return 100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r) if p + r else 0.0


def auto_checks(row):
    text, ev = row['output'], row['events']
    count = ev.get('shot_count'); df = ev['finish_type'] == '더블폴트'
    gold_types = set().union(*(types(s.get('shot', '')) for s in ev['shot_sequence']))
    out_types = types(text)
    ordinals = [int(x) for x in re.findall(r'(\d+)\s*구째', text)]
    words = text.split()
    trigram = Counter(tuple(words[i:i + 3]) for i in range(len(words) - 2))
    loop = any(v >= 3 for v in trigram.values()) or bool(re.search(r'(\S+)(\s+\1){2,}', text))
    long_used = bool(re.search(r'긴\s*랠리(?!\s*없이)', text))
    sentences = [s for s in re.split(r'(?<=[.!?。])\s+', text.strip()) if s.strip()]
    return {'ended_with_eos': row['generation_stats']['ended_with_eos'], 'reached_token_limit': row['generation_stats']['reached_token_limit'],
            'generated_tokens': row['generation_stats']['generated_tokens'], 'sentences': len(sentences),
            'foreign_script': bool(FOREIGN.search(text)), 'repetition_loop_auto': loop,
            'shot_types_not_in_events': sorted(out_types - gold_types),
            'wrong_ordinal': [o for o in ordinals if df or o != count],
            'long_rally_rule_violation': long_used and (df or not isinstance(count, int) or count < 10),
            'extra_claims': sorted(set(EXTRA_CLAIMS.findall(text))),
            'chrf_vs_reference': round(chrf(text, row['reference']), 2)}


def sign_test(a, b):
    only_a = sum(x and not y for x, y in zip(a, b)); only_b = sum(y and not x for x, y in zip(a, b)); n = only_a + only_b
    p = min(1.0, 2 * sum(comb(n, k) for k in range(0, min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0
    return {'only_first_correct': only_a, 'only_second_correct': only_b, 'exact_two_sided_p': round(p, 4)}


def main():
    if sha256_file(GOLD) != GOLD_SHA256:
        raise SystemExit('정답 데이터셋 해시 불일치')
    preds = [r for f in FOLDS for r in read_jsonl(ROOT / 'predictions' / f'{f}.jsonl')]
    review = {(i['clip_id'], i['system']): i for i in json.loads((OUT / 'manual_review.json').read_text())['items']}
    assert len(preds) == 54 and set(review) == {(r['clip_id'], r['system']) for r in preds}
    train_targets = {f: [e['target'] for e in read_jsonl(ROOT / 'data' / f / 'train.jsonl')] for f in FOLDS}
    rows = []
    for r in preds:
        a = auto_checks(r); m = review[(r['clip_id'], r['system'])]
        nearest_train = max(chrf(r['output'], t) for t in train_targets[r['fold']])
        composite = (m['winner'] == 'correct' and m['finish'] == 'correct' and m['last_actor'] == 'correct'
                     and not m['unsupported'] and m['normal'])
        rows.append({**{k: r[k] for k in ('fold', 'clip_id', 'system', 'target_style', 'output', 'reference', 'input_tokens')},
                     'auto': a, 'review': m, 'chrf_nearest_train_target': round(nearest_train, 2), 'all_facts_correct': composite})
    by = lambda sys_, g: [x for x in rows if x['system'] == sys_ and (g == 'all18' or x['target_style'] == g)]

    def summarize(items):
        n = len(items); R = [x['review'] for x in items]; A = [x['auto'] for x in items]
        rate = lambda k: sum(k(x) for x in items) / n
        return {'n': n,
                'winner_correct': sum(m['winner'] == 'correct' for m in R), 'winner_breakdown': dict(Counter(m['winner'] for m in R)),
                'finish_correct': sum(m['finish'] == 'correct' for m in R),
                'last_actor_correct': sum(m['last_actor'] == 'correct' for m in R),
                'last_actor_and_shot_correct': sum(m['last_actor'] == 'correct' and m['last_shot'] in ('correct', 'na') for m in R),
                'unsupported_outputs': sum(bool(m['unsupported']) for m in R),
                'normal_outputs': sum(m['normal'] for m in R), 'repetition_outputs': sum(m['repetition'] for m in R),
                'naturalness_mean': round(sum(m['naturalness'] for m in R) / n, 2),
                'all_facts_correct': sum(x['all_facts_correct'] for x in items),
                'auto': {'eos': sum(a['ended_with_eos'] for a in A), 'token_limit': sum(a['reached_token_limit'] for a in A),
                         'foreign_script': sum(a['foreign_script'] for a in A), 'repetition_loop_auto': sum(a['repetition_loop_auto'] for a in A),
                         'shot_type_not_in_events': sum(bool(a['shot_types_not_in_events']) for a in A),
                         'wrong_ordinal': sum(bool(a['wrong_ordinal']) for a in A), 'long_rally_rule_violation': sum(a['long_rally_rule_violation'] for a in A),
                         'extra_claims': sum(bool(a['extra_claims']) for a in A),
                         'mean_tokens': round(sum(a['generated_tokens'] for a in A) / n, 1), 'mean_sentences': round(sum(a['sentences'] for a in A) / n, 2),
                         'chrf_vs_reference_mean': round(sum(a['chrf_vs_reference'] for a in A) / n, 2)},
                'chrf_nearest_train_target_mean': round(sum(x['chrf_nearest_train_target'] for x in items) / n, 2)}

    metrics = {s: {g: summarize(by(s, g)) for g, _ in GROUPS} for s, _ in SYSTEMS}
    order = sorted({x['clip_id'] for x in rows})
    pick = lambda s, key: [next(x for x in rows if x['system'] == s and x['clip_id'] == c)[key] if key == 'all_facts_correct'
                           else next(x for x in rows if x['system'] == s and x['clip_id'] == c)['review']['winner'] == 'correct' for c in order]
    paired = {f'lora_vs_{o}': {'all_facts_correct': sign_test(pick('lora', 'all_facts_correct'), pick(o, 'all_facts_correct')),
                               'winner_correct': sign_test(pick('lora', 'winner'), pick(o, 'winner'))} for o in ('base', 'fewshot')}
    training = {}
    for f in FOLDS:
        t = json.loads((ROOT / 'results' / f'{f}_full_training.json').read_text())
        hist = t['history']; held = [h['heldout_session_loss_logged_only'] for h in hist]
        training[f] = {'status': t['status'], 'optimizer_steps': t['optimizer_steps'], 'steps_per_epoch': t['optimizer_steps_per_epoch'],
                       'train_examples': len(t['train_examples']), 'heldout_examples': len(t['test_examples']),
                       'trainable_parameters': t['trainable_parameters'], 'training_seconds': t['training_seconds'], 'elapsed_seconds': t['elapsed_seconds'],
                       'train_loss_by_epoch': [round(h['train_loss'], 4) for h in hist], 'heldout_loss_by_epoch': [round(x, 4) for x in held],
                       'heldout_min_epoch': held.index(min(held)), 'final_minus_min_heldout': round(held[-1] - min(held), 4),
                       'peak_allocated_gib': round(t['training_peak_gpu']['peak_allocated_bytes'] / 2 ** 30, 2),
                       'peak_reserved_gib': round(t['training_peak_gpu']['peak_reserved_bytes'] / 2 ** 30, 2),
                       'adapter': t['adapter']['dir'], 'adapter_sha256': t['adapter']['sha256'],
                       'reload_all_equal': t['adapter_reload']['all_equal'], 'lora_checks': t['lora_checks']}
    leakage = json.loads((ROOT / 'data/leakage_audit.json').read_text())
    error_points = [c for c in order if next(x for x in rows if x['clip_id'] == c)['reference'] and
                    next(r for r in preds if r['clip_id'] == c)['events']['finish_type'] in ('아웃', '네트 실수')]
    error_finish = {s: {'points': error_points, 'all_facts_correct': [c for c in error_points if next(x for x in rows if x['system'] == s and x['clip_id'] == c)['all_facts_correct']]}
                    for s, _ in SYSTEMS}
    result = {'note': '의미 판정은 AI 보조 판정(사람 검수 아님). 자동 지표는 결정적 규칙.', 'leakage_audit_passed': leakage['passed'],
              'generation_settings_identical': len({json.dumps(r['generation'], sort_keys=True) for r in preds}) == 1,
              'base_and_lora_same_prompt_tokens': all(next(r for r in preds if r['clip_id'] == c and r['system'] == 'base')['input_tokens'] ==
                                                      next(r for r in preds if r['clip_id'] == c and r['system'] == 'lora')['input_tokens'] for c in order),
              'training': training, 'metrics': metrics, 'paired_tests': paired, 'error_finish_points': error_finish}
    write(result, rows)
    print(json.dumps({s: {g: [metrics[s][g][k] for k in ('winner_correct', 'finish_correct', 'last_actor_correct', 'unsupported_outputs', 'normal_outputs', 'repetition_outputs', 'naturalness_mean', 'all_facts_correct')]
                          for g, _ in GROUPS} for s, _ in SYSTEMS}, ensure_ascii=False))


def write(result, rows):
    L = dict(SYSTEMS); G = dict(GROUPS); M = result['metrics']
    (OUT / 'finetune_metrics.json').open('x', encoding='utf-8').write(json.dumps(result, ensure_ascii=False, indent=2))
    with (OUT / 'per_output.jsonl').open('x', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    head = ['조건', '그룹', 'N', '득점 선수 일치', '종료 방식 일치', '마지막 타구 주체 일치', '주체+타구 종류 일치', '근거 없는 내용 포함', '정상 해설', '반복 출력',
            '자연스러움(1~5)', '모든 사실 정확', 'EOS 종료', '토큰 한도', '외국 문자', '이벤트에 없는 타구 종류', '잘못된 N구째', '긴 랠리 규칙 위반', 'chrF(정답 대비)', 'chrF(가장 가까운 학습 정답)']
    table = [head]
    for s, sl in SYSTEMS:
        for g, gl in GROUPS:
            m = M[s][g]; a = m['auto']
            table.append([sl, gl, m['n'], m['winner_correct'], m['finish_correct'], m['last_actor_correct'], m['last_actor_and_shot_correct'],
                          m['unsupported_outputs'], m['normal_outputs'], m['repetition_outputs'], m['naturalness_mean'], m['all_facts_correct'],
                          a['eos'], a['token_limit'], a['foreign_script'], a['shot_type_not_in_events'], a['wrong_ordinal'], a['long_rally_rule_violation'],
                          a['chrf_vs_reference_mean'], m['chrf_nearest_train_target_mean']])
    out_rows = [['clip_id', 'fold', '그룹', '조건', '득점', '종료', '마지막 주체', '마지막 타구', '근거 없는 내용', '정상', '반복', '자연스러움', '모든 사실 정확', '판정 메모', '자동 플래그', '출력', '정답 해설']]
    for r in sorted(rows, key=lambda x: (x['clip_id'], [s for s, _ in SYSTEMS].index(x['system']))):
        m, a = r['review'], r['auto']
        flags = [k for k in ('foreign_script', 'repetition_loop_auto', 'long_rally_rule_violation') if a[k]] + \
                ([f"타구종류:{','.join(a['shot_types_not_in_events'])}"] if a['shot_types_not_in_events'] else []) + ([f"N구째:{a['wrong_ordinal']}"] if a['wrong_ordinal'] else [])
        out_rows.append([r['clip_id'], r['fold'].replace('match_session_', ''), G[r['target_style']], L[r['system']], m['winner'], m['finish'], m['last_actor'], m['last_shot'],
                         '; '.join(m['unsupported']), 'O' if m['normal'] else 'X', 'O' if m['repetition'] else '', m['naturalness'], 'O' if r['all_facts_correct'] else 'X',
                         m['note'], ', '.join(flags), r['output'], r['reference']])
    tr_rows = [['fold', '상태', 'optimizer step', 'epoch당 step', '학습 예시', '평가 예시', '학습 파라미터', '학습 시간(s)', '전체 시간(s)', 'train loss(0~3 epoch)', '평가 세션 loss(0~3, 기록만)',
                '평가 loss 최저 epoch', '최종-최저', '최대 할당 GiB', '최대 예약 GiB', '재로딩 일치', '어댑터']]
    for f, t in result['training'].items():
        tr_rows.append([f, t['status'], t['optimizer_steps'], t['steps_per_epoch'], t['train_examples'], t['heldout_examples'], t['trainable_parameters'],
                        t['training_seconds'], t['elapsed_seconds'], ' → '.join(map(str, t['train_loss_by_epoch'])), ' → '.join(map(str, t['heldout_loss_by_epoch'])),
                        t['heldout_min_epoch'], t['final_minus_min_heldout'], t['peak_allocated_gib'], t['peak_reserved_gib'], 'O' if t['reload_all_equal'] else 'X', t['adapter']])
    p_rows = [['비교', '항목', 'LoRA만 정답', '비교 조건만 정답', '정확 부호검정 p(양측)']]
    for k, d in result['paired_tests'].items():
        for item, v in d.items():
            p_rows.append([k, item, v['only_first_correct'], v['only_second_correct'], v['exact_two_sided_p']])
    create_workbook(OUT / 'finetune_evaluation.xlsx', [
        {'name': '성능표', 'rows': table, 'widths': [30, 12, 4] + [10] * 17, 'freeze_cols': 2, 'row_height': 20},
        {'name': '출력별 판정', 'rows': out_rows, 'widths': [9, 5, 12, 24, 11, 9, 9, 9, 40, 5, 5, 6, 7, 40, 24, 70, 60], 'freeze_cols': 4},
        {'name': '학습 기록', 'rows': tr_rows, 'widths': [18, 9, 8, 8, 8, 8, 12, 9, 9, 34, 34, 8, 8, 8, 8, 8, 70], 'row_height': 30},
        {'name': '쌍 비교', 'rows': p_rows, 'widths': [16, 18, 12, 14, 14], 'row_height': 20},
        {'name': '안내', 'rows': [['항목', '내용'], ['의미 판정', 'AI 보조 판정(사람 검수 아님). evaluation/manual_review.json에 근거 메모'],
                                 ['자동 지표', 'EOS·토큰 한도·외국 문자·반복·이벤트 밖 타구 종류(기존 평가기 types)·N구째·긴 랠리 규칙·chrF'],
                                 ['비교 조건', '세 조건 모두 같은 이벤트 입력(LoRA=Zero-shot 프롬프트 동일), greedy, max_new_tokens 192'],
                                 ['누출', '평가 세션은 학습·증강·few-shot에 미포함(data/leakage_audit.json)']], 'widths': [16, 100], 'filter': False}])
    (OUT / 'finetune_summary_table.md').open('x', encoding='utf-8').write(
        '| 조건 | 그룹 | 득점 | 종료 | 마지막 주체 | 근거 없는 내용 | 정상 해설 | 반복 | 자연스러움 | 모든 사실 정확 |\n|---|---|---|---|---|---|---|---|---|---|\n' +
        '\n'.join(f"| {L[s]} | {G[g]} | {M[s][g]['winner_correct']}/{M[s][g]['n']} | {M[s][g]['finish_correct']}/{M[s][g]['n']} | {M[s][g]['last_actor_correct']}/{M[s][g]['n']} | "
                  f"{M[s][g]['unsupported_outputs']}/{M[s][g]['n']} | {M[s][g]['normal_outputs']}/{M[s][g]['n']} | {M[s][g]['repetition_outputs']}/{M[s][g]['n']} | "
                  f"{M[s][g]['naturalness_mean']} | {M[s][g]['all_facts_correct']}/{M[s][g]['n']} |" for s, _ in SYSTEMS for g, _ in GROUPS) + '\n')


if __name__ == '__main__':
    main()
