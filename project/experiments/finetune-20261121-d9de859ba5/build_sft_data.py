"""Build session-level 4-fold SFT data from the final reviewed dataset (read-only).

For fold F (= one match session):
  test    : real points of session F only (never augmented, never used as few-shot, never trained on)
  train   : real points of the other three sessions + position-swap synthetic copies of those same points
  fewshot : 2 real points chosen from the training sessions only (for the prompt-only comparison)
Writes data/<fold>/{train,test,fewshot}.jsonl, data/manifest.json, data/leakage_audit.json (mode 'x').
"""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import json, re, sys
from common import ROOT, PROJECT, GOLD, GOLD_SHA256, FOLDS, event_view, user_text, sha256_file, sha256_bytes, read_jsonl

sys.path.insert(0, str(PROJECT / 'semiauto-commentary'))
from review_store import event_problems  # 이벤트 모순 검사(웹 시스템과 동일 규칙)

OUT = ROOT / 'data'
SWAP = {'위쪽': '아래쪽', '아래쪽': '위쪽'}


def swap_text(value: str) -> str:
    return re.sub('위쪽|아래쪽', lambda m: SWAP[m.group(0)], value)


def swap_record(record):
    """위쪽↔아래쪽을 이벤트와 해설에서 동시에 바꾼 합성 예시(라벨 보존 증강)."""
    new = deepcopy(record)
    for key in ('server_position', 'receiver_position', 'point_winner'):
        new[key] = SWAP[new[key]]
    for s in new['shot_sequence']:
        s['player_position'] = SWAP[s['player_position']]
        if 'source_text' in s:
            s['source_text'] = swap_text(s['source_text'])
    new['commentary'] = swap_text(new['commentary'])
    return new


def style(record):
    return 'human_style_original11' if record['provenance']['original_commentary_reviewed'] else 'reviewed_template_new7'


def example(record, fold, split, synthetic=False, source=None):
    events = event_view(record)
    return {'example_id': f"{fold}:{split}:{record['clip_id']}{':swap' if synthetic else ''}", 'fold': fold, 'split': split,
            'clip_id': record['clip_id'], 'session_id': record['session_id'], 'synthetic': synthetic,
            'augmentation': 'position_swap' if synthetic else None, 'source_clip_id': source or record['clip_id'],
            'data_origin': 'synthetic_from_real_train_point' if synthetic else 'real_reviewed_point',
            'target_style': style(record), 'events': events, 'input_text': user_text(events), 'target': record['commentary']}


def choose_fewshot(train_real):
    """학습 세션의 실제 예시 2개: 사람 문체(원본 검수) 중 위너 1개 + 위너가 아닌 종료 1개(없으면 다음 위너). clip_id 순 결정적 선택."""
    pool = sorted([r for r in train_real if style(r) == 'human_style_original11'] or train_real, key=lambda r: r['clip_id'])
    win = next((r for r in pool if r['finish_type'] == '위너'), None)
    other = next((r for r in pool if r['finish_type'] != '위너'), None) or next(r for r in pool if r is not win)
    return [win, other]


def main():
    if sha256_file(GOLD) != GOLD_SHA256:
        raise SystemExit('최종 검수 데이터셋 해시가 다릅니다. 중단합니다.')
    rows = read_jsonl(GOLD)
    assert len(rows) == 18 and len({r['clip_id'] for r in rows}) == 18 and all(r['commentary_reviewed'] for r in rows)
    assert sorted({r['session_id'] for r in rows}) == list(FOLDS)
    OUT.mkdir(exist_ok=False)
    manifest = {'source_dataset': str(GOLD), 'source_sha256': GOLD_SHA256, 'source_unchanged': True, 'folds': {}}
    audit = {'checks': {}, 'folds': {}}
    for fold in FOLDS:
        test_rows = [r for r in rows if r['session_id'] == fold]
        train_real = [r for r in rows if r['session_id'] != fold]
        train_syn = [swap_record(r) for r in train_real]
        for s in train_syn:
            problems = event_problems(s)
            if problems:
                raise SystemExit(f"{fold} 합성 예시 {s['clip_id']} 모순: {problems}")
        shots = choose_fewshot(train_real)
        train = [example(r, fold, 'train') for r in train_real] + [example(s, fold, 'train', True, s['clip_id']) for s in train_syn]
        test = [example(r, fold, 'test') for r in test_rows]
        fewshot = [example(r, fold, 'fewshot') for r in shots]
        d = OUT / fold
        d.mkdir()
        for name, items in (('train', train), ('test', test), ('fewshot', fewshot)):
            with (d / f'{name}.jsonl').open('x', encoding='utf-8') as f:
                for item in items:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')

        test_ids = {e['clip_id'] for e in test}
        test_targets = {e['target'] for e in test} | {swap_text(e['target']) for e in test}
        test_events = {json.dumps(e['events'], ensure_ascii=False, sort_keys=True) for e in test}
        train_events = {json.dumps(e['events'], ensure_ascii=False, sort_keys=True) for e in train}
        fold_audit = {
            'test_session_only': all(e['session_id'] == fold for e in test),
            'no_test_session_in_train': all(e['session_id'] != fold for e in train),
            'no_test_clip_in_train_or_augmentation': not (test_ids & {e['source_clip_id'] for e in train}),
            'no_test_clip_in_fewshot': not (test_ids & {e['clip_id'] for e in fewshot}) and all(e['session_id'] != fold for e in fewshot),
            'no_test_commentary_or_its_swap_in_train_or_fewshot': not (test_targets & ({e['target'] for e in train} | {e['target'] for e in fewshot})),
            'no_identical_event_input_between_train_and_test': not (test_events & train_events),
            'augmentation_only_in_train': not any(e['synthetic'] for e in test + fewshot),
            'inputs_exclude_clip_id_session_commentary': all(not any(k in e['input_text'] for k in [e['clip_id'], 'match_session', e['target']]) for e in train + test + fewshot),
            'synthetic_events_pass_consistency_rules': True,
        }
        audit['folds'][fold] = fold_audit
        manifest['folds'][fold] = {
            'test_clips': sorted(test_ids), 'train_real_clips': sorted(r['clip_id'] for r in train_real),
            'counts': {'train_real': len(train_real), 'train_synthetic': len(train_syn), 'train_total': len(train),
                       'test': len(test), 'fewshot': len(fewshot)},
            'test_target_styles': {s: sum(e['target_style'] == s for e in test) for s in ('human_style_original11', 'reviewed_template_new7')},
            'fewshot_clips': [e['clip_id'] for e in fewshot],
            'files': {name: sha256_file(d / f'{name}.jsonl') for name in ('train', 'test', 'fewshot')}}
    audit['checks'] = {k: all(f[k] for f in audit['folds'].values()) for k in next(iter(audit['folds'].values()))}
    audit['every_point_tested_exactly_once'] = sorted(c for m in manifest['folds'].values() for c in m['test_clips']) == sorted(r['clip_id'] for r in rows)
    audit['passed'] = all(audit['checks'].values()) and audit['every_point_tested_exactly_once']
    (OUT / 'leakage_audit.json').open('x', encoding='utf-8').write(json.dumps(audit, ensure_ascii=False, indent=2))
    (OUT / 'manifest.json').open('x', encoding='utf-8').write(json.dumps(manifest, ensure_ascii=False, indent=2))
    if sha256_file(GOLD) != GOLD_SHA256:
        raise SystemExit('원본이 변경되었습니다')
    print(json.dumps({'leakage_passed': audit['passed'], 'checks': audit['checks'],
                      'counts': {f: m['counts'] for f, m in manifest['folds'].items()},
                      'fewshot': {f: m['fewshot_clips'] for f, m in manifest['folds'].items()}}, ensure_ascii=False, indent=1))
    if not audit['passed']:
        raise SystemExit('누출 검사 실패')


if __name__ == '__main__':
    main()
