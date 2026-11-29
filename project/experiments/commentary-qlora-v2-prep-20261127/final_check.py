"""최종 데이터 점검 + 학습 설정 초안·해시 기록 준비(학습 없음) → results/final_check.json, train_config_v2.json, freeze_pretrain_DRAFT.json"""
from __future__ import annotations
import hashlib, json, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent; EXP = HERE.parent; sys.path.insert(0, str(HERE))
import build_data as BD, make_review as MR, validate_data as VD, eval_metrics as EM  # noqa: E402

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rd = lambda p: [json.loads(l) for l in (HERE / 'data' / p).read_text().splitlines() if l.strip()]


def main():
    tr, tg, tp, fs = rd('train.jsonl'), rd('test_gold_events.jsonl'), rd('test_pipeline_v3.jsonl'), rd('fewshot.jsonl')
    FB = json.loads((HERE / 'data/final_bank.json').read_text())['bank']; rep = {}
    # 1 패턴 엄격 점검(이름 3쌍)
    rep['patterns'] = {'total': sum(len(v) for v in FB.values()),
                       'strict_fail': [(k, p['pattern_id'], MR.strict(p['template'], (k.split('|')[0], k.split('|')[1] == 'True')))
                                       for k, v in FB.items() for p in v if MR.strict(p['template'], (k.split('|')[0], k.split('|')[1] == 'True'))],
                       'by_origin': dict(Counter(p['origin'] for v in FB.values() for p in v)), 'human_written_true': sum(p['human_written'] for v in FB.values() for p in v)}
    # 2 학습 정답 296
    rep['train'] = {'n': len(tr), 'check_fail': [t['example_id'] for t in tr if not VD.ok(VD.check_text(t['target'], t['input']))],
                    'human_written_true': sum(t['human_written'] for t in tr), 'author': dict(Counter(t['target_author'] for t in tr)),
                    'user_review': dict(Counter(t['target_review']['user_review'] for t in tr)),
                    'distinct_targets': len({t['target'] for t in tr}), 'distinct_patterns_used': len({t['pattern_id'] for t in tr}),
                    'copies_distinct_patterns': all(len({t['pattern_id'] for t in tr if t['group_id'] == g}) == 4 for g in {t['group_id'] for t in tr}),
                    'by_finish_real': dict(Counter(t['input']['finish_type'] for t in tr if t['augmentation'] is None)),
                    'by_finish_examples': dict(Counter(t['input']['finish_type'] for t in tr)),
                    'by_name_kind': dict(Counter(t['name_kind'] for t in tr))}
    per = {}
    for k, v in FB.items():
        ex = [t for t in tr if f"{t['bank_key'][0]}|{t['bank_key'][1]}" == k]; use = Counter(t['pattern_id'] for t in ex)
        per[k] = {'real_points': len(ex) // 4, 'examples': len(ex), 'patterns': len(v), 'patterns_used': len(use),
                  'uses_per_pattern_min_max': [min(use.values()), max(use.values())] if use else None, 'unused_patterns': [p['pattern_id'] for p in v if p['pattern_id'] not in use]}
    rep['per_combo'] = per
    # 3 분리 재검증(원본 view 기준)
    V = {json.loads(l)['clip_id']: json.loads(l) for l in BD.VIEW.read_text().splitlines() if l.strip()}
    trg = {t['group_id'] for t in tr}; teg = {t['group_id'] for t in tg} | {t['group_id'] for t in tp}
    txt = json.dumps([t['input'] for t in tr] + [t['target'] for t in tr] + [f['input'] for f in fs] + [f['target'] for f in fs], ensure_ascii=False)
    rep['separation'] = {'train_groups': len(trg), 'test_groups': len(teg), 'overlap': sorted(trg & teg),
                         'test_all_za_set2': all(V[g]['session_id'] == 'zverev_alcaraz_match_01' and V[g]['set_id'] == 'set_02' for g in teg),
                         'train_no_za_set2': not any(V[g]['session_id'] == 'zverev_alcaraz_match_01' and V[g]['set_id'] == 'set_02' for g in trg),
                         'train_plus_test_equals_view': len(trg | teg) == len(V), 'example_groups_in_view': all(g in V for g in trg | teg),
                         'test_names_in_train_or_fewshot': [n for n in BD.TEST_NAMES + BD.EXCLUDED_NAMES if n in txt],
                         'af_anywhere': any(g.startswith('AF') for g in trg | teg), 'test_has_targets': any('target' in t for t in tg + tp),
                         'fewshot_in_train': all(f['example_id'] in {t['example_id'] for t in tr} for f in fs)}
    # 4 지표 점검: 규칙 기준선 A(현재 A, 수정안 미적용)
    import phrase_bank as PB   # 현재(고정 대상) A 템플릿으로 즉석 생성 — 저장된 옛 출력 파일을 쓰지 않음
    rep['metrics_on_template_A'] = {s: EM.aggregate([{'text': PB.rule_template(t['input'])[0], 'input': t['input']} for t in rows]) for s, rows in (('test_gold_events', tg), ('test_pipeline_v3', tp))}
    (HERE / 'results/final_check.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1) + '\n')
    # 5 학습 설정 초안 + 해시 기록 준비
    cfg = {'experiment': 'commentary QLoRA v2 — 3항목+이름 → 1~2문장 해설', 'status': 'DRAFT — 사용자 최종 확인 후 확정', 'seed': 42,
           'model': 'Qwen/Qwen3-VL-4B-Instruct', 'revision': 'ebb281ec70b05090aa6165b016eac8ec08e71b17',
           'quantization': 'NF4 double quant, bf16 compute; model.visual·lm_head 비양자화; 텍스트 전용',
           'lora': {'r': 16, 'alpha': 32, 'dropout': 0.1, 'target_modules': '언어 모델 layers 의 q/k/v/o_proj + gate/up/down_proj (finetune-20261121 TARGET_MODULES)'},
           'train': {'epochs': 3, 'batch_size': 1, 'gradient_accumulation': 4, 'learning_rate': 1e-4, 'optimizer': 'AdamW', 'scheduler': 'constant', 'max_grad_norm': 1.0,
                     'selection': '마지막 epoch 어댑터 고정(평가로 고르지 않음)', 'examples': len(tr), 'optimizer_steps_approx': len(tr) * 3 // 4},
           'generation': {'do_sample': False, 'max_new_tokens': 96, 'repetition_penalty': 1.0}, 'instruction': BD.INSTRUCTION,
           'input_format': '사용자 메시지 = instruction + "\\n\\n입력:\\n" + json(input)', 'reused_code': 'finetune-20261121-d9de859ba5/train_lora.py (수정 없이, 전역값 교체 래퍼 — 학습 직전 작성·해시 기록)',
           'data_sha256': {f: sha(HERE / 'data' / f) for f in ('train.jsonl', 'fewshot.jsonl', 'test_gold_events.jsonl', 'test_pipeline_v3.jsonl', 'final_bank.json', 'manifest.json')}}
    (HERE / 'train_config_v2.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + '\n')
    files = ['data/train.jsonl', 'data/fewshot.jsonl', 'data/test_gold_events.jsonl', 'data/test_pipeline_v3.jsonl', 'data/final_bank.json', 'data/manifest.json',
             'train_config_v2.json', 'phrase_bank.py', 'review_r1.py', 'build_data.py', 'build_final.py', 'eval_metrics.py', 'validate_data.py', 'make_review.py', 'final_check.py']
    (HERE / 'freeze_pretrain_DRAFT.json').write_text(json.dumps({'status': 'DRAFT — 학습 전 확정 아님. 확정 시 학습 래퍼 해시를 추가하고 freeze_pretrain.json 으로 저장',
                                                                 'sha256': {f: sha(HERE / f) for f in files},
                                                                 'reused_unchanged': {'finetune-20261121-d9de859ba5/train_lora.py': sha(EXP / 'finetune-20261121-d9de859ba5/train_lora.py'),
                                                                                      'finetune-20261121-d9de859ba5/common.py': sha(EXP / 'finetune-20261121-d9de859ba5/common.py')}},
                                                                ensure_ascii=False, indent=1) + '\n')
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
