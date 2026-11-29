"""A/B/C 해설 비교 평가 (학습 후). 평가 규칙·A 템플릿·지표 코드는 freeze_pretrain.json 으로 학습 전 고정.

  generate : test_gold_events(평가 1: 생성기) · test_pipeline_v3(평가 2: 전체 파이프라인) 각 50 입력에
             A 규칙 템플릿 / B Base + few-shot 2(data/fewshot.jsonl) / C Base + QLoRA v2 어댑터 — B·C 같은 모델 적재, greedy, max 96 토큰
             → results_eval/outputs.jsonl (+sha256). 정답 라벨 미사용
  score    : 출력 해시 확인 → eval_metrics 자동 지표(입력 대비) + 평가 2 는 정답 이벤트·정답 이름 대비 종단 정확도
             + 짝 비교(같은 포인트, C vs A, C vs B, 부호검정) + 방식 이름을 가린 사람 검토표 → results_eval/
"""
from __future__ import annotations
import csv, hashlib, json, math, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; FT = HERE.parent / 'finetune-20261121-d9de859ba5'
sys.path.insert(0, str(FT)); sys.path.insert(0, str(HERE))
import phrase_bank as PB, eval_metrics as EM, train_v2 as TV  # noqa: E402

OUT = HERE / 'results_eval'; ADAPTER = HERE / 'runs/v2/adapters' / TV.FOLD / 'full'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rd = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def generate():
    TV.verify_freeze(); out = OUT / 'outputs.jsonl'
    if out.exists(): raise FileExistsError(out)
    import common as C
    from peft import PeftModel
    cfg = json.loads((HERE / 'train_config_v2.json').read_text()); ins = cfg['instruction']; mx = cfg['generation']['max_new_tokens']
    shots = [(f['input'], f['target']) for f in rd(HERE / 'data/fewshot.jsonl')]
    processor = C.load_processor(); model = PeftModel.from_pretrained(C.load_base(training=False), ADAPTER); model.eval()
    rows = []
    for split in ('test_gold_events', 'test_pipeline_v3'):
        for t in rd(HERE / f'data/{split}.jsonl'):
            txt, st = PB.rule_template(t['input'])
            rows.append({'split': split, 'example_id': t['example_id'], 'method': 'A_template', 'input': t['input'], 'text': txt, 'eos': True, 'status': st})
            for m, fs, use in (('B_base_fewshot', shots, False), ('C_qlora_v2', (), True)):
                b, _ = C.encode_prompt(processor, TV.messages_v2(t['input'], ins, fs)); b = {k: v.to(0) for k, v in b.items()}
                if use:
                    text, stats = C.generate(model, processor, b, max_new_tokens=mx)
                else:
                    with model.disable_adapter():
                        text, stats = C.generate(model, processor, b, max_new_tokens=mx)
                rows.append({'split': split, 'example_id': t['example_id'], 'method': m, 'input': t['input'], 'text': text, 'eos': stats['ended_with_eos'], 'stats': stats})
                print(split[:9], t['example_id'], m, '|', text, flush=True)
    OUT.mkdir(exist_ok=True)
    out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    (OUT / 'outputs.sha256').write_text(sha(out) + '\n')
    (OUT / 'generation_meta.json').write_text(json.dumps({'adapter_sha256': sha(ADAPTER / 'adapter_model.safetensors'), 'freeze_pretrain_sha256': sha(HERE / 'freeze_pretrain.json'),
                                                          'max_new_tokens': mx, 'greedy': True}, ensure_ascii=False, indent=1) + '\n')


def sign_test(a, b):
    """같은 포인트 짝 비교: a 만 맞음 n1, b 만 맞음 n2 → 양측 부호검정 p"""
    n1 = sum(x and not y for x, y in zip(a, b)); n2 = sum(y and not x for x, y in zip(a, b)); n = n1 + n2
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(n1, n2) + 1)) / 2 ** n)
    return {'only_first': n1, 'only_second': n2, 'p_two_sided': round(p, 4)}


def score():
    out = OUT / 'outputs.jsonl'; assert sha(out) == (OUT / 'outputs.sha256').read_text().strip(), '출력 변경됨'
    R = rd(out); gold = {t['example_id']: t['input'] for t in rd(HERE / 'data/test_gold_events.jsonl')}
    res = {}; per = {}
    for split in ('test_gold_events', 'test_pipeline_v3'):
        res[split] = {}
        for m in ('A_template', 'B_base_fewshot', 'C_qlora_v2'):
            rr = [r for r in R if r['split'] == split and r['method'] == m]
            res[split][m] = {'vs_input': EM.aggregate([{'text': r['text'], 'input': r['input'], 'eos': r['eos']} for r in rr])}
            per[(split, m)] = [EM.score_one(r['text'], r['input'], r['eos']) for r in rr]
            if split == 'test_pipeline_v3':   # 종단: 정답 이벤트 + 정답 이름 대비
                res[split][m]['vs_gold_end_to_end'] = EM.aggregate([{'text': r['text'], 'input': gold[r['example_id']], 'eos': r['eos']} for r in rr])
        all3 = lambda m: [x['winner_ok'] and x['finish_ok'] and x['server_ok'] for x in per[(split, m)]]
        clean = lambda m: [not x['hallucination'] for x in per[(split, m)]]
        res[split]['paired'] = {'fact_all3_C_vs_A': sign_test(all3('C_qlora_v2'), all3('A_template')), 'fact_all3_C_vs_B': sign_test(all3('C_qlora_v2'), all3('B_base_fewshot')),
                                'no_halluc_C_vs_A': sign_test(clean('C_qlora_v2'), clean('A_template')), 'no_halluc_C_vs_B': sign_test(clean('C_qlora_v2'), clean('B_base_fewshot'))}
    pipe_in = {t['example_id']: t for t in rd(HERE / 'data/test_pipeline_v3.jsonl')}
    res['pipeline_input_vs_gold'] = {'n': len(pipe_in), 'input_equals_gold_all3': sum(pipe_in[k]['input'] == gold[k] for k in pipe_in),
                                     'server_name_ok': sum(pipe_in[k]['input']['server'] == gold[k]['server'] for k in pipe_in),
                                     'winner_name_ok': sum(pipe_in[k]['input']['point_winner'] == gold[k]['point_winner'] for k in pipe_in),
                                     'finish_ok': sum(pipe_in[k]['input']['finish_type'] == gold[k]['finish_type'] for k in pipe_in)}
    (OUT / 'summary.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n')
    # 사람 검토표: 방식 이름 가림(고정 시드로 섞음), 키는 별도 파일
    rng = random.Random(42); items = [r for r in R]; rng.shuffle(items)
    with open(OUT / 'human_review_blind.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(['item', 'split', 'example_id', 'input', 'text', 'fact_ok(1/0)', 'hallucination(1/0)', 'naturalness(1-5)', 'note'])
        for i, r in enumerate(items): w.writerow([i, r['split'], r['example_id'], json.dumps(r['input'], ensure_ascii=False), r['text'], '', '', '', ''])
    (OUT / 'human_review_key.json').write_text(json.dumps({i: r['method'] for i, r in enumerate(items)}, ensure_ascii=False) + '\n')
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    {'generate': generate, 'score': score}[sys.argv[1]]()
