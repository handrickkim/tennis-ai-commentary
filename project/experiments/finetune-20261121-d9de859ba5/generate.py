"""Generate commentary for a fold's held-out session with identical input and decoding for every system.

systems:
  base    : Qwen3-VL-4B (NF4) without adapter, zero-shot prompt
  fewshot : same base model, 2 real examples from the fold's TRAINING sessions prepended (prompt-only baseline)
  lora    : same base model + the fold's LoRA adapter, zero-shot prompt (same prompt as base)
One model load: base/fewshot run inside `disable_adapter()` of the PEFT model, so weights and settings are shared.
Usage: python -B generate.py --fold match_session_M03 --adapter adapters/match_session_M03/full --out predictions/M03.jsonl
"""
from __future__ import annotations
from pathlib import Path
import argparse, json, time
from common import ROOT, FOLDS, GENERATION, build_messages, encode_prompt, generate, gpu_memory, load_base, load_processor, read_jsonl, sha256_file


def fold_data(fold):
    d = ROOT / 'data' / fold
    test, fewshot = read_jsonl(d / 'test.jsonl'), read_jsonl(d / 'fewshot.jsonl')
    assert all(e['session_id'] == fold and not e['synthetic'] for e in test)
    assert all(e['session_id'] != fold and not e['synthetic'] for e in fewshot), 'few-shot must come from training sessions'
    return test, fewshot


def run_systems(model, processor, fold, examples, fewshot, systems, adapter_name):
    from contextlib import nullcontext
    shots = [(e['events'], e['target']) for e in fewshot]
    rows = []
    for e in examples:
        for system in systems:
            messages = build_messages(e['events'], shots if system == 'fewshot' else ())
            batch, prompt_text = encode_prompt(processor, messages)
            batch = {k: v.to(0) for k, v in batch.items()}
            ctx = model.disable_adapter() if system in ('base', 'fewshot') else nullcontext()
            started = time.perf_counter()
            with ctx:
                text, stats = generate(model, processor, batch)
            rows.append({'fold': fold, 'clip_id': e['clip_id'], 'system': system, 'adapter': adapter_name if system == 'lora' else None,
                         'fewshot_clips': [f['clip_id'] for f in fewshot] if system == 'fewshot' else [],
                         'input_tokens': int(batch['input_ids'].shape[1]), 'output': text, 'generation_stats': stats,
                         'seconds': round(time.perf_counter() - started, 2), 'reference': e['target'], 'target_style': e['target_style'],
                         'events': e['events']})
            print(f"[{system}] {e['clip_id']}: {text[:120]}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', choices=FOLDS, required=True)
    ap.add_argument('--adapter', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--systems', default='base,fewshot,lora')
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    from peft import PeftModel
    test, fewshot = fold_data(args.fold)
    processor = load_processor()
    model = PeftModel.from_pretrained(load_base(training=False), args.adapter)
    model.eval()
    rows = run_systems(model, processor, args.fold, test, fewshot, args.systems.split(','), str(args.adapter))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps({**r, 'adapter_sha256': sha256_file(args.adapter / 'adapter_model.safetensors'), 'generation': GENERATION,
                                'gpu_memory': gpu_memory()}, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
