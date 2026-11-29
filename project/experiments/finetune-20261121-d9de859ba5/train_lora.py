"""Text-only QLoRA of the Qwen3-VL-4B language model for one session fold.

Training loop reused from LLM/Tennis_VLM_Final/train.py (NF4 + prepare_model_for_kbit_training, non-reentrant
gradient checkpointing, AdamW constant LR, token-weighted gradient accumulation, clip 1.0, JSON report).
Hyper-parameters are fixed in advance; the held-out session is NEVER used for selection (its loss is logged only).

--smoke : 2 training examples (1 real + 1 position-swap), ONE optimizer step, then
          adapter save -> free GPU -> reload base + adapter -> verify weights -> generate base/fewshot/lora on 1 held-out input.
"""
from __future__ import annotations
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
import argparse, gc, json, math, platform, random, re, time
from common import (ROOT, FOLDS, MODEL_ID, REVISION, TARGET_MODULES, EXPECTED_TARGETS, GENERATION, GOLD, GOLD_SHA256,
                    build_messages, encode_supervised, gpu_memory, load_base, load_processor, read_jsonl, sha256_file, write_json)


def mean_loss(items):
    return sum(l * t for l, t in items) / sum(t for _, t in items)


def main():
    ap = argparse.ArgumentParser(description='Text-only QLoRA (events -> Korean commentary)')
    ap.add_argument('--fold', choices=FOLDS, required=True)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--accumulation', type=int, default=4)
    ap.add_argument('--learning-rate', type=float, default=1e-4)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--alpha', type=int, default=32)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from safetensors.torch import load_file

    run = 'smoke' if args.smoke else 'full'
    adapter_dir = ROOT / 'adapters' / args.fold / run
    report_path = ROOT / 'results' / f'{args.fold}_{run}_training.json'
    if adapter_dir.exists() or report_path.exists():
        raise FileExistsError(f'기존 결과 보존: {adapter_dir} 또는 {report_path} 가 이미 있습니다')
    if sha256_file(GOLD) != GOLD_SHA256:
        raise SystemExit('정답 데이터셋 해시 불일치')
    random.seed(args.seed); torch.manual_seed(args.seed)
    data = ROOT / 'data' / args.fold
    train = read_jsonl(data / 'train.jsonl'); test = read_jsonl(data / 'test.jsonl'); fewshot = read_jsonl(data / 'fewshot.jsonl')
    assert all(e['session_id'] != args.fold for e in train) and all(e['session_id'] == args.fold for e in test)
    if args.smoke:
        real = next(e for e in train if not e['synthetic'])
        train = [real, next(e for e in train if e['synthetic'] and e['source_clip_id'] == real['clip_id'])]
    epochs = 1 if args.smoke else args.epochs
    accumulation = len(train) if args.smoke else args.accumulation   # smoke = exactly one optimizer step
    torch.cuda.reset_peak_memory_stats(0)
    report = {'status': 'running', 'mode': run, 'fold': args.fold, 'model': MODEL_ID, 'model_revision': REVISION,
              'task': 'text-only events JSON -> Korean commentary (no image/video tensors)',
              'platform': platform.platform(), 'python': platform.python_version(),
              'packages': {n: version(n) for n in ('torch', 'transformers', 'peft', 'bitsandbytes', 'accelerate')},
              'gpu': torch.cuda.get_device_name(0), 'cuda': torch.version.cuda, 'gpu_before_load': gpu_memory(),
              'seed': args.seed, 'epochs': epochs, 'batch_size': 1, 'gradient_accumulation': accumulation,
              'learning_rate': args.learning_rate, 'optimizer': 'AdamW', 'scheduler': 'constant', 'max_grad_norm': 1.0,
              'quantization': 'NF4 double quant, bf16 compute; model.visual and lm_head not quantized; base frozen',
              'lora': {'r': args.rank, 'alpha': args.alpha, 'dropout': args.dropout, 'target_modules_regex': TARGET_MODULES},
              'selection_policy': 'fixed hyper-parameters, final-epoch adapter; held-out session loss is logged only',
              'train_examples': [e['example_id'] for e in train], 'test_examples': [e['example_id'] for e in test],
              'steps': [], 'history': [], 'log': []}
    write_json(report_path, report)

    def log(message):
        stamp = time.strftime('%H:%M:%S'); line = f'[{stamp}] {message}'
        print(line, flush=True); report['log'].append(line)

    started = time.perf_counter()
    try:
        processor = load_processor()
        encode = lambda e: encode_supervised(processor, build_messages(e['events']), e['target'])
        train_batches = [encode(e) for e in train]; test_batches = [encode(e) for e in test]
        counts = lambda batches: [{'prompt_tokens': i['prompt_tokens'], 'supervised_tokens': i['supervised_tokens']} for _, i in batches]
        report['token_counts'] = {'train': counts(train_batches), 'heldout': counts(test_batches)}
        report['supervised_text_example'] = train_batches[0][1]['supervised_text']
        log(f"prompt/answer tokens (train[0]): {train_batches[0][1]['prompt_tokens']}/{train_batches[0][1]['supervised_tokens']}")

        load_t = time.perf_counter()
        model = load_base(training=True)
        report['load_seconds'] = round(time.perf_counter() - load_t, 1)
        report['gpu_after_load'] = gpu_memory()
        log(f"base loaded in {report['load_seconds']}s · allocated {report['gpu_after_load']['allocated_bytes'] / 2**30:.2f} GiB")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={'use_reentrant': False})
        model.model.visual.to(dtype=torch.bfloat16)   # frozen vision tower stays bf16 (as in the reused script)
        model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=args.rank, lora_alpha=args.alpha,
                                                 lora_dropout=args.dropout, bias='none', target_modules=TARGET_MODULES))
        targeted = sorted(model.targeted_module_names)
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        total = sum(p.numel() for p in model.parameters())
        checks = {
            'targeted_module_count': len(targeted), 'expected_target_count': EXPECTED_TARGETS,
            'all_targets_in_language_model': all('.language_model.layers.' in n for n in targeted),
            'no_vision_encoder_target': not any('visual' in n for n in targeted),
            'only_lora_parameters_trainable': all('lora_' in n for n, _ in trainable),
            'no_trainable_parameter_in_vision_encoder': not any('visual' in n for n, _ in trainable),
            'target_module_kinds': sorted({n.rsplit('.', 1)[-1] for n in targeted}),
        }
        report['lora_checks'] = checks
        report['trainable_parameters'] = sum(p.numel() for _, p in trainable)
        report['total_parameters_reported_by_torch'] = total
        report['trainable_percent_of_reported'] = round(100 * report['trainable_parameters'] / total, 4)
        report['targeted_module_examples'] = targeted[:3] + targeted[-2:]
        if checks['targeted_module_count'] != EXPECTED_TARGETS or not all(v for k, v in checks.items() if isinstance(v, bool)):
            raise RuntimeError(f'LoRA 적용 대상 검사 실패: {checks}')
        log(f"LoRA: {len(targeted)} modules · trainable {report['trainable_parameters']:,} params "
            f"({report['trainable_percent_of_reported']}% of {total:,} reported) · vision encoder untouched")
        params = [p for _, p in trainable]
        optimizer = torch.optim.AdamW(params, lr=args.learning_rate)

        def loss_on(item):
            batch, info = item
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(**{k: v.to(0) for k, v in batch.items()}).loss
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('non-finite loss')
            return loss, info['supervised_tokens']

        @torch.no_grad()
        def eval_loss(batches):
            model.eval()
            return mean_loss([(float(l), t) for l, t in (loss_on(b) for b in batches)])

        report['history'].append({'epoch': 0, 'train_loss': eval_loss(train_batches), 'heldout_session_loss_logged_only': eval_loss(test_batches)})
        log(f"epoch 0 · train {report['history'][0]['train_loss']:.4f} · held-out {report['history'][0]['heldout_session_loss_logged_only']:.4f}")
        write_json(report_path, report)
        lora_b_before = {n: p.detach().clone() for n, p in trainable if 'lora_B' in n}
        train_t = time.perf_counter()
        rng = random.Random(args.seed); step = 0
        for epoch in range(1, epochs + 1):
            model.train()
            order = list(range(len(train_batches))); rng.shuffle(order)
            epoch_losses = []
            for offset in range(0, len(order), accumulation):
                group = [train_batches[i] for i in order[offset:offset + accumulation]]
                tokens = sum(info['supervised_tokens'] for _, info in group)
                optimizer.zero_grad(set_to_none=True)
                t0 = time.perf_counter(); losses = []
                for item in group:
                    loss, n = loss_on(item)
                    (loss * (n / tokens)).backward()
                    losses.append((float(loss.detach()), n))
                grads_present = sum(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in params)
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step(); step += 1
                report['steps'].append({'step': step, 'epoch': epoch, 'loss': mean_loss(losses), 'grad_norm': float(norm),
                                        'params_with_nonzero_grad': grads_present, 'examples': len(group),
                                        'seconds': round(time.perf_counter() - t0, 2),
                                        'peak_allocated_bytes': torch.cuda.max_memory_allocated(0)})
                epoch_losses.extend(losses)
                log(f"step {step} · loss {report['steps'][-1]['loss']:.4f} · grad_norm {float(norm):.4f} · "
                    f"{grads_present}/{len(params)} LoRA tensors got gradients · peak {torch.cuda.max_memory_allocated(0) / 2**30:.2f} GiB")
            h = {'epoch': epoch, 'train_loss_running': mean_loss(epoch_losses), 'train_loss': eval_loss(train_batches),
                 'heldout_session_loss_logged_only': eval_loss(test_batches)}
            report['history'].append(h); write_json(report_path, report)
            log(f"epoch {epoch} · train {h['train_loss']:.4f} · held-out (logged only) {h['heldout_session_loss_logged_only']:.4f}")
        changed = {n: float((p.detach() - lora_b_before[n]).abs().max()) for n, p in trainable if 'lora_B' in n}
        report['lora_B_tensors_updated'] = sum(v > 0 for v in changed.values()); report['lora_B_tensors_total'] = len(changed)
        report['training_peak_gpu'] = gpu_memory()
        model.save_pretrained(adapter_dir, safe_serialization=True)
        cfg = json.loads((adapter_dir / 'adapter_config.json').read_text())
        report['adapter'] = {'dir': str(adapter_dir), 'sha256': sha256_file(adapter_dir / 'adapter_model.safetensors'),
                             'bytes': (adapter_dir / 'adapter_model.safetensors').stat().st_size, 'saved_target_modules': cfg['target_modules'],
                             'saved_base_model': cfg.get('base_model_name_or_path'), 'r': cfg['r'], 'lora_alpha': cfg['lora_alpha']}
        log(f"adapter saved · {report['adapter']['bytes'] / 2**20:.1f} MiB · LoRA B updated {report['lora_B_tensors_updated']}/{report['lora_B_tensors_total']}")
        write_json(report_path, report)

        report['optimizer_steps'] = step
        report['optimizer_steps_per_epoch'] = math.ceil(len(train_batches) / accumulation)
        report['training_seconds'] = round(time.perf_counter() - train_t, 1)
        # 저장 → GPU 해제 → 기본 모델 + 어댑터 재로딩 → 저장 텐서와 비트 단위 비교 (smoke·full 공통)
        if True:
            saved = load_file(adapter_dir / 'adapter_model.safetensors')
            del params, trainable, optimizer, model, loss, lora_b_before
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(0)
            report['gpu_after_release'] = gpu_memory()
            reloaded = PeftModel.from_pretrained(load_base(training=False), adapter_dir); reloaded.eval()
            from peft import get_peft_model_state_dict
            state = get_peft_model_state_dict(reloaded)
            matches = sum(k in state and torch.equal(saved[k].cpu(), state[k].detach().cpu()) for k in saved)
            report['adapter_reload'] = {'saved_tensors': len(saved), 'reloaded_tensors': len(state), 'bitwise_equal_tensors': matches,
                                        'all_equal': matches == len(saved) == len(state),
                                        'reloaded_trainable_flags_off': not any(p.requires_grad for p in reloaded.parameters()),
                                        'gpu_after_reload': gpu_memory()}
            if not report['adapter_reload']['all_equal']:
                raise RuntimeError('reloaded adapter differs from saved adapter')
            log(f"reload OK · {matches}/{len(saved)} saved tensors bitwise equal")
        if args.smoke:
            from generate import run_systems
            example = test[0]
            rows = run_systems(reloaded, processor, args.fold, [example], fewshot, ['base', 'fewshot', 'lora'], str(adapter_dir))
            report['inference_comparison'] = {'held_out_clip': example['clip_id'], 'generation': GENERATION,
                                              'same_prompt_base_and_lora': True, 'reference': example['target'],
                                              'outputs': {r['system']: {'text': r['output'], 'stats': r['generation_stats'], 'input_tokens': r['input_tokens']} for r in rows},
                                              'gpu_peak_during_inference': gpu_memory()}
            if not all(r['output'] for r in rows):
                raise RuntimeError('empty generation after reload')
            log(f"reload OK · {matches}/{len(saved)} saved tensors bitwise equal · generated base/fewshot/lora for {example['clip_id']}")
        report['status'] = 'completed'
    except torch.cuda.OutOfMemoryError as error:   # OOM: 원인·메모리 기록 후 안전 중단(설정 자동 변경 없음)
        report.update(status='failed_oom', error_type='OutOfMemoryError', error=str(error)[:2000], gpu_at_failure=gpu_memory(),
                      note='GPU 메모리 부족으로 중단. 설정을 바꾸거나 재시도하지 않음.')
        raise SystemExit('GPU OOM — 결과 파일에 원인 기록 후 중단')
    except Exception as error:
        report.update(status='failed', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report['elapsed_seconds'] = round(time.perf_counter() - started, 1)
        write_json(report_path, report)


if __name__ == '__main__':
    main()
