"""[후속 탐색 실험] 영상 8프레임 → 핵심 3항목 JSON {"server","point_winner","finish_type"} — 경기(M01~M04) 4-fold 교차검증.

이전 본실험(experiments/multimodal-events-20261122-v2)과 다른 점: 프롬프트·출력 항목(전체 이벤트 JSON → 3항목), 학습 데이터(28개 → 기존 3경기 + 추가 26개).
설정은 CONFIG 에 사전 고정 → 실험 폴더 config.json 과 바이트 단위로 같아야 실행. 평가 결과로 설정을 바꾸지 않는다.
재사용: multimodal-events-20261122-v2/train_events.py (parse·sign_test·학습 루프 구조), multimodal-smoke(load_frames, 프레임),
        finetune-20261121-d9de859ba5/common.py (NF4 로더·LoRA 대상·generate·gpu_memory)
사용법: python -I -B core3_fold.py --fold match_session_M01   (fold 별 별도 프로세스)
       python -I -B core3_fold.py --summarize                (4 fold 결과 합산)
"""
from __future__ import annotations
import argparse, gc, hashlib, json, platform, random, sys, time, traceback
from collections import Counter
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / 'experiments/finetune-20261121-d9de859ba5'))
sys.path.insert(0, str(PROJECT / 'experiments/multimodal-smoke-20261122-1160ee81'))
sys.path.insert(0, str(PROJECT / 'experiments/multimodal-events-20261122-v2'))
import common as ft  # noqa: E402
from smoke_train import load_frames  # noqa: E402
from train_events import parse, sign_test  # noqa: E402

DATASET = PROJECT / 'datasets/gold-mm-events-v2-20261122-014536-d6e349f4/tennis_mm_events_v2.jsonl'
FRAME_MANIFEST = PROJECT / 'experiments/multimodal-smoke-20261122-1160ee81/results/frame_manifest.json'
FOLDS = ('match_session_M01', 'match_session_M02', 'match_session_M03', 'match_session_M04')
EXCLUDED = ('ADD_12', 'ADD_25')
FINISHES = ('위너', '네트 실수', '아웃', '더블폴트', '서브 에이스', '서비스 위너')
PROMPT = ('테니스 포인트 영상에서 시간 순서대로 뽑은 프레임입니다. 영상만 보고 아래 세 항목을 JSON 한 줄로만 출력하세요.\n'
          '{"server": 서브한 선수, "point_winner": 포인트를 딴 선수, "finish_type": 종료 방식}\n'
          "- 선수는 화면 기준 '위쪽' 또는 '아래쪽'\n"
          '- finish_type: 위너, 네트 실수, 아웃, 더블폴트, 서브 에이스, 서비스 위너 중 하나\n'
          'JSON 외의 설명은 쓰지 마세요.')
CONFIG = {
    'experiment': '후속 탐색 실험 (exploratory follow-up) — 핵심 3항목 추출, 경기 단위 4-fold',
    'dataset': str(DATASET), 'dataset_sha256': 'd6e349f42acd171f98e42c16bf2ddd3768b0477c68a63cdf161062f766170cde',
    'frame_manifest': str(FRAME_MANIFEST), 'frames_per_clip': 8, 'frame_max_side': 640,
    'model': ft.MODEL_ID, 'revision': ft.REVISION, 'quantization': 'NF4 double quant, bf16 compute; visual & lm_head not quantized',
    'folds': FOLDS, 'excluded_clips': EXCLUDED, 'excluded_reason': '원본 경기 미확정',
    'train_selection': '평가 경기 외 기존 3경기 + 추가 영상(세션 A~E, 26개)', 'eval_selection': '평가 경기(M0k) 영상 전부',
    'lora': {'r': 16, 'alpha': 32, 'dropout': 0.05, 'target_modules_regex': ft.TARGET_MODULES, 'vision_encoder': 'frozen'},
    'epochs': 5, 'batch_size': 1, 'gradient_accumulation': 4, 'learning_rate': 1e-4, 'optimizer': 'AdamW', 'scheduler': 'constant',
    'max_grad_norm': 1.0, 'seed': 42, 'gradient_checkpointing': 'non-reentrant', 'augmentation': None, 'resampling': None,
    'adapter_selection': 'final epoch only (no evaluation-based selection)',
    'generation': {'do_sample': False, 'max_new_tokens': 64, 'repetition_penalty': 1.0, 'use_cache': True},
    'target_format': '{"server":...,"point_winner":...,"finish_type":...} (compact JSON, ensure_ascii=False)',
    'prompt': PROMPT, 'fewshot_examples': 0,
    'json_parsing': 'strict = json.loads(전체 출력); 지표는 코드펜스 제거 후 첫 {...} 객체(실패 시 3항목 모두 오답)',
    'hyperparameters_note': '이전 본실험과 같은 값(r16/α32/dropout0.05/lr1e-4/acc4/5epoch) — 이번 결과로 재선정하지 않음',
}
CFG_TEXT = json.dumps(CONFIG, ensure_ascii=False, indent=2) + '\n'


def sha(b): return hashlib.sha256(b).hexdigest()


def target_of(r):
    return json.dumps({'server': r['server_position'], 'point_winner': r['point_winner'], 'finish_type': r['finish_type']},
                      ensure_ascii=False, separators=(',', ':'))


def encode(processor, clip, answer=None):
    """train_events.encode 와 동일 방식(프롬프트만 다름)."""
    import numpy as np, torch
    pixels, meta = load_frames(clip)
    messages = [{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': PROMPT}]}]
    ptxt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    b = dict(processor(text=[ptxt], videos=[pixels], video_metadata=[meta], do_sample_frames=False, do_resize=False, return_tensors='pt'))
    vt = int(np.prod(b['video_grid_thw'][0].tolist())) // processor.video_processor.merge_size ** 2
    if int(b['input_ids'].eq(processor.tokenizer.convert_tokens_to_ids('<|video_pad|>')).sum()) != vt:
        raise RuntimeError('video token mismatch')
    info = {'video_tokens': vt, 'prompt_tokens': int(b['input_ids'].shape[1])}
    if answer is not None:
        full = processor.apply_chat_template(messages + [{'role': 'assistant', 'content': [{'type': 'text', 'text': answer}]}],
                                             tokenize=False, add_generation_prompt=False)
        assert full.startswith(ptxt)
        suf = processor.tokenizer(full[len(ptxt):], add_special_tokens=False, return_tensors='pt')['input_ids']
        pre = b['input_ids']
        b['input_ids'] = torch.cat((pre, suf), 1); b['attention_mask'] = torch.ones_like(b['input_ids'])
        if 'mm_token_type_ids' in b:
            m = b['mm_token_type_ids']; b['mm_token_type_ids'] = torch.cat((m, torch.zeros_like(suf, dtype=m.dtype)), 1)
        b['labels'] = torch.cat((torch.full_like(pre, -100), suf), 1)
        info['supervised_tokens'] = int(suf.shape[1])
    return b, info


def score(text, r):
    strict, p = parse(text)
    gold = {'server': r['server_position'], 'point_winner': r['point_winner'], 'finish_type': r['finish_type']}
    pred = {k: (p.get(k) if p else None) for k in gold}
    if p and pred['server'] is None and 'server_position' in p:   # 키 이름만 다른 경우도 서브 선수로 인정(기본 모델 공정성)
        pred['server'] = p.get('server_position')
    m = {'json_valid_strict': strict, 'json_parsed': p is not None, **{k: pred[k] == gold[k] for k in gold}}
    m['all3'] = m['server'] and m['point_winner'] and m['finish_type']
    return m, pred, gold


def split(rows, fold):
    pool = [r for r in rows if r['clip_id'] not in EXCLUDED]
    test = [r for r in pool if r['session_id'] == fold]
    train = [r for r in pool if r['session_id'] != fold]
    return train, test


def run_fold(fold):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training
    from safetensors.torch import load_file
    if (ROOT / 'config.json').read_text() != CFG_TEXT:
        raise SystemExit('사전 고정 설정과 다름')
    out = ROOT / 'folds' / fold; adapter = ROOT / 'adapters' / fold
    if out.exists() or adapter.exists():
        raise FileExistsError(f'기존 결과 보존: {out}')
    out.mkdir(parents=True)
    if sha(DATASET.read_bytes()) != CONFIG['dataset_sha256']:
        raise SystemExit('데이터셋 해시 불일치')
    rows = [json.loads(l) for l in DATASET.read_text().splitlines() if l.strip()]
    clips = json.loads(FRAME_MANIFEST.read_text())['clips']
    train, test = split(rows, fold)
    groups = lambda rs: {r['session_id'] for r in rs}
    frames = lambda rs: {f['rgb_sha256'] for r in rs for f in clips[r['clip_id']]['frames']}
    leak = {'train_groups': sorted(groups(train)), 'test_groups': sorted(groups(test)), 'group_overlap': sorted(groups(train) & groups(test)),
            'clip_overlap': sorted({r['clip_id'] for r in train} & {r['clip_id'] for r in test}),
            'frame_rgb_overlap': len(frames(train) & frames(test)), 'none_session_in_pool': any(r['session_id'] is None for r in train + test),
            'test_answer_in_prompt': any(r['clip_id'] in PROMPT for r in test), 'fewshot': 0}
    if leak['group_overlap'] or leak['clip_overlap'] or leak['frame_rgb_overlap'] or leak['none_session_in_pool'] or leak['test_answer_in_prompt'] \
            or groups(test) != {fold}:
        raise RuntimeError(f'분리 검사 실패 {leak}')
    rep = {'status': 'running', 'experiment': CONFIG['experiment'], 'fold': fold, 'config_sha256': sha(CFG_TEXT.encode()),
           'packages': {n: version(n) for n in ('torch', 'transformers', 'peft', 'bitsandbytes', 'accelerate')},
           'gpu': torch.cuda.get_device_name(0), 'platform': platform.platform(), 'split_checks': leak,
           'train_ids': [r['clip_id'] for r in train], 'test_ids': [r['clip_id'] for r in test],
           'train_count': len(train), 'test_count': len(test),
           'train_by_source': dict(Counter(r['data_source'] for r in train)),
           'train_finish_distribution': {f: sum(r['finish_type'] == f for r in train) for f in FINISHES},
           'test_finish_distribution': {f: sum(r['finish_type'] == f for r in test) for f in FINISHES},
           'steps': [], 'epochs': [], 'log': []}

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {fold} {m}"; print(line, flush=True); rep['log'].append(line)

    def save():
        ft.write_json(out / 'training_report.json', rep)

    log(f"train {len(train)} {rep['train_finish_distribution']} · test {len(test)}")
    random.seed(CONFIG['seed']); torch.manual_seed(CONFIG['seed'])
    try:
        processor = ft.load_processor()
        tb = [(encode(processor, clips[r['clip_id']], target_of(r)), r['clip_id']) for r in train]
        torch.cuda.reset_peak_memory_stats(0)
        model = ft.load_base(training=True); rep['gpu_after_load'] = ft.gpu_memory()
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False})
        model.model.visual.to(dtype=torch.bfloat16)
        L = CONFIG['lora']
        model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=L['r'], lora_alpha=L['alpha'], lora_dropout=L['dropout'],
                                                 bias='none', target_modules=L['target_modules_regex']))
        targeted = sorted(model.targeted_module_names)
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        visual = [(n, p) for n, p in model.named_parameters() if '.visual.' in n]
        vis_sig = lambda: sha(b''.join(p.detach().float().cpu().numpy().tobytes() for _, p in visual[::8]))
        vis0 = vis_sig()
        checks = {'targeted_modules': len(targeted), 'all_in_language_model': all('.language_model.layers.' in n for n in targeted),
                  'only_lora_trainable': all('lora_' in n for n, _ in trainable), 'visual_frozen': not any(p.requires_grad for _, p in visual)}
        rep['lora_checks'] = checks
        if checks['targeted_modules'] != ft.EXPECTED_TARGETS or not all(v for v in checks.values() if isinstance(v, bool)):
            raise RuntimeError(f'LoRA 검사 실패 {checks}')
        params = [p for _, p in trainable]
        opt = torch.optim.AdamW(params, lr=CONFIG['learning_rate'])
        acc = CONFIG['gradient_accumulation']; rng = random.Random(CONFIG['seed']); step = 0; t_train = time.perf_counter()
        for epoch in range(1, CONFIG['epochs'] + 1):
            model.train(); order = list(range(len(tb))); rng.shuffle(order); ep = []
            for off in range(0, len(order), acc):
                group = [tb[i] for i in order[off:off + acc]]
                tokens = sum(i['supervised_tokens'] for (b, i), _ in group)
                opt.zero_grad(set_to_none=True); losses = []; t0 = time.perf_counter()
                for (b, i), c in group:
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        loss = model(**{k: v.to(0) for k, v in b.items()}).loss
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError(f'non-finite loss {c}')
                    (loss * (i['supervised_tokens'] / tokens)).backward()
                    losses.append((float(loss.detach()), i['supervised_tokens']))
                norm = torch.nn.utils.clip_grad_norm_(params, CONFIG['max_grad_norm'], error_if_nonfinite=True)
                opt.step(); step += 1
                ml = sum(l * t for l, t in losses) / sum(t for _, t in losses)
                rep['steps'].append({'step': step, 'epoch': epoch, 'loss': ml, 'grad_norm': float(norm), 'examples': [c for _, c in group],
                                     'seconds': round(time.perf_counter() - t0, 2), 'allocated_bytes': torch.cuda.memory_allocated(0),
                                     'peak_allocated_bytes': torch.cuda.max_memory_allocated(0), 'peak_reserved_bytes': torch.cuda.max_memory_reserved(0)})
                ep += losses
            rep['epochs'].append({'epoch': epoch, 'train_loss_running': sum(l * t for l, t in ep) / sum(t for _, t in ep)})
            log(f"epoch {epoch} loss {rep['epochs'][-1]['train_loss_running']:.4f} peak {torch.cuda.max_memory_allocated(0) / 2**30:.2f} GiB"); save()
        rep['optimizer_steps'] = step; rep['training_seconds'] = round(time.perf_counter() - t_train, 1)
        rep['training_peak_gpu'] = ft.gpu_memory(); rep['visual_unchanged'] = vis_sig() == vis0
        if not rep['visual_unchanged']:
            raise RuntimeError('vision encoder changed')
        model.save_pretrained(adapter, safe_serialization=True)
        f = adapter / 'adapter_model.safetensors'
        rep['adapter'] = {'dir': str(adapter), 'bytes': f.stat().st_size, 'sha256': sha(f.read_bytes())}
        saved = load_file(f)
        del model, opt, params, trainable, visual, loss
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(0)
        model = PeftModel.from_pretrained(ft.load_base(training=False), adapter); model.eval()
        st = get_peft_model_state_dict(model)
        eq = sum(k in st and torch.equal(saved[k].cpu(), st[k].detach().cpu()) for k in saved)
        rep['reload'] = {'saved': len(saved), 'bitwise_equal': eq, 'all_equal': eq == len(saved) == len(st)}
        if not rep['reload']['all_equal']:
            raise RuntimeError('reload mismatch')
        log(f"trained {step} steps {rep['training_seconds']}s · reload {eq}/{len(saved)}"); save()
        preds = []
        for r in test:
            b, info = encode(processor, clips[r['clip_id']]); b = {k: v.to(0) for k, v in b.items()}
            for system in ('base', 'lora'):
                if system == 'base':
                    with model.disable_adapter():
                        text, stats = ft.generate(model, processor, b, max_new_tokens=CONFIG['generation']['max_new_tokens'])
                else:
                    text, stats = ft.generate(model, processor, b, max_new_tokens=CONFIG['generation']['max_new_tokens'])
                m, pred, gold = score(text, r)
                preds.append({'fold': fold, 'clip_id': r['clip_id'], 'system': system, 'output': text, 'pred': pred, 'gold': gold, 'metrics': m,
                              'generated_tokens': stats['generated_tokens'], 'ended_with_eos': stats['ended_with_eos']})
                log(f"{r['clip_id']} [{system}] {text}")
        (out / 'predictions.jsonl').write_text(''.join(json.dumps(p, ensure_ascii=False) + '\n' for p in preds))
        rep['eval_peak_gpu'] = ft.gpu_memory(); rep['status'] = 'success'; save()
    except torch.cuda.OutOfMemoryError as e:
        rep['status'] = 'oom'; rep['error'] = str(e)[:2000]; rep['gpu_at_error'] = ft.gpu_memory(); save(); raise
    except Exception:
        rep['status'] = 'failed'; rep['error'] = traceback.format_exc()[-4000:]; save(); raise


def summarize():
    METRICS = ['json_valid_strict', 'json_parsed', 'server', 'point_winner', 'finish_type', 'all3']
    preds, reports = [], {}
    for fold in FOLDS:
        reports[fold] = json.loads((ROOT / 'folds' / fold / 'training_report.json').read_text())
        preds += [json.loads(l) for l in (ROOT / 'folds' / fold / 'predictions.jsonl').read_text().splitlines()]
    agg = lambda ps: {'n': len(ps), **{k: sum(p['metrics'][k] for p in ps) for k in METRICS}}
    res = {'experiment': CONFIG['experiment'], 'comparison_note': '이전 실험(전체 이벤트 JSON, 28개 학습)과 프롬프트·출력 항목·학습 데이터가 다르므로 수치를 직접 비교할 수 없음',
           'folds': {}, 'systems': {}, 'paired': {}}
    for fold, rep in reports.items():
        res['folds'][fold] = {'status': rep['status'], 'train': rep['train_count'], 'test': rep['test_count'], 'train_by_source': rep['train_by_source'],
                              'train_finish_distribution': rep['train_finish_distribution'], 'test_finish_distribution': rep['test_finish_distribution'],
                              'steps': rep['optimizer_steps'], 'epoch_losses': [round(e['train_loss_running'], 4) for e in rep['epochs']],
                              'training_seconds': rep['training_seconds'],
                              'peak_allocated_GiB': round(rep['training_peak_gpu']['peak_allocated_bytes'] / 2**30, 2),
                              'peak_reserved_GiB': round(rep['training_peak_gpu']['peak_reserved_bytes'] / 2**30, 2),
                              'eval_peak_allocated_GiB': round(rep['eval_peak_gpu']['peak_allocated_bytes'] / 2**30, 2),
                              'adapter': rep['adapter']['dir'], 'reload_ok': rep['reload']['all_equal'],
                              'base': agg([p for p in preds if p['fold'] == fold and p['system'] == 'base']),
                              'lora': agg([p for p in preds if p['fold'] == fold and p['system'] == 'lora'])}
    for s in ('base', 'lora'):
        ps = [p for p in preds if p['system'] == s]
        res['systems'][s] = {'overall': agg(ps),
                             'by_gold_finish': {f: agg([p for p in ps if p['gold']['finish_type'] == f]) for f in FINISHES if any(p['gold']['finish_type'] == f for p in ps)},
                             'predicted_finish_counts': dict(Counter(str(p['pred']['finish_type']) for p in ps)),
                             'finish_confusion': dict(Counter(f"{p['gold']['finish_type']} → {p['pred']['finish_type']}" for p in ps)),
                             'double_fault_overprediction': sum(p['pred']['finish_type'] == '더블폴트' and p['gold']['finish_type'] != '더블폴트' for p in ps)}
    base = {p['clip_id']: p for p in preds if p['system'] == 'base'}; lora = {p['clip_id']: p for p in preds if p['system'] == 'lora'}
    for k in METRICS:
        lo = [c for c in base if lora[c]['metrics'][k] and not base[c]['metrics'][k]]
        bo = [c for c in base if base[c]['metrics'][k] and not lora[c]['metrics'][k]]
        res['paired'][k] = {'lora_only_correct': lo, 'base_only_correct': bo, 'sign_test_p': round(sign_test(len(lo), len(bo)), 4)}
    res['per_clip'] = [{'clip_id': c, 'fold': base[c]['fold'], 'gold': base[c]['gold'], 'base': base[c]['pred'], 'lora': lora[c]['pred'],
                        'base_output': base[c]['output'], 'lora_output': lora[c]['output']} for c in base]
    ft.write_json(ROOT / 'results/summary.json', res)
    print(json.dumps({k: v for k, v in res.items() if k != 'per_clip'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', choices=FOLDS)
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--write-config', action='store_true')
    a = ap.parse_args()
    if a.write_config:
        p = ROOT / 'config.json'
        if p.exists():
            raise SystemExit('config.json 이미 있음(변경 금지)')
        p.write_text(CFG_TEXT); print('config fixed', sha(CFG_TEXT.encode()))
    elif a.summarize:
        summarize()
    else:
        run_fold(a.fold)
