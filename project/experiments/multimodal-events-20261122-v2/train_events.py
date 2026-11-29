"""멀티모달 QLoRA 본실험: 영상 8프레임 → 경기 이벤트 JSON.

설정은 CONFIG 에 사전 고정하고, 실행 시작 시 results/config.json 으로 저장한다(이미 있으면 내용이 같아야 실행).
- 학습: 추가 28개(세션 A~E + 세션 미확정 2개). 기존 18개와 선수 쌍·경기장·프레임이 모두 다름(데이터셋 v2 validation.json)
- 평가: 기존 18개(경기 M01~M04 전부 홀드아웃). 학습·증강·프롬프트 예시에 사용하지 않음. 평가 결과로 설정을 바꾸지 않음.
- 기본 모델 vs LoRA: 같은 모델 객체(어댑터 off/on), 같은 프레임·프롬프트·생성 설정
- 비전 인코더 고정, LoRA 는 언어 모델 decoder 선형층만, 최종 epoch 어댑터 사용(선택 없음)
재사용: experiments/finetune-20261121-d9de859ba5/common.py, experiments/multimodal-smoke-20261122-1160ee81/smoke_train.py(load_frames)
사용법: python -I -B train_events.py
"""
from __future__ import annotations
import gc, hashlib, json, math, platform, random, re, sys, time, traceback
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / 'experiments/finetune-20261121-d9de859ba5'))
sys.path.insert(0, str(PROJECT / 'experiments/multimodal-smoke-20261122-1160ee81'))
import common as ft  # noqa: E402
from smoke_train import load_frames  # noqa: E402  (프레임 PNG 해시 검증 + VideoMetadata)

DATASET = PROJECT / 'datasets/gold-mm-events-v2-20261122-014536-d6e349f4/tennis_mm_events_v2.jsonl'
FRAME_MANIFEST = PROJECT / 'experiments/multimodal-smoke-20261122-1160ee81/results/frame_manifest.json'
PROMPT = ('테니스 포인트 영상에서 시간 순서대로 뽑은 프레임입니다. 영상만 보고 이 포인트의 경기 이벤트를 JSON 한 줄로만 출력하세요.\n'
          '키: server_position, receiver_position, shot_count, shot_sequence, finish_type, point_winner\n'
          "- 선수는 화면 기준 '위쪽'/'아래쪽'으로만 표기\n"
          '- 랠리: shot_sequence = [{"order":번호,"player_position":...,"shot":타구 종류}], shot_count = 타구 수\n'
          '- 서브로 끝난 포인트: shot_sequence = [{"attempt":번호,"player_position":...,"shot":"서브","result":...}], '
          '서비스 위너에서 리시버가 공을 쳤으면 끝에 {"player_position":...,"shot":"리턴"} 추가\n'
          '- 더블폴트는 shot_count 0, 서브 에이스는 1, 리턴을 친 서비스 위너는 2\n'
          '- finish_type: 위너, 네트 실수, 아웃, 더블폴트, 서브 에이스, 서비스 위너 중 하나\n'
          'JSON 외의 설명은 쓰지 마세요.')
CONFIG = {
    'dataset': str(DATASET), 'dataset_sha256': 'd6e349f42acd171f98e42c16bf2ddd3768b0477c68a63cdf161062f766170cde',
    'frame_manifest': str(FRAME_MANIFEST), 'frames_per_clip': 8, 'frame_max_side': 640,
    'model': ft.MODEL_ID, 'revision': ft.REVISION, 'quantization': 'NF4 double quant, bf16 compute; visual & lm_head not quantized',
    'train_selection': "data_source == 'additional_28' (28)", 'eval_selection': "data_source == 'original_18' (18)",
    'lora': {'r': 16, 'alpha': 32, 'dropout': 0.05, 'target_modules_regex': ft.TARGET_MODULES, 'vision_encoder': 'frozen'},
    'epochs': 5, 'batch_size': 1, 'gradient_accumulation': 4, 'learning_rate': 1e-4, 'optimizer': 'AdamW', 'scheduler': 'constant',
    'max_grad_norm': 1.0, 'seed': 42, 'gradient_checkpointing': 'non-reentrant', 'augmentation': None,
    'adapter_selection': 'final epoch only (no evaluation-based selection, no early stopping)',
    'generation': {'do_sample': False, 'max_new_tokens': 1024, 'repetition_penalty': 1.0, 'use_cache': True},
    'prompt': PROMPT, 'fewshot_examples': 0,
    'json_parsing': 'strict = json.loads(전체 출력); 지표 계산은 코드펜스 제거 후 첫 번째 {...} 객체를 파싱(실패 시 모든 항목 오답)',
    'metrics': ['json_valid_strict', 'json_parsed', 'server_position', 'point_winner', 'finish_type', 'last_hitter',
                'shot_count_exact', 'shot_count_within_1', 'core3 (server+winner+finish 모두 정답)'],
}
ADAPTER_DIR = ROOT / 'adapters/final'
RESULTS = ROOT / 'results'


def sha(b): return hashlib.sha256(b).hexdigest()


def target_of(r): return json.dumps(ft.event_view(r), ensure_ascii=False, separators=(',', ':'))


def encode(processor, clip, answer=None):
    import numpy as np, torch
    pixels, meta = load_frames(clip)
    messages = [{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': PROMPT}]}]
    ptxt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    b = dict(processor(text=[ptxt], videos=[pixels], video_metadata=[meta], do_sample_frames=False, do_resize=False, return_tensors='pt'))
    grid = b['video_grid_thw'][0].tolist(); vt = int(np.prod(grid)) // processor.video_processor.merge_size ** 2
    if int(b['input_ids'].eq(processor.tokenizer.convert_tokens_to_ids('<|video_pad|>')).sum()) != vt:
        raise RuntimeError('video token mismatch')
    info = {'video_grid_thw': grid, 'video_tokens': vt, 'prompt_tokens': int(b['input_ids'].shape[1])}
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
    return b, info, ptxt


def parse(text):
    strict = None
    try:
        strict = json.loads(text)
    except Exception:
        pass
    t = re.sub(r'^```(?:json)?|```$', '', text.strip(), flags=re.M).strip()
    obj = None
    start = t.find('{')
    if start >= 0:
        try:
            obj, _ = json.JSONDecoder().raw_decode(t[start:])
        except Exception:
            obj = None
    return isinstance(strict, dict), obj if isinstance(obj, dict) else None


def score(text, r):
    strict, p = parse(text)
    gold = {'server_position': r['server_position'], 'point_winner': r['point_winner'], 'finish_type': r['finish_type'],
            'last_hitter': r['last_hitter_position'], 'shot_count': r['shot_count']}
    pred = {k: None for k in gold}
    if p:
        for k in ('server_position', 'point_winner', 'finish_type', 'shot_count'):
            pred[k] = p.get(k)
        seq = p.get('shot_sequence')
        if isinstance(seq, list) and seq and isinstance(seq[-1], dict):
            pred['last_hitter'] = seq[-1].get('player_position')
    m = {'json_valid_strict': strict, 'json_parsed': p is not None}
    for k in ('server_position', 'point_winner', 'finish_type', 'last_hitter'):
        m[k] = pred[k] == gold[k]
    sc = pred['shot_count']
    m['shot_count_exact'] = isinstance(sc, int) and not isinstance(sc, bool) and sc == gold['shot_count']
    m['shot_count_within_1'] = isinstance(sc, int) and not isinstance(sc, bool) and abs(sc - gold['shot_count']) <= 1
    m['core3'] = m['server_position'] and m['point_winner'] and m['finish_type']
    return m, pred, gold


METRICS = ['json_valid_strict', 'json_parsed', 'server_position', 'point_winner', 'finish_type', 'last_hitter',
           'shot_count_exact', 'shot_count_within_1', 'core3']


def aggregate(items):
    n = len(items)
    return {'n': n, **{k: {'correct': sum(i[k] for i in items), 'rate': round(sum(i[k] for i in items) / n, 3)} for k in METRICS}} if n else {'n': 0}


def sign_test(b, c):
    """양측 정확 이항(부호) 검정: b=LoRA만 정답, c=기본만 정답."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training
    from safetensors.torch import load_file
    RESULTS.mkdir(exist_ok=True)
    cfg_path = RESULTS / 'config.json'
    cfg_text = json.dumps(CONFIG, ensure_ascii=False, indent=2) + '\n'
    if cfg_path.exists() and cfg_path.read_text() != cfg_text:
        raise SystemExit('사전 고정 설정과 다름 — 설정 변경 금지')
    for p in (ADAPTER_DIR, RESULTS / 'training_report.json', RESULTS / 'predictions.jsonl', RESULTS / 'metrics.json'):
        if p.exists():
            raise FileExistsError(f'기존 결과 보존: {p}')
    cfg_path.write_text(cfg_text)
    if sha(DATASET.read_bytes()) != CONFIG['dataset_sha256']:
        raise SystemExit('데이터셋 해시 불일치')
    rows = [json.loads(l) for l in DATASET.read_text().splitlines() if l.strip()]
    clips = json.loads(FRAME_MANIFEST.read_text())['clips']
    train = [r for r in rows if r['data_source'] == 'additional_28']
    test = [r for r in rows if r['data_source'] == 'original_18']
    rep = {'status': 'running', 'config_sha256': sha(cfg_text.encode()), 'platform': platform.platform(),
           'packages': {n: version(n) for n in ('torch', 'transformers', 'peft', 'bitsandbytes', 'accelerate')},
           'gpu': torch.cuda.get_device_name(0), 'train_ids': [r['clip_id'] for r in train], 'test_ids': [r['clip_id'] for r in test],
           'steps': [], 'epochs': [], 'log': []}

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {m}"; print(line, flush=True); rep['log'].append(line)

    def save():
        ft.write_json(RESULTS / 'training_report.json', rep)

    # ---- 분리·유출 검사 ----
    groups = lambda rs: {r['session_id'] or f"unconfirmed:{r['clip_id']}" for r in rs}
    vid = lambda rs: {hashlib.sha256(Path(r['video_path']).read_bytes()).hexdigest() for r in rs}
    frames = lambda rs: {f['rgb_sha256'] for r in rs for f in clips[r['clip_id']]['frames']}
    leak = {'train_groups': sorted(groups(train)), 'test_groups': sorted(groups(test)), 'group_overlap': sorted(groups(train) & groups(test)),
            'clip_overlap': sorted({r['clip_id'] for r in train} & {r['clip_id'] for r in test}),
            'video_sha256_overlap': len(vid(train) & vid(test)), 'frame_rgb_overlap': len(frames(train) & frames(test)),
            'test_answer_in_prompt': any(target_of(r) in PROMPT or r['clip_id'] in PROMPT for r in test),
            'fewshot_examples': 0, 'augmentation': None,
            'unconfirmed_train_sessions_note': 'ADD_12(워싱턴)·ADD_25(토리노)는 세션 미확정이나 평가 18개의 경기장(빈·멜버른·베이징)과 다름'}
    rep['split_checks'] = leak
    if leak['group_overlap'] or leak['clip_overlap'] or leak['video_sha256_overlap'] or leak['frame_rgb_overlap'] or leak['test_answer_in_prompt']:
        raise RuntimeError(f'분리 검사 실패 {leak}')
    log(f"split OK · train {len(train)} ({len(groups(train))} groups) · test {len(test)} {sorted(groups(test))}")
    random.seed(CONFIG['seed']); torch.manual_seed(CONFIG['seed'])
    try:
        processor = ft.load_processor()
        tb = [(encode(processor, clips[r['clip_id']], target_of(r)), r['clip_id']) for r in train]
        tb = [((b, i), c) for (b, i, _), c in tb]
        rep['token_counts'] = {c: {'prompt': i['prompt_tokens'], 'answer': i['supervised_tokens']} for (b, i), c in tb}
        log(f"encoded {len(tb)} train · max total tokens {max(i['prompt_tokens'] + i['supervised_tokens'] for (b, i), _ in tb)}")
        torch.cuda.reset_peak_memory_stats(0)
        model = ft.load_base(training=True)
        rep['gpu_after_load'] = ft.gpu_memory()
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
        rep['lora_checks'] = checks; rep['trainable_parameters'] = sum(p.numel() for _, p in trainable)
        if checks['targeted_modules'] != ft.EXPECTED_TARGETS or not all(v for v in checks.values() if isinstance(v, bool)):
            raise RuntimeError(f'LoRA 검사 실패 {checks}')
        params = [p for _, p in trainable]
        opt = torch.optim.AdamW(params, lr=CONFIG['learning_rate'])
        acc = CONFIG['gradient_accumulation']; rng = random.Random(CONFIG['seed']); step = 0; t_train = time.perf_counter()
        for epoch in range(1, CONFIG['epochs'] + 1):
            model.train(); order = list(range(len(tb))); rng.shuffle(order); ep_losses = []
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
                                     'seconds': round(time.perf_counter() - t0, 2), 'peak_allocated_bytes': torch.cuda.max_memory_allocated(0)})
                ep_losses += losses
                log(f"ep {epoch} step {step} loss {ml:.4f} gn {float(norm):.3f} peak {torch.cuda.max_memory_allocated(0) / 2**30:.2f} GiB")
            el = sum(l * t for l, t in ep_losses) / sum(t for _, t in ep_losses)
            rep['epochs'].append({'epoch': epoch, 'train_loss_running': el}); save()
        rep['training_seconds'] = round(time.perf_counter() - t_train, 1)
        rep['visual_unchanged'] = vis_sig() == vis0
        rep['training_peak_gpu'] = ft.gpu_memory()
        if not rep['visual_unchanged']:
            raise RuntimeError('vision encoder changed')
        model.save_pretrained(ADAPTER_DIR, safe_serialization=True)
        f = ADAPTER_DIR / 'adapter_model.safetensors'
        rep['adapter'] = {'dir': str(ADAPTER_DIR), 'bytes': f.stat().st_size, 'sha256': sha(f.read_bytes())}
        log(f"trained {step} steps in {rep['training_seconds']}s · adapter saved · peak {rep['training_peak_gpu']['peak_allocated_bytes'] / 2**30:.2f} GiB alloc / "
            f"{rep['training_peak_gpu']['peak_reserved_bytes'] / 2**30:.2f} GiB reserved")
        save()
        saved = load_file(f)
        del model, opt, params, trainable, visual, loss
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(0)
        model = PeftModel.from_pretrained(ft.load_base(training=False), ADAPTER_DIR); model.eval()
        st = get_peft_model_state_dict(model)
        eq = sum(k in st and torch.equal(saved[k].cpu(), st[k].detach().cpu()) for k in saved)
        rep['reload'] = {'saved': len(saved), 'bitwise_equal': eq, 'all_equal': eq == len(saved) == len(st)}
        if not rep['reload']['all_equal']:
            raise RuntimeError('reload mismatch')
        log(f'reload OK {eq}/{len(saved)}'); save()

        # ---- 평가: 기존 18개, 기본 vs LoRA 동일 조건 ----
        preds = []; G = CONFIG['generation']
        for r in test:
            b, info, _ = encode(processor, clips[r['clip_id']])
            b = {k: v.to(0) for k, v in b.items()}
            for system in ('base', 'lora'):
                t0 = time.perf_counter()
                if system == 'base':
                    with model.disable_adapter():
                        text, stats = ft.generate(model, processor, b, max_new_tokens=G['max_new_tokens'])
                else:
                    text, stats = ft.generate(model, processor, b, max_new_tokens=G['max_new_tokens'])
                m, pred, gold = score(text, r)
                row = {'clip_id': r['clip_id'], 'session_id': r['session_id'], 'finish_type': r['finish_type'], 'system': system,
                       'output': text, 'generated_tokens': stats['generated_tokens'], 'ended_with_eos': stats['ended_with_eos'],
                       'reached_token_limit': stats['reached_token_limit'], 'seconds': round(time.perf_counter() - t0, 1),
                       'input_tokens': info['prompt_tokens'], 'pred': pred, 'gold': gold, 'gold_json': target_of(r), 'metrics': m}
                preds.append(row)
                log(f"{r['clip_id']} [{system}] {row['seconds']}s tok {stats['generated_tokens']} core3={m['core3']} · {text[:160]}")
            with open(RESULTS / 'predictions.jsonl', 'a', encoding='utf-8') as fh:
                for row in preds[-2:]:
                    fh.write(json.dumps(row, ensure_ascii=False) + '\n')
        rep['eval_peak_gpu'] = ft.gpu_memory()
        metrics = {'eval_set': 'original_18 (sessions M01-M04, all held out)', 'systems': {}}
        for system in ('base', 'lora'):
            items = [p['metrics'] for p in preds if p['system'] == system]
            by = lambda key: {v: aggregate([p['metrics'] for p in preds if p['system'] == system and p[key] == v])
                              for v in sorted({p[key] for p in preds})}
            metrics['systems'][system] = {'overall': aggregate(items), 'by_finish_type': by('finish_type'), 'by_session': by('session_id'),
                                          'token_limit_hits': sum(p['reached_token_limit'] for p in preds if p['system'] == system)}
        paired = {}
        for k in METRICS:
            bm = {p['clip_id']: p['metrics'][k] for p in preds if p['system'] == 'base'}
            lm = {p['clip_id']: p['metrics'][k] for p in preds if p['system'] == 'lora'}
            b_only = sum(lm[c] and not bm[c] for c in bm); a_only = sum(bm[c] and not lm[c] for c in bm)
            paired[k] = {'lora_only_correct': b_only, 'base_only_correct': a_only, 'sign_test_p_two_sided': round(sign_test(b_only, a_only), 4)}
        metrics['paired_lora_vs_base'] = paired
        metrics['limitations'] = ['평가 18개는 4경기뿐이라 통계적 검정력이 매우 낮음',
                                  '방송 점수판(점수 변화)·판정 그래픽(OUT 등)이 프레임에 포함되어 득점 선수·종료 방식 판단에 영향을 줄 수 있음',
                                  '학습 28개는 서브로 끝난 포인트가 18개(에이스 6·서비스 위너 8·더블폴트 4)로 평가 18개(랠리 17·더블폴트 1)와 분포가 다름',
                                  '8프레임(경기 구간 균등 간격)은 긴 랠리의 타구를 모두 담지 못함']
        ft.write_json(RESULTS / 'metrics.json', metrics)
        rep['status'] = 'success'; save(); log('done')
    except torch.cuda.OutOfMemoryError as e:
        rep['status'] = 'oom'; rep['error'] = str(e)[:2000]; rep['gpu_at_error'] = ft.gpu_memory(); save(); raise
    except Exception:
        rep['status'] = 'failed'; rep['error'] = traceback.format_exc()[-4000:]; save(); raise


if __name__ == '__main__':
    main()
