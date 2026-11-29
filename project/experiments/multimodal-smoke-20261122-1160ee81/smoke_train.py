"""멀티모달 QLoRA smoke 테스트: 영상 프레임 8장 → 검수된 경기 이벤트 JSON.

- 모델: 로컬 캐시 Qwen3-VL-4B-Instruct (고정 revision, 다운로드 없음)
- NF4 4bit(언어 모델), 비전 인코더·lm_head 비양자화·고정. LoRA 는 언어 모델 decoder 선형층에만.
- 학습: 같은 경기 그룹(match_session_M01) 2개 → 옵티마이저 1스텝(역전파 확인)
- 어댑터 저장 → GPU 해제 → 기본 모델+어댑터 재로딩 → 텐서 비트 단위 비교
- 추론: 학습에 쓰지 않은 다른 경기 그룹(match_session_M04) 영상 + 경기 정보 없는 추가 영상 1개
재사용: experiments/finetune-20261121-d9de859ba5/common.py (NF4 로더·LoRA 대상 정규식·event_view, 읽기 전용 import)
        LLM/Tennis_VLM_Final/forehand_vlm.py 의 비디오 인코딩 방식(VideoMetadata, do_sample_frames=False, 접두부만 처리 후 정답 토큰 연결)
사용법: python -I -B smoke_train.py
"""
from __future__ import annotations
import gc, hashlib, json, os, platform, sys, time, traceback
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
FT = PROJECT / 'experiments/finetune-20261121-d9de859ba5'
sys.path.insert(0, str(FT))
import common as ft  # noqa: E402  (HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE=1 설정 포함)

DATASET = PROJECT / 'datasets/gold-combined-20261122-012046-1160ee81/tennis_commentary_combined_reviewed.jsonl'
DATASET_SHA256 = '1160ee812b892f1d280aadfe53d30b7241579afa9143d26d31ce26eb54a18269'
MANIFEST = ROOT / 'results/frame_manifest.json'
TRAIN_IDS = ('M01_P04', 'M01_P05')          # 그룹 match_session_M01
HELDOUT_IDS = ('M04_P04',)                  # 그룹 match_session_M04 (학습 그룹과 다름)
EXTRA_IDS = ('ADD_15',)                     # 경기 정보 없음(그룹 unknown) — 학습 미사용, 추론 실행 확인용
ADAPTER_DIR = ROOT / 'adapters/smoke'
REPORT = ROOT / 'results/smoke_report.json'
LR, RANK, ALPHA, DROPOUT, SEED = 1e-4, 16, 32, 0.0, 42
MAX_NEW_TOKENS = 384
PROMPT = ('테니스 포인트 영상에서 시간 순서대로 뽑은 프레임입니다. 영상만 보고 이 포인트의 경기 이벤트를 JSON 한 줄로만 출력하세요.\n'
          '키: server_position, receiver_position, shot_count, shot_sequence, finish_type, point_winner\n'
          "- 선수는 화면 기준 '위쪽'/'아래쪽'으로만 표기\n"
          '- 랠리: shot_sequence = [{"order":번호,"player_position":...,"shot":타구 종류}], shot_count = 타구 수\n'
          '- 서브로 끝난 포인트: shot_sequence = [{"attempt":번호,"player_position":...,"shot":"서브","result":...}]\n'
          '- finish_type: 위너, 네트 실수, 아웃, 더블폴트, 서브 에이스, 서비스 위너 중 하나\n'
          'JSON 외의 설명은 쓰지 마세요.')


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def group_of(r):
    return r['session_id'] or f"unknown:{r['clip_id']}"   # 경기 정보가 없으면 추측하지 않고 개별 미상 그룹


def target_of(r):
    return json.dumps(ft.event_view(r), ensure_ascii=False, separators=(',', ':'))


def load_frames(clip):
    import numpy as np, torch, cv2
    from transformers.video_utils import VideoMetadata
    arrays = []
    for f in clip['frames']:
        data = (ROOT / f['file']).read_bytes()
        if sha(data) != f['png_sha256']:
            raise RuntimeError(f"frame hash mismatch {f['file']}")
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if sha(rgb.tobytes()) != f['rgb_sha256']:
            raise RuntimeError(f"decoded RGB mismatch {f['file']}")
        arrays.append(rgb)
    pixels = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()
    idx = [f['source_index'] for f in clip['frames']]
    meta = VideoMetadata(total_num_frames=clip['source_frames'], fps=clip['source_fps'],
                         duration=clip['source_frames'] / clip['source_fps'], frames_indices=idx)
    return pixels, meta


def encode(processor, clip, answer=None):
    """forehand_vlm.encode_video 와 같은 방식: 영상 포함 접두부만 processor 로 처리, 정답은 토큰 뒤에 연결."""
    import numpy as np, torch
    pixels, meta = load_frames(clip)
    messages = [{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': PROMPT}]}]
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = dict(processor(text=[prompt_text], videos=[pixels], video_metadata=[meta],
                           do_sample_frames=False, do_resize=False, return_tensors='pt'))
    if 'pixel_values_videos' not in batch or 'video_grid_thw' not in batch:
        raise RuntimeError('video tensors missing')
    grid = batch['video_grid_thw'][0].tolist()
    vt = int(np.prod(grid)) // processor.video_processor.merge_size ** 2
    vid_id = processor.tokenizer.convert_tokens_to_ids('<|video_pad|>')
    if int(batch['input_ids'].eq(vid_id).sum()) != vt or vt <= 0:
        raise RuntimeError('video token count mismatch')
    info = {'video_grid_thw': grid, 'video_tokens': vt, 'prompt_tokens': int(batch['input_ids'].shape[1]),
            'pixel_values_videos_shape': list(batch['pixel_values_videos'].shape)}
    if answer is not None:
        full = processor.apply_chat_template(messages + [{'role': 'assistant', 'content': [{'type': 'text', 'text': answer}]}],
                                             tokenize=False, add_generation_prompt=False)
        if not full.startswith(prompt_text):
            raise ValueError('assistant turn does not start after the generation prefix')
        suffix = processor.tokenizer(full[len(prompt_text):], add_special_tokens=False, return_tensors='pt')['input_ids']
        prefix = batch['input_ids']
        batch['input_ids'] = torch.cat((prefix, suffix), 1)
        batch['attention_mask'] = torch.ones_like(batch['input_ids'])
        if 'mm_token_type_ids' in batch:
            m = batch['mm_token_type_ids']
            batch['mm_token_type_ids'] = torch.cat((m, torch.zeros_like(suffix, dtype=m.dtype)), 1)
        batch['labels'] = torch.cat((torch.full_like(prefix, -100), suffix), 1)
        info['supervised_tokens'] = int(suffix.shape[1])
    return batch, info, prompt_text


def compare(pred_text, r):
    try:
        p = json.loads(pred_text)
    except Exception:
        return {'valid_json': False}
    g = ft.event_view(r)
    out = {'valid_json': True}
    for k in ('server_position', 'point_winner', 'finish_type', 'shot_count'):
        out[k] = {'pred': p.get(k) if isinstance(p, dict) else None, 'gold': g[k],
                  'match': isinstance(p, dict) and p.get(k) == g[k]}
    return out


def main():
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training
    from safetensors.torch import load_file
    if ADAPTER_DIR.exists() or REPORT.exists():
        raise FileExistsError(f'기존 결과 보존: {ADAPTER_DIR} 또는 {REPORT} 가 이미 있습니다')
    if sha(DATASET.read_bytes()) != DATASET_SHA256:
        raise SystemExit('합본 데이터셋 해시 불일치')
    torch.manual_seed(SEED)
    rows = {r['clip_id']: r for r in map(json.loads, DATASET.read_text().splitlines())}
    clips = json.loads(MANIFEST.read_text())['clips']
    report = {'status': 'running', 'task': 'video frames (8) -> reviewed event JSON', 'model': ft.MODEL_ID, 'revision': ft.REVISION,
              'dataset': str(DATASET), 'dataset_sha256': DATASET_SHA256, 'frame_manifest_sha256': sha(MANIFEST.read_bytes()),
              'platform': platform.platform(), 'packages': {n: version(n) for n in ('torch', 'transformers', 'peft', 'bitsandbytes', 'accelerate')},
              'gpu': torch.cuda.get_device_name(0), 'prompt': PROMPT, 'train_ids': TRAIN_IDS, 'heldout_ids': HELDOUT_IDS,
              'extra_inference_ids': EXTRA_IDS, 'hyper': {'lr': LR, 'r': RANK, 'alpha': ALPHA, 'dropout': DROPOUT, 'seed': SEED,
                                                           'optimizer': 'AdamW', 'steps': 1, 'batch': 1, 'accumulation': len(TRAIN_IDS)},
              'log': []}

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"; print(line, flush=True); report['log'].append(line)

    def save():
        ft.write_json(REPORT, report)

    # ---- 데이터 분리·유출 검사 ----
    train, held, extra = ([rows[i] for i in ids] for ids in (TRAIN_IDS, HELDOUT_IDS, EXTRA_IDS))
    tg = {group_of(r) for r in train}; eg = {group_of(r) for r in held + extra}
    frame_hashes = lambda rs: {f['rgb_sha256'] for r in rs for f in clips[r['clip_id']]['frames']}
    vid_hash = lambda rs: {hashlib.sha256(Path(r['video_path']).read_bytes()).hexdigest() for r in rs}
    targets_eval = [target_of(r) for r in held + extra]
    leak = {'train_groups': sorted(tg), 'eval_groups': sorted(eg), 'group_overlap': sorted(tg & eg),
            'clip_overlap': sorted(set(TRAIN_IDS) & set(HELDOUT_IDS + EXTRA_IDS)),
            'video_sha256_overlap': len(vid_hash(train) & vid_hash(held + extra)),
            'frame_rgb_sha256_overlap': len(frame_hashes(train) & frame_hashes(held + extra)),
            'prompt_is_identical_constant_for_all_clips': True,
            'eval_answer_or_id_in_prompt': any(t in PROMPT for t in targets_eval) or any(r['clip_id'] in PROMPT for r in held + extra),
            'unknown_group_note': '추가 영상(ADD_xx)은 원본 경기 정보가 없어 개별 미상 그룹으로 둠. 기존 M01 과 같은 경기인지 확인 불가 → 추론 실행 확인용으로만 사용'}
    report['split_checks'] = leak
    if leak['group_overlap'] or leak['clip_overlap'] or leak['video_sha256_overlap'] or leak['frame_rgb_sha256_overlap'] or leak['eval_answer_or_id_in_prompt']:
        raise RuntimeError(f'데이터 분리 검사 실패: {leak}')
    log(f"split OK · train groups {sorted(tg)} · eval groups {sorted(eg)}")

    try:
        processor = ft.load_processor()
        train_batches, prompts = [], set()
        for r in train:
            b, info, ptxt = encode(processor, clips[r['clip_id']], target_of(r))
            prompts.add(ptxt.split('<|vision_end|>')[-1]); train_batches.append((b, info))
        held_batches = []
        for r in held + extra:
            b, info, ptxt = encode(processor, clips[r['clip_id']], target_of(r))
            prompts.add(ptxt.split('<|vision_end|>')[-1]); held_batches.append((b, info))
        report['prompt_text_after_video_variants'] = len(prompts)
        if len(prompts) != 1:
            raise RuntimeError('clip 마다 프롬프트 텍스트가 다름(유출 위험)')
        report['inputs'] = {r['clip_id']: info for r, (_, info) in zip(train + held + extra, train_batches + held_batches)}
        report['train_targets'] = {r['clip_id']: target_of(r) for r in train}
        log('frame input OK · ' + ', '.join(f"{c}: grid {i['video_grid_thw']} video_tokens {i['video_tokens']} total {i['prompt_tokens'] + i.get('supervised_tokens', 0)}"
                                           for c, i in report['inputs'].items()))
        save()

        torch.cuda.reset_peak_memory_stats(0)
        report['gpu_before_load'] = ft.gpu_memory()
        t = time.perf_counter(); model = ft.load_base(training=True)
        report['load_seconds'] = round(time.perf_counter() - t, 1); report['gpu_after_load'] = ft.gpu_memory()
        log(f"base loaded {report['load_seconds']}s · alloc {report['gpu_after_load']['allocated_bytes'] / 2**30:.2f} GiB")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False})
        model.model.visual.to(dtype=torch.bfloat16)
        model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=RANK, lora_alpha=ALPHA, lora_dropout=DROPOUT, bias='none',
                                                 target_modules=ft.TARGET_MODULES))
        targeted = sorted(model.targeted_module_names)
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        visual = [(n, p) for n, p in model.named_parameters() if '.visual.' in n]
        vis_before = sha(b''.join(p.detach().float().cpu().numpy().tobytes() for _, p in visual[:: max(1, len(visual) // 40)]))
        checks = {'targeted_modules': len(targeted), 'expected': ft.EXPECTED_TARGETS,
                  'all_targets_in_language_model': all('.language_model.layers.' in n for n in targeted),
                  'no_visual_target': not any('visual' in n for n in targeted),
                  'only_lora_trainable': all('lora_' in n for n, _ in trainable),
                  'visual_params_frozen': not any(p.requires_grad for _, p in visual), 'visual_param_tensors': len(visual)}
        report['lora_checks'] = checks
        report['trainable_parameters'] = sum(p.numel() for _, p in trainable)
        if checks['targeted_modules'] != ft.EXPECTED_TARGETS or not all(v for v in checks.values() if isinstance(v, bool)):
            raise RuntimeError(f'LoRA 대상 검사 실패 {checks}')
        log(f"LoRA {len(targeted)} modules · trainable {report['trainable_parameters']:,} · vision encoder frozen ({len(visual)} tensors)")
        params = [p for _, p in trainable]
        opt = torch.optim.AdamW(params, lr=LR)

        def loss_of(item):
            b, _ = item
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(**{k: v.to(0) for k, v in b.items()}).loss
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('non-finite loss')
            return loss

        @torch.no_grad()
        def losses(batches):
            model.eval(); return [round(float(loss_of(x)), 5) for x in batches]

        report['loss_before'] = {'train': losses(train_batches), 'heldout_logged_only': losses(held_batches)}
        log(f"loss before · train {report['loss_before']['train']} · held-out {report['loss_before']['heldout_logged_only']}")
        b_before = {n: p.detach().clone() for n, p in trainable if 'lora_B' in n}
        model.train(); opt.zero_grad(set_to_none=True)
        tokens = sum(i['supervised_tokens'] for _, i in train_batches); step_losses = []
        t = time.perf_counter()
        for item in train_batches:
            loss = loss_of(item); (loss * (item[1]['supervised_tokens'] / tokens)).backward(); step_losses.append(float(loss.detach()))
        with_grad = sum(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in params)
        visual_grads = sum(p.grad is not None for _, p in visual)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        changed = sum(bool((p.detach() - b_before[n]).abs().max() > 0) for n, p in trainable if 'lora_B' in n)
        vis_after = sha(b''.join(p.detach().float().cpu().numpy().tobytes() for _, p in visual[:: max(1, len(visual) // 40)]))
        report['step'] = {'losses': step_losses, 'grad_norm_before_clip': float(norm), 'lora_tensors_with_nonzero_grad': with_grad,
                          'lora_tensors_total': len(params), 'lora_B_changed': changed, 'lora_B_total': len(b_before),
                          'visual_tensors_with_grad': visual_grads, 'visual_sample_unchanged': vis_before == vis_after,
                          'seconds': round(time.perf_counter() - t, 1), 'peak_allocated_bytes': torch.cuda.max_memory_allocated(0),
                          'peak_reserved_bytes': torch.cuda.max_memory_reserved(0)}
        report['loss_after'] = {'train': losses(train_batches), 'heldout_logged_only': losses(held_batches)}
        report['training_peak_gpu'] = ft.gpu_memory()
        log(f"step 1 · loss {step_losses} · grad_norm {float(norm):.4f} · {with_grad}/{len(params)} LoRA grads · B changed {changed}/{len(b_before)} · "
            f"visual grads {visual_grads} · peak {torch.cuda.max_memory_allocated(0) / 2**30:.2f} GiB alloc / {torch.cuda.max_memory_reserved(0) / 2**30:.2f} GiB reserved")
        log(f"loss after · train {report['loss_after']['train']} · held-out {report['loss_after']['heldout_logged_only']}")
        if with_grad == 0 or changed == 0 or visual_grads or vis_before != vis_after:
            raise RuntimeError('gradient/update check failed')
        model.save_pretrained(ADAPTER_DIR, safe_serialization=True)
        f = ADAPTER_DIR / 'adapter_model.safetensors'
        report['adapter'] = {'dir': str(ADAPTER_DIR), 'bytes': f.stat().st_size, 'sha256': sha(f.read_bytes()),
                             'target_modules': json.loads((ADAPTER_DIR / 'adapter_config.json').read_text())['target_modules']}
        save()

        saved = load_file(f)
        del model, opt, params, trainable, visual, b_before, loss
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(0)
        report['gpu_after_release'] = ft.gpu_memory()
        reloaded = PeftModel.from_pretrained(ft.load_base(training=False), ADAPTER_DIR); reloaded.eval()
        state = get_peft_model_state_dict(reloaded)
        eq = sum(k in state and torch.equal(saved[k].cpu(), state[k].detach().cpu()) for k in saved)
        report['reload'] = {'saved_tensors': len(saved), 'reloaded_tensors': len(state), 'bitwise_equal': eq,
                            'all_equal': eq == len(saved) == len(state), 'gpu_after_reload': ft.gpu_memory()}
        if not report['reload']['all_equal']:
            raise RuntimeError('reloaded adapter differs')
        log(f"adapter saved {report['adapter']['bytes'] / 2**20:.1f} MiB · reload {eq}/{len(saved)} tensors bitwise equal")
        save()

        # ---- 추론: 학습에 쓰지 않은 영상 (같은 프롬프트, base vs LoRA) ----
        report['inference'] = {}
        for r in held + extra:
            b, info, _ = encode(processor, clips[r['clip_id']])
            b = {k: v.to(0) for k, v in b.items()}
            outs = {}
            for system in ('base', 'lora'):
                t = time.perf_counter()
                if system == 'base':
                    with reloaded.disable_adapter():
                        text, stats = ft.generate(reloaded, processor, b, max_new_tokens=MAX_NEW_TOKENS)
                else:
                    text, stats = ft.generate(reloaded, processor, b, max_new_tokens=MAX_NEW_TOKENS)
                outs[system] = {'text': text, 'stats': {k: v for k, v in stats.items() if k != 'settings'},
                                'seconds': round(time.perf_counter() - t, 1), 'vs_gold': compare(text, r)}
                log(f"{r['clip_id']} [{system}] {outs[system]['seconds']}s · {text[:300]}")
            report['inference'][r['clip_id']] = {'group': group_of(r), 'used_in_training': False, 'gold': target_of(r),
                                                 'input_tokens': info['prompt_tokens'], 'outputs': outs}
            save()
        report['inference_peak_gpu'] = ft.gpu_memory()
        report['status'] = 'success'
    except torch.cuda.OutOfMemoryError as e:
        report['status'] = 'oom'; report['error'] = str(e)[:2000]; report['gpu_at_error'] = ft.gpu_memory()
        log('CUDA OOM — 중단'); save(); raise
    except Exception as e:
        report['status'] = 'failed'; report['error'] = traceback.format_exc()[-4000:]
        log(f'실패: {e}'); save(); raise
    save(); log('smoke test finished')


if __name__ == '__main__':
    main()
