"""TennisVL 신규 QLoRA 학습기 — core3_fold.run_fold 의 학습 루프·검사를 그대로 따르되
(1) 클립을 스텝마다 인코딩(3,000개 사전 인코딩은 RAM 31GB 초과) (2) 에포크마다 어댑터 저장(검증 세트로 선택) (3) 5항목 프롬프트.
재사용: core3_fold.encode(프롬프트만 교체)·ft.load_base/load_processor/gpu_memory/EXPECTED_TARGETS, v3 config 의 LoRA·lr·acc·grad clip.
사용:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -I -B train.py probe
  ... train.py train --tag smoke --limit 40 --epochs 1
  ... train.py train --tag r1 --epochs 2 [--sampler balanced_pw]"""
from __future__ import annotations
import _thread, argparse, gc, hashlib, json, os, queue, random, subprocess, sys, threading, time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent
sys.path.insert(0, str(EXP / 'multimodal-core3-20261122'))
import core3_fold as c3  # noqa: E402
ft = c3.ft
V3CFG = json.loads((EXP / 'mm-retrain-prep-20261124/config.json').read_text())
G = 2 ** 30; LIMIT = 11.0 * G
PROMPT5 = ('테니스 포인트 영상에서 시간 순서대로 뽑은 프레임입니다. 영상만 보고 아래 다섯 항목을 JSON 한 줄로만 출력하세요.\n'
           '{"server": 서브한 선수, "shot_count": 랠리 타구 수, "last_shot": 마지막 타구 종류, "end_phase": 종료 단계, "point_winner": 포인트를 딴 선수}\n'
           "- 선수는 화면 기준 '위쪽' 또는 '아래쪽'\n"
           '- shot_count: 서브를 포함한 타구 수(정수, 12 이상이면 12)\n'
           '- last_shot: 서브, 포핸드, 백핸드 중 하나\n'
           '- end_phase: 서브 종료(에이스·더블폴트·리턴 실패) 또는 랠리 종료\n'
           'JSON 외의 설명은 쓰지 마세요.')
KEYS = ('server', 'shot_count', 'last_shot', 'end_phase', 'point_winner')


def target_text(t):
    return json.dumps({k: t[k] for k in KEYS}, ensure_ascii=False, separators=(',', ':'))


def sha(b): return hashlib.sha256(b).hexdigest()
def rd(p): return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def gpu_free_or_exit():
    if os.environ.get('PYTORCH_CUDA_ALLOC_CONF') != 'expandable_segments:True':
        raise SystemExit('PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True 필요')
    q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'], capture_output=True, text=True, check=True).stdout.strip()
    if q: raise SystemExit(f'GPU 사용 중:\n{q}')


def watchdog(tag):   # hier-finish-20261125/hier.py watchdog 과 동일 동작
    import torch
    st = {'max_reserved_gib': 0.0, 'tripped': False}

    def loop():
        while True:
            try: m = torch.cuda.max_memory_reserved(0)
            except Exception: m = 0  # noqa: E701
            st['max_reserved_gib'] = max(st['max_reserved_gib'], m / G)
            if m > LIMIT and not st['tripped']:
                st['tripped'] = True; (ROOT / 'logs').mkdir(exist_ok=True)
                (ROOT / f'logs/{tag}_memory_abort.json').write_text(json.dumps({'reserved_bytes': m, 'at': time.strftime('%H:%M:%S')}))
                print(f'!! 예약 메모리 {m / G:.2f} GiB > 11 GiB — 중단', flush=True); _thread.interrupt_main(); return
            time.sleep(0.05)
    threading.Thread(target=loop, daemon=True).start(); return st


def build_model():
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    model = prepare_model_for_kbit_training(ft.load_base(training=True), use_gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False})
    model.model.visual.to(dtype=torch.bfloat16); L = V3CFG['lora']
    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=L['r'], lora_alpha=L['alpha'], lora_dropout=L['dropout'], bias='none', target_modules=L['target_modules_regex']))
    return model


def probe():
    import torch
    gpu_free_or_exit(); torch.cuda.init(); wd = watchdog('probe')
    c3.PROMPT = PROMPT5; man = json.loads((ROOT / 'data/frame_manifest.json').read_text())['clips']
    rows = [r for r in rd(ROOT / 'data/train.jsonl') if r['clip_id'] in man]
    longest = sorted(rows, key=lambda r: (-len(man[r['clip_id']]['frames']), r['clip_id']))[:3]
    processor = ft.load_processor(); enc = [(c3.encode(processor, man[r['clip_id']], target_text(r['target'])), r['clip_id']) for r in longest]
    torch.cuda.reset_peak_memory_stats(0); model = build_model(); model.train()
    params = [p for p in model.parameters() if p.requires_grad]; opt = torch.optim.AdamW(params, lr=V3CFG['learning_rate'])
    tokens = sum(i['supervised_tokens'] for (b, i), _ in enc); res = {'runs': []}
    for rnd in (1, 2):
        opt.zero_grad(set_to_none=True)
        for (b, info), cid in enc:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(**{k: v.to(0) for k, v in b.items()}).loss
            (loss * (info['supervised_tokens'] / tokens)).backward(); g = ft.gpu_memory()
            res['runs'].append({'round': rnd, 'clip': cid, **info, 'peak_reserved_gib': round(g['peak_reserved_bytes'] / G, 2), 'peak_allocated_gib': round(g['peak_allocated_bytes'] / G, 2)})
        torch.nn.utils.clip_grad_norm_(params, V3CFG['max_grad_norm']); opt.step(); g = ft.gpu_memory()
        res['runs'].append({'round': rnd, 'phase': 'optimizer.step', 'peak_reserved_gib': round(g['peak_reserved_bytes'] / G, 2), 'peak_allocated_gib': round(g['peak_allocated_bytes'] / G, 2)}); print(res['runs'][-1], flush=True)
    res['max_peak_reserved_gib'] = max(r['peak_reserved_gib'] for r in res['runs']); res['max_peak_allocated_gib'] = max(r['peak_allocated_gib'] for r in res['runs']); res['ok'] = res['max_peak_reserved_gib'] <= 11.0 and not wd['tripped']
    (ROOT / 'results').mkdir(exist_ok=True); ft.write_json(ROOT / 'results/memory_probe.json', res); print('PROBE', res['ok'], res['max_peak_reserved_gib'])
    if not res['ok']: raise SystemExit(2)


def order_for(rows, sampler, rng, epoch):
    idx = list(range(len(rows)))
    if sampler == 'natural':
        rng.shuffle(idx); return idx
    if sampler == 'balanced_pw':   # 서버 득점 / 리시버 득점을 같은 수로(적은 쪽 전체 + 많은 쪽 무작위 동일 수) — 에포크마다 다른 부분집합
        sv = [i for i in idx if rows[i]['target']['point_winner'] == rows[i]['target']['server']]
        rv = [i for i in idx if i not in set(sv)]
        k = min(len(sv), len(rv)); rng.shuffle(sv); rng.shuffle(rv); out = sv[:k] + rv[:k]; rng.shuffle(out); return out
    raise ValueError(sampler)


def train(tag, epochs, limit, sampler, seed):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    assert json.loads((ROOT / 'results/memory_probe.json').read_text())['ok'], '메모리 검사 미통과'
    gpu_free_or_exit(); torch.cuda.init(); wd = watchdog(f'train_{tag}')
    run = ROOT / 'runs' / tag
    if run.exists(): raise FileExistsError(f'기존 결과 보존: {run}')
    run.mkdir(parents=True)
    c3.PROMPT = PROMPT5; man = json.loads((ROOT / 'data/frame_manifest.json').read_text())['clips']
    rows = [r for r in rd(ROOT / 'data/train.jsonl') if r['clip_id'] in man]
    val_ids = {r['clip_id'] for r in rd(ROOT / 'data/val.jsonl')}; test_ids = {r['clip_id'] for r in rd(ROOT / 'data/test.jsonl')}
    split = json.loads((ROOT / 'data/split.json').read_text())
    leak = {'clip_overlap_val': len({r['clip_id'] for r in rows} & val_ids), 'clip_overlap_test': len({r['clip_id'] for r in rows} & test_ids),
            'match_overlap_val': len({r['match_id'] for r in rows} & set(split['val_matches'])), 'match_overlap_test': len({r['match_id'] for r in rows} & set(split['test_matches']))}
    if any(leak.values()): raise RuntimeError(f'분리 검사 실패 {leak}')
    if limit: rows = rows[:limit]
    cfg = {'tag': tag, 'epochs': epochs, 'limit': limit, 'sampler': sampler, 'seed': seed, 'learning_rate': V3CFG['learning_rate'],
           'gradient_accumulation': V3CFG['gradient_accumulation'], 'max_grad_norm': V3CFG['max_grad_norm'], 'lora': V3CFG['lora'],
           'model': ft.MODEL_ID, 'revision': ft.REVISION, 'prompt': PROMPT5, 'target_example': target_text(rows[0]['target']), 'frames': 'variable16 (cap 16, MAX_SIDE 640)',
           'train_n': len(rows), 'train_sha256': sha((ROOT / 'data/train.jsonl').read_bytes()), 'frame_manifest_sha256': sha((ROOT / 'data/frame_manifest.json').read_bytes()),
           'split_checks': leak, 'alloc_conf': os.environ.get('PYTORCH_CUDA_ALLOC_CONF'),
           'packages': {n: version(n) for n in ('torch', 'transformers', 'peft', 'bitsandbytes', 'accelerate')}, 'gpu': torch.cuda.get_device_name(0), 'memory_note': '클립별 backward 후 torch.cuda.empty_cache() (2026-11-27 smoke40 예약 11.01 GiB 중단 후 추가)'}
    ft.write_json(run / 'config.json', cfg)
    rep = {'status': 'running', 'epochs': [], 'log': []}; steps_f = open(run / 'steps.jsonl', 'w')

    def log(m):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {tag} {m}"; print(line, flush=True); rep['log'].append(line); ft.write_json(run / 'training_report.json', rep)
    random.seed(seed); torch.manual_seed(seed); rng = random.Random(seed)
    try:
        processor = ft.load_processor(); torch.cuda.reset_peak_memory_stats(0); model = build_model()
        targeted = sorted(model.targeted_module_names); trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        visual = [(n, p) for n, p in model.named_parameters() if '.visual.' in n]
        vis_sig = lambda: sha(b''.join(p.detach().float().cpu().numpy().tobytes() for _, p in visual[::8])); vis0 = vis_sig()
        checks = {'targeted_modules': len(targeted), 'all_in_language_model': all('.language_model.layers.' in n for n in targeted),
                  'only_lora_trainable': all('lora_' in n for n, _ in trainable), 'visual_frozen': not any(p.requires_grad for _, p in visual)}
        rep['lora_checks'] = checks
        if checks['targeted_modules'] != ft.EXPECTED_TARGETS or not all(v for v in checks.values() if isinstance(v, bool)): raise RuntimeError(f'LoRA 검사 실패 {checks}')
        params = [p for _, p in trainable]; opt = torch.optim.AdamW(params, lr=V3CFG['learning_rate']); acc = V3CFG['gradient_accumulation']
        step = 0; t_train = time.perf_counter()
        for epoch in range(1, epochs + 1):
            model.train(); order = order_for(rows, sampler, rng, epoch); ep = []
            rep['epochs'].append({'epoch': epoch, 'examples': len(order), 'server_wins_in_order': sum(rows[i]['target']['point_winner'] == rows[i]['target']['server'] for i in order)})
            q = queue.Queue(maxsize=8)

            def producer():
                for i in order:
                    r = rows[i]; q.put((c3.encode(processor, man[r['clip_id']], target_text(r['target'])), r['clip_id']))
                q.put(None)
            threading.Thread(target=producer, daemon=True).start()
            done = False
            while not done:
                group = []
                while len(group) < acc:
                    it = q.get()
                    if it is None: done = True; break
                    group.append(it)
                if not group: break
                tokens = sum(i['supervised_tokens'] for (b, i), _ in group); opt.zero_grad(set_to_none=True); losses = []; t0 = time.perf_counter()
                for (b, i), c in group:
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        loss = model(**{k: v.to(0) for k, v in b.items()}).loss
                    if not bool(torch.isfinite(loss)): raise FloatingPointError(f'non-finite loss {c}')
                    (loss * (i['supervised_tokens'] / tokens)).backward(); losses.append((float(loss.detach()), i['supervised_tokens']))
                    del loss; torch.cuda.empty_cache()   # 8·12·16프레임 혼합 → 캐시 조각화로 예약 11 GiB 초과(smoke40 중단) 방지. 계산 결과는 동일
                norm = torch.nn.utils.clip_grad_norm_(params, V3CFG['max_grad_norm'], error_if_nonfinite=True); opt.step(); step += 1
                ml = sum(l * t for l, t in losses) / sum(t for _, t in losses); ep += losses
                steps_f.write(json.dumps({'step': step, 'epoch': epoch, 'loss': ml, 'grad_norm': float(norm), 'examples': [c for _, c in group], 'seconds': round(time.perf_counter() - t0, 2),
                                          'peak_reserved_gib': round(torch.cuda.max_memory_reserved(0) / G, 3), 'peak_allocated_gib': round(torch.cuda.max_memory_allocated(0) / G, 3)}) + '\n'); steps_f.flush()
                if step % 50 == 0: log(f'epoch {epoch} step {step} loss {ml:.4f} elapsed {time.perf_counter() - t_train:.0f}s peak {torch.cuda.max_memory_reserved(0) / G:.2f}GiB')
            rep['epochs'][-1]['train_loss'] = sum(l * t for l, t in ep) / sum(t for _, t in ep)
            ad = run / 'adapters' / f'epoch{epoch}'; model.save_pretrained(ad, safe_serialization=True)
            f = ad / 'adapter_model.safetensors'; rep['epochs'][-1]['adapter'] = {'dir': str(ad), 'bytes': f.stat().st_size, 'sha256': sha(f.read_bytes())}
            log(f"epoch {epoch} done loss {rep['epochs'][-1]['train_loss']:.4f} saved {ad}")
        rep['optimizer_steps'] = step; rep['training_seconds'] = round(time.perf_counter() - t_train, 1); rep['training_peak_gpu'] = ft.gpu_memory()
        rep['visual_unchanged'] = vis_sig() == vis0
        if not rep['visual_unchanged']: raise RuntimeError('vision encoder changed')
        last = run / 'adapters' / f'epoch{epochs}'; saved = load_file(last / 'adapter_model.safetensors')
        del model, opt, params, trainable, visual; gc.collect(); torch.cuda.empty_cache()
        model = PeftModel.from_pretrained(ft.load_base(training=False), last); st = get_peft_model_state_dict(model)
        eq = sum(k in st and torch.equal(saved[k].cpu(), st[k].detach().cpu()) for k in saved)
        rep['reload'] = {'saved': len(saved), 'bitwise_equal': eq, 'all_equal': eq == len(saved) == len(st)}
        if not rep['reload']['all_equal']: raise RuntimeError('reload mismatch')
        rep['status'] = 'success'; rep['watchdog_max_reserved_gib'] = round(wd['max_reserved_gib'], 3); log(f"done {step} steps {rep['training_seconds']}s reload {eq}/{len(saved)}")
    except BaseException as e:   # 감시 장치 중단(KeyboardInterrupt)도 보고서에 남김
        import traceback
        rep['status'] = 'failed'; rep['error'] = traceback.format_exc()[-3000:]; rep['watchdog_max_reserved_gib'] = round(wd['max_reserved_gib'], 3)
        ft.write_json(run / 'training_report.json', rep); raise
    finally:
        steps_f.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('--tag'); ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--sampler', default='natural'); ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    probe() if a.mode == 'probe' else train(a.tag, a.epochs, a.limit, a.sampler, a.seed)
