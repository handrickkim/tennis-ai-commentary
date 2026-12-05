"""Qwen3-VL-8B 실행 가능성 시험(준비만 — GPU 실행은 별도 승인 후). 기존 4B 평가 경로를 그대로 재사용하고 모델 ID·revision 만 바꾼다.

usage (승인 후, GPU 가 비었을 때만; PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True 필수):
  feasibility_8b.py infer --model 8b      # 8B 제로샷: 4bit NF4 로딩 → 웹 통합 시험과 같은 학습 클립 3개 추론 → 5항목 JSON + v2 해설, 시간·최대 메모리
  feasibility_8b.py infer --model 4b      # 같은 조건의 4B 제로샷(어댑터 없음) — 규모 비교용 기준
  feasibility_8b.py train-probe           # QLoRA 단기 학습 시험(12-02 승인): build_model 그대로, 배치1×누적4×5 step, 16프레임 최대 클립 포함, 어댑터 저장·재로딩
출력: results/infer_<model>.json, results/train_probe_8b.json, results/adapter_probe_8b/ (이 폴더 안). 기존 실험 폴더·체크포인트·평가 결과에는 쓰지 않는다.

동일 조건: r1 학습 프레임 manifest(variable16, 최대 16장, 최대변 640), PROMPT5, c3.encode, ft.generate greedy 64토큰, c3.parse, evaluate.norm_pred,
          웹과 같은 bridge_v2 입력 규칙, ft.load_base 의 양자화(nf4 + double quant, bf16 연산, visual·lm_head 제외), LoRA 설정(mm-retrain-prep config).
안전: train.gpu_free_or_exit()(다른 GPU 작업 있으면 시작 안 함) + train.watchdog(예약 메모리 > 11 GiB 이면 즉시 중단·기록). 실패를 다른 결과로 대체하지 않는다.
test-B·val-B 는 쓰지 않는다(3클립은 r1 학습 데이터).
"""
import argparse, json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; X = HERE.parent; R1 = X / 'tennisvl-qlora-20261128'
sys.dont_write_bytecode = True
sys.path.insert(0, str(R1 / 'scripts')); sys.path.insert(0, str(X / 'tennisvl-commentary-bridge-v2-20261128'))
MODELS = {'8b': ('Qwen/Qwen3-VL-8B-Instruct', '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'), '4b': ('Qwen/Qwen3-VL-4B-Instruct', 'ebb281ec70b05090aa6165b016eac8ec08e71b17')}
WEB = X.parent / 'inference-web-20261201/logs/qwen_integration_result.json'
G = 2 ** 30


def use_model(ft, key):
    mid, rev = MODELS[key]; ft.MODEL_ID, ft.REVISION = mid, rev   # load_processor/load_base 가 호출 시점에 모듈 전역을 읽음
    snap = Path(ft.CACHE_DIR) / f"models--{mid.replace('/', '--')}" / 'snapshots' / rev
    if not snap.exists(): raise SystemExit(f'로컬 가중치 없음: {snap}')
    if key == '8b':   # 다운로드 무결성 기록이 모두 일치해야 사용
        rec = HERE / 'MODEL_RECORD.json'
        if not rec.exists() or not json.loads(rec.read_text()).get('all_match'): raise SystemExit('8B 무결성 기록(MODEL_RECORD.json all_match) 없음 — 사용 안 함')


def infer(key):
    import evaluate as E
    T, c3, ft = E.T, E.c3, E.ft; import bridge_v2 as V2
    use_model(ft, key)
    clips = [r['clip_id'] for r in json.loads(WEB.read_text())['results']]
    items = [it for it in E.load_data('tvl_train') if it['id'] in clips]; assert len(items) == 3
    import torch
    T.ROOT = HERE   # watchdog 중단 기록만 이 폴더 logs/ 에(데이터는 위에서 이미 읽음)
    T.gpu_free_or_exit(); torch.cuda.init(); wd = T.watchdog(f'feas_{key}')
    torch.cuda.reset_peak_memory_stats(0); t0 = time.time()
    processor = ft.load_processor(); model = ft.load_base(training=False); model.eval()
    load_s = round(time.time() - t0, 2); after_load = round(torch.cuda.memory_reserved(0) / G, 2); out = []
    for it in items:
        t1 = time.time(); c3.PROMPT = T.PROMPT5; b, info = c3.encode(processor, it['clip'])
        text, _ = ft.generate(model, processor, {k: v.to(0) for k, v in b.items()}, max_new_tokens=64); strict, p = c3.parse(text)
        pred = E.norm_pred(f'{key}/zeroshot', p); sec = round(time.time() - t1, 2)
        inp = {'server': pred.get('server'), 'point_winner': pred.get('point_winner'), 'rally_count': pred.get('shot_count'), 'last_shot': pred.get('last_shot'),
               'serve_or_rally': pred.get('end_phase'), 'players': {}}
        if pred.get('last_shot') in ('포핸드', '백핸드'): inp['uncertain'] = ['last_shot']   # 웹·compare_models 와 같은 입력 규칙
        o = V2.bridge_v2(inp, seed_key=it['id'])
        out.append({'clip_id': it['id'], 'raw_output': text, 'parsed': p is not None, 'strict': strict, 'pred': pred, 'gold': it['gold'],
                    'field_match': {k: pred.get(k) == it['gold'][k] for k in T.KEYS}, 'commentary': {'route': o['route'], 'text': o['text']},
                    'video_tokens': info.get('video_tokens'), 'infer_seconds': sec})
        print(it['id'][-40:], sec, 's', out[-1]['field_match'], flush=True)
    res = {'model': MODELS[key], 'mode': 'zero-shot (어댑터 없음)', 'load_seconds': load_s, 'reserved_after_load_gib': after_load,
           'peak_reserved_gib': round(torch.cuda.max_memory_reserved(0) / G, 2), 'peak_allocated_gib': round(torch.cuda.max_memory_allocated(0) / G, 2),
           'watchdog_tripped': wd['tripped'], 'limit_gib': 11.0, 'clips': out, 'note': '3클립은 r1 학습 데이터 → 정확도 비교 목적 아님(동작·비용 확인용)'}
    (HERE / 'results').mkdir(exist_ok=True); (HERE / f'results/infer_{key}.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print('FEAS_INFER', key, 'OK' if not wd['tripped'] and all(c['parsed'] for c in out) else 'CHECK', res['peak_reserved_gib'], 'GiB load', load_s, 's')


def train_probe(steps=5):
    """승인(12-02) 단기 QLoRA 시험: 4B 학습과 같은 build_model(시각 인코더 동결, r16·alpha32·dropout0.05, nf4)·AdamW lr·grad clip·클립당 empty_cache,
    배치 1 × 누적 4 × optimizer step 5. step1 = 프레임 최대(16장) 클립 4개(최악 메모리), step2-5 = 나머지에서 seed42 무작위 16개(평균 시간용).
    이후 시험 어댑터 저장 → 모델 해제 → 새 기본 모델에 재로딩 → 비트 단위 일치 확인. 실패 시 재시도 없이 단계·원인 기록."""
    import gc, random, traceback
    import train as T
    import torch
    ft = T.ft; use_model(ft, '8b'); T.ROOT = HERE   # watchdog 중단 기록을 이 폴더 logs/ 에
    out = HERE / 'results/train_probe_8b.json'; (HERE / 'results').mkdir(exist_ok=True)
    rep = {'model': MODELS['8b'], 'status': 'running', 'phase': 'setup', 'steps_planned': steps, 'lora': T.V3CFG['lora'], 'learning_rate': T.V3CFG['learning_rate'],
           'gradient_accumulation': T.V3CFG['gradient_accumulation'], 'max_grad_norm': T.V3CFG['max_grad_norm'], 'limit_gib': 11.0, 'steps': []}
    save = lambda: ft.write_json(out, rep)
    T.gpu_free_or_exit(); torch.cuda.init(); wd = T.watchdog('feas_train_8b')
    try:
        T.c3.PROMPT = T.PROMPT5; man = json.loads((R1 / 'data/frame_manifest.json').read_text())['clips']
        rows = [r for r in T.rd(R1 / 'data/train.jsonl') if r['clip_id'] in man]; acc = T.V3CFG['gradient_accumulation']
        srt = sorted(rows, key=lambda r: (-len(man[r['clip_id']]['frames']), r['clip_id'])); first = srt[:acc]
        rest = [r for r in rows if r not in first]; rnd = random.Random(42); others = rnd.sample(rest, acc * (steps - 1))
        sel = first + others; rep['clips'] = [{'clip_id': r['clip_id'], 'frames': len(man[r['clip_id']]['frames'])} for r in sel]
        rep['phase'] = 'load_processor+encode'; processor = ft.load_processor()
        enc = [(T.c3.encode(processor, man[r['clip_id']], T.target_text(r['target'])), r['clip_id']) for r in sel]
        random.seed(42); torch.manual_seed(42)
        rep['phase'] = 'build_model'; torch.cuda.reset_peak_memory_stats(0); t0 = time.perf_counter(); model = T.build_model()
        rep['build_seconds'] = round(time.perf_counter() - t0, 2); rep['reserved_after_build_gib'] = round(torch.cuda.memory_reserved(0) / G, 2)
        targeted = sorted(model.targeted_module_names); trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        visual = [(n, p) for n, p in model.named_parameters() if '.visual.' in n]
        vis_sig = lambda: T.sha(b''.join(p.detach().float().cpu().numpy().tobytes() for _, p in visual[::8])); vis0 = vis_sig()
        rep['lora_checks'] = {'targeted_modules': len(targeted), 'all_in_language_model': all('.language_model.layers.' in n for n in targeted),
                              'only_lora_trainable': all('lora_' in n for n, _ in trainable), 'visual_frozen': not any(p.requires_grad for _, p in visual),
                              'trainable_params': sum(p.numel() for _, p in trainable)}
        save(); print('BUILD', rep['build_seconds'], 's', rep['reserved_after_build_gib'], 'GiB', rep['lora_checks'], flush=True)
        params = [p for _, p in trainable]; opt = torch.optim.AdamW(params, lr=T.V3CFG['learning_rate']); model.train()
        for k in range(steps):
            group = enc[k * acc:(k + 1) * acc]; tokens = sum(i['supervised_tokens'] for (b, i), _ in group); opt.zero_grad(set_to_none=True); losses = []
            torch.cuda.synchronize(); t1 = time.perf_counter(); tf = tb = 0.0
            for j, ((b, i), c) in enumerate(group):
                rep['phase'] = f'step{k + 1} clip{j + 1} forward'; a = time.perf_counter()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = model(**{kk: v.to(0) for kk, v in b.items()}).loss
                if not bool(torch.isfinite(loss)): raise FloatingPointError(f'non-finite loss {c}')
                torch.cuda.synchronize(); tf += time.perf_counter() - a; rep['phase'] = f'step{k + 1} clip{j + 1} backward'; a = time.perf_counter()
                (loss * (i['supervised_tokens'] / tokens)).backward(); torch.cuda.synchronize(); tb += time.perf_counter() - a
                losses.append((float(loss.detach()), i['supervised_tokens'])); del loss; torch.cuda.empty_cache()
            rep['phase'] = f'step{k + 1} optimizer'; a = time.perf_counter()
            norm = torch.nn.utils.clip_grad_norm_(params, T.V3CFG['max_grad_norm'], error_if_nonfinite=True); opt.step(); torch.cuda.synchronize()
            rep['steps'].append({'step': k + 1, 'loss': round(sum(l * t for l, t in losses) / sum(t for _, t in losses), 4), 'grad_norm': round(float(norm), 4),
                                 'frames': [len(man[c]['frames']) for _, c in group], 'video_tokens': [i.get('video_tokens') for (b, i), _ in group],
                                 'seconds': round(time.perf_counter() - t1, 2), 'forward_s': round(tf, 2), 'backward_s': round(tb, 2), 'optimizer_s': round(time.perf_counter() - a, 3),
                                 'peak_reserved_gib': round(torch.cuda.max_memory_reserved(0) / G, 3), 'peak_allocated_gib': round(torch.cuda.max_memory_allocated(0) / G, 3)})
            save(); print(rep['steps'][-1], flush=True)
        rep['visual_unchanged'] = vis_sig() == vis0
        rep['phase'] = 'save_adapter'; ad = HERE / 'results/adapter_probe_8b'; model.save_pretrained(ad, safe_serialization=True)
        f = ad / 'adapter_model.safetensors'; rep['adapter'] = {'dir': str(ad), 'bytes': f.stat().st_size, 'sha256': T.sha(f.read_bytes()), 'note': '시험용(5 step) — 서비스·평가에 쓰지 않음'}
        rep['train_peak_reserved_gib'] = round(torch.cuda.max_memory_reserved(0) / G, 3); rep['train_peak_allocated_gib'] = round(torch.cuda.max_memory_allocated(0) / G, 3)
        from peft import PeftModel, get_peft_model_state_dict
        from safetensors.torch import load_file
        rep['phase'] = 'reload'; saved = load_file(f); del model, opt, params, trainable, visual; gc.collect(); torch.cuda.empty_cache()
        a = time.perf_counter(); m2 = PeftModel.from_pretrained(ft.load_base(training=False), ad); st = get_peft_model_state_dict(m2)
        eq = sum(k in st and torch.equal(saved[k].cpu(), st[k].detach().cpu()) for k in saved)
        rep['reload'] = {'seconds': round(time.perf_counter() - a, 2), 'saved': len(saved), 'bitwise_equal': eq, 'all_equal': eq == len(saved) == len(st)}
        rep['status'] = 'success' if rep['reload']['all_equal'] and rep['visual_unchanged'] and not wd['tripped'] else 'check'; rep['phase'] = 'done'
    except BaseException as e:   # watchdog(KeyboardInterrupt)·OOM 포함, 재시도 없음
        rep['status'] = 'failed'; rep['error_type'] = type(e).__name__; rep['error'] = traceback.format_exc()[-2500:]
        if isinstance(e, KeyboardInterrupt) and wd['tripped']: rep['error_type'] = 'watchdog_over_11GiB'
    rep['peak_reserved_gib'] = round(torch.cuda.max_memory_reserved(0) / G, 3); rep['peak_allocated_gib'] = round(torch.cuda.max_memory_allocated(0) / G, 3)
    rep['watchdog_tripped'] = wd['tripped']; rep['watchdog_max_reserved_gib'] = round(wd['max_reserved_gib'], 3); save()
    print('FEAS_TRAIN', rep['status'], rep['phase'], rep.get('error_type', ''), rep['peak_reserved_gib'], 'GiB', flush=True)
    raise SystemExit(0 if rep['status'] == 'success' else 3)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['infer', 'train-probe']); ap.add_argument('--model', choices=['8b', '4b'], default='8b'); a = ap.parse_args()
    infer(a.model) if a.mode == 'infer' else train_probe()
