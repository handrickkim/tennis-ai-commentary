"""M1 멀티태스크(5항목 JSON + Tier1 한국어 해설) 탐색 실험 실행기. 12-04 사용자 승인. 공식 선정·test-B·서비스와 무관.
기존 train.py / evaluate.py / core3_fold.py / common.py 는 수정하지 않고 import 해서 쓴다(L1 과 같은 방식, ROOT = M1/).
과제 전환(두 곳만 교체, 런타임 한정):
  - T.target_text(t): t 에 '_c' 가 있으면 그 해설 문자열, 없으면 원래 JSON.
  - c3.encode(processor, clip, answer): answer 가 '{' 로 시작하면 PROMPT5, 아니면 해설 프롬프트 PC 로 c3.PROMPT 를 둔 뒤 원래 encode.
    (encode 는 학습 producer 스레드 하나에서만 순차 호출된다.)
나머지 = r1 과 동일: 원본 Qwen3-VL-4B(NF4) 에서 시작, LoRA r16/α32, lr 1e-4 상수, accumulation 4, grad clip, seed 42, natural sampler, 1 epoch,
        variable16, 손실 = 묶음 내 정답 토큰 가중(train.py 그대로), 11 GiB 감시 한도(train.py watchdog 그대로).
usage:
  run_m1.py probe   # GPU: 가장 긴 영상 2클립 × (J, C 최장 해설) = 4예시 1묶음, 2회 → M1/results/memory_probe.json (≤ 11 GiB 아니면 exit 2)
  run_m1.py train   # GPU: tag M1_s42, 1 epoch (기존 폴더 있으면 train.py 가 거부)
  run_m1.py evalj   # GPU: val-B 680, PROMPT5, greedy 64 — evaluate.py 그대로(ROOT = M1/valB) → M1/valB/results/eval/
  run_m1.py gen     # GPU: (1) val-B 680 해설 프롬프트 greedy 128 → M1/results/c_valB.jsonl
                    #      (2) G2 8클립 × 6질문, qa_questions.json 생성 길이 그대로 → M1/results/qa_outputs_m1.jsonl"""
import hashlib, json, subprocess, sys, time
from pathlib import Path
A = Path(__file__).resolve().parents[2]; X = A.parent; R1 = X / 'tennisvl-qlora-20261128'; M = A / 'M1'; QA = A / 'presentation_1203/qa'
sys.dont_write_bytecode = True; sys.path.insert(0, str(R1 / 'scripts')); sys.path.insert(0, str(X / 'multimodal-core3-20261122'))
import train as T  # noqa: E402
c3 = T.c3; ft = c3.ft
TAG = 'M1_s42'; PJ = T.PROMPT5
PC = ("테니스 포인트 영상에서 시간 순서대로 뽑은 프레임입니다. 영상에서 보이는 사실만으로 이 포인트를 한국어 2–4문장으로 해설하세요. "
      "선수는 화면 기준 '위쪽' 또는 '아래쪽'으로 부르고, 이름·점수·기록·감정은 말하지 마세요.")
C_MAX_NEW = 128
_tt, _enc = T.target_text, c3.encode
def target_text(t): return t['_c'] if '_c' in t else _tt(t)
def encode(processor, clip, answer=None):
    c3.PROMPT = PJ if (answer is None or answer.startswith('{')) else PC
    return _enc(processor, clip, answer)
T.target_text = target_text; c3.encode = encode; T.ROOT = M


def prereg_ok():
    r = subprocess.run(['sha256sum', '-c', 'multitask_1203/M1_PREREG.sha256'], cwd=A, capture_output=True, text=True)
    if r.returncode: raise SystemExit('M1 사전 등록 해시 불일치:\n' + r.stdout + r.stderr)


def probe():
    import torch
    T.gpu_free_or_exit(); torch.cuda.init(); wd = T.watchdog('probe_m1')
    man = json.loads((M / 'data/frame_manifest.json').read_text())['clips']
    rows = [r for r in T.rd(M / 'data/train.jsonl') if r['clip_id'] in man]
    js = sorted([r for r in rows if '_c' not in r['target']], key=lambda r: (-len(man[r['clip_id']]['frames']), r['clip_id']))[:2]
    cs = sorted([r for r in rows if '_c' in r['target']], key=lambda r: (-len(man[r['clip_id']]['frames']), -len(r['target']['_c']), r['clip_id']))[:2]
    processor = ft.load_processor(); enc = [(encode(processor, man[r['clip_id']], target_text(r['target'])), r['clip_id'], '_c' in r['target']) for r in js + cs]
    torch.cuda.reset_peak_memory_stats(0); model = T.build_model(); model.train()
    params = [p for p in model.parameters() if p.requires_grad]; opt = torch.optim.AdamW(params, lr=T.V3CFG['learning_rate'])
    tokens = sum(i['supervised_tokens'] for (b, i), _, _ in enc); res = {'runs': [], 'note': 'M1: 최장 영상 J 2 + 최장 영상·최장 해설 C 2 = 1묶음(4), 2회'}
    for rnd in (1, 2):
        opt.zero_grad(set_to_none=True)
        for (b, info), cid, isc in enc:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(**{k: v.to(0) for k, v in b.items()}).loss
            (loss * (info['supervised_tokens'] / tokens)).backward(); del loss; torch.cuda.empty_cache(); g = ft.gpu_memory()
            res['runs'].append({'round': rnd, 'clip': cid, 'task': 'C' if isc else 'J', **info, 'peak_reserved_gib': round(g['peak_reserved_bytes'] / T.G, 3), 'peak_allocated_gib': round(g['peak_allocated_bytes'] / T.G, 3)})
        torch.nn.utils.clip_grad_norm_(params, T.V3CFG['max_grad_norm']); opt.step(); g = ft.gpu_memory()
        res['runs'].append({'round': rnd, 'phase': 'optimizer.step', 'peak_reserved_gib': round(g['peak_reserved_bytes'] / T.G, 3), 'peak_allocated_gib': round(g['peak_allocated_bytes'] / T.G, 3)}); print(res['runs'][-1], flush=True)
    res['max_peak_reserved_gib'] = max(r['peak_reserved_gib'] for r in res['runs']); res['max_peak_allocated_gib'] = max(r['peak_allocated_gib'] for r in res['runs'])
    res['ok'] = res['max_peak_reserved_gib'] <= 11.0 and not wd['tripped']
    ft.write_json(M / 'results/memory_probe.json', res); print('PROBE', res['ok'], res['max_peak_reserved_gib'], flush=True)
    if not res['ok']: raise SystemExit(2)


def gen():
    import torch
    from peft import PeftModel
    out1, out2, meta = M / 'results/c_valB.jsonl', M / 'results/qa_outputs_m1.jsonl', M / 'results/gen_meta.json'
    if out1.exists() or out2.exists(): raise SystemExit('M1 생성 출력 이미 있음 — 덮어쓰지 않음')
    r = subprocess.run(['sha256sum', '-c', 'qa/QA_PREREG.sha256'], cwd=A / 'presentation_1203', capture_output=True, text=True)
    if r.returncode: raise SystemExit('G2 사전 고정 해시 불일치')
    AD = M / 'runs' / TAG / 'adapters/epoch1'; T.gpu_free_or_exit()
    rows = T.rd(A / 'valB/data/val.jsonl'); man = json.loads((A / 'valB/data/frame_manifest.json').read_text())['clips']
    processor = ft.load_processor(); model = PeftModel.from_pretrained(ft.load_base(training=False), AD, adapter_name='m1'); model.eval()
    torch.cuda.reset_peak_memory_stats(0); t0 = time.time(); c3.PROMPT = PC
    with open(out1, 'w') as fo:
        for k, rw in enumerate(rows):
            b, info = _enc(processor, man[rw['clip_id']]); b = {kk: v.to(0) for kk, v in b.items()}; t1 = time.time()
            text, st = ft.generate(model, processor, b, max_new_tokens=C_MAX_NEW)
            fo.write(json.dumps({'id': rw['clip_id'], 'match_id': rw['match_id'], 'system': f'{TAG}/epoch1', 'prompt': 'PC', 'output': text, 'seconds': round(time.time() - t1, 2),
                                 'generated_tokens': st['generated_tokens'], 'ended_with_eos': st['ended_with_eos'], 'reached_token_limit': st['reached_token_limit'],
                                 'video_tokens': info['video_tokens'], 'gold': {kk: rw['target'][kk] for kk in T.KEYS}}, ensure_ascii=False) + '\n'); fo.flush()
            if k % 25 == 0: print(k, len(rows), f'{time.time() - t0:.0f}s', flush=True)
    tc = time.time() - t0
    Q = json.loads((QA / 'qa_questions.json').read_text())['questions']; Cl = json.loads((QA / 'qa_clips.json').read_text())['clips']; t2 = time.time()
    with open(out2, 'w') as fo:
        for c in Cl:
            for q in Q:
                c3.PROMPT = PJ if q['prompt'] == '@PROMPT5' else q['prompt']
                b, info = _enc(processor, man[c['clip_id']]); b = {kk: v.to(0) for kk, v in b.items()}; t1 = time.time()
                text, st = ft.generate(model, processor, b, max_new_tokens=q['max_new_tokens'])
                rec = {'clip_id': c['clip_id'], 'question': q['id'], 'system': 'm1', 'prompt': c3.PROMPT, 'output': text, 'seconds': round(time.time() - t1, 2),
                       'generated_tokens': st['generated_tokens'], 'ended_with_eos': st['ended_with_eos'], 'reached_token_limit': st['reached_token_limit'],
                       'video_tokens': info['video_tokens'], 'frames': len(man[c['clip_id']]['frames'])}
                if q['kind'] == 'structured':
                    strict, p = c3.parse(text); rec.update(parsed=p is not None, strict=strict, pred=p)
                fo.write(json.dumps(rec, ensure_ascii=False) + '\n'); fo.flush()
            print(c['clip_id'], f'{time.time() - t2:.0f}s', flush=True)
    meta.write_text(json.dumps({'adapter': str(AD), 'adapter_sha256': hashlib.sha256((AD / 'adapter_model.safetensors').read_bytes()).hexdigest(),
                                'c_valB_seconds': round(tc, 1), 'qa_seconds': round(time.time() - t2, 1), 'c_max_new_tokens': C_MAX_NEW,
                                'decoding': 'greedy (common.GENERATION, repetition_penalty 1.0) — G2 와 같은 생성 조건',
                                'peak_reserved_gib': round(torch.cuda.max_memory_reserved(0) / 2 ** 30, 2), 'at': time.strftime('%F %T')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    mode = sys.argv[1]; prereg_ok()
    if mode == 'probe': probe()
    elif mode == 'train':
        T.train(TAG, 1, 0, 'natural', 42)
        (M / 'runs' / TAG / 'm1_task_config.json').write_text(json.dumps({'note': 'config.json 의 prompt/target_example 은 train.py 고정 표기. 실제로는 예시별 J=PROMPT5, C=PC', 'PC': PC,
                                                                          'tasks': {'J': 3113, 'C': 3113}}, ensure_ascii=False, indent=1))
        print('M1_TRAIN_OK', flush=True)
    elif mode == 'evalj':
        import evaluate as E
        E.ROOT = M / 'valB'
        if len(E.load_data('tvl_val')) != 680: raise SystemExit('평가 클립 != 680')
        c3.encode = _enc; c3.PROMPT = PJ   # 평가는 원래 encode·PROMPT5 그대로
        sys.argv = ['evaluate.py', '--data', 'tvl_val', '--systems', f'{TAG}/epoch1']; E.main()
    elif mode == 'gen': gen()
    else: raise SystemExit(mode)
