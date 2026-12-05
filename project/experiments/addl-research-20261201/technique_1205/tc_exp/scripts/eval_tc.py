"""동일 조건 평가(GPU 1회). 평가 240클립 × 입력(A8/C1/B8) × 비교군. 모델 1회 적재, 어댑터 MB(B_s42_e2)·TC·TS 를 붙여 전환. M0 = disable_adapter().
실행 조합(사전 등록 8회): M0(A8,C1), MB(A8,C1), TC(C1,A8,B8), TS(C1). 탐욕 생성, max_new_tokens 32, 지시문 동일.
결과 파일이 있으면 거부. B8 = 메타 타구 시각 기준(타구 시각 미검증 진단용).
usage: eval_tc.py"""
import json, sys, time
from pathlib import Path
E = Path(__file__).resolve().parents[1]; A = E.parents[1]; EXP = E.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(EXP / 'tennisvl-qlora-20261128/scripts')); sys.path.insert(0, str(E / 'scripts'))
from prompt_tc import PROMPT_TECH, CLASSES  # noqa: E402
import train as T  # noqa: E402
c3 = T.c3; ft = c3.ft
RUNS = {'A8': ['M0', 'MB', 'TC'], 'C1': ['M0', 'MB', 'TC', 'TS'], 'B8': ['TC']}
ADAPTERS = {'MB': A / 'B/runs/B_s42/adapters/epoch2', 'TC': E / 'TC/runs/TC/adapters/epoch2', 'TS': E / 'TS/runs/TS/adapters/epoch2'}


def parse_tech(text):
    strict, p = c3.parse(text)
    v = p.get('technique') if isinstance(p, dict) else None
    return {'json_parsed': p is not None, 'has_key': isinstance(v, str), 'pred': v if isinstance(v, str) else None, 'in_vocab': v in CLASSES}


def main():
    import torch
    from peft import PeftModel
    out = E / 'results/eval'; out.mkdir(parents=True, exist_ok=True)
    files = {(s, m): out / f'{s}__{m}.jsonl' for m, ss in RUNS.items() for s in ss}
    for p in files.values():
        if p.exists(): raise FileExistsError(f'기존 결과 보존(재평가 금지): {p}')
    for k, p in ADAPTERS.items():
        if not (p / 'adapter_model.safetensors').exists(): raise SystemExit(f'어댑터 없음 {k} {p}')
    T.gpu_free_or_exit(); torch.cuda.init(); wd = T.watchdog('eval_tc')
    ev = json.loads((A / 'technique_1205/audit_step2_1205/eval_ids.json').read_text())
    man = {m: json.loads((E / f'data/manifest_eval_{m}.json').read_text())['clips'] for m in RUNS}
    processor = ft.load_processor(); model = ft.load_base(training=False)
    model = PeftModel.from_pretrained(model, ADAPTERS['MB'], adapter_name='MB')
    for k in ('TC', 'TS'): model.load_adapter(ADAPTERS[k], adapter_name=k)
    model.eval(); torch.cuda.reset_peak_memory_stats(0); c3.PROMPT = PROMPT_TECH
    recs = {k: [] for k in files}; t0 = time.time(); gen_t = {k: 0.0 for k in files}
    for i, e in enumerate(ev):
        for m, ss in RUNS.items():
            b, info = c3.encode(processor, man[m][e['clip']]); b = {k: v.to(0) for k, v in b.items()}
            for s in ss:
                t1 = time.perf_counter()
                if s == 'M0':
                    with model.disable_adapter(): text, st = ft.generate(model, processor, b, max_new_tokens=32)
                else:
                    model.set_adapter(s); text, st = ft.generate(model, processor, b, max_new_tokens=32)
                dt = time.perf_counter() - t1; gen_t[(s, m)] += dt
                recs[(s, m)].append({'clip': e['clip'], 'match_id': e['clip'].rsplit('_', 2)[0], 'gold': e['label'], 'source': e['source'], 'system': s, 'input': m,
                                     'output': text, **parse_tech(text), 'seconds': round(dt, 3), 'video_tokens': info['video_tokens']})
        if i % 20 == 0: print(i, len(ev), e['label'], {f'{s}|{m}': recs[(s, m)][-1]['output'][:40] for (s, m) in files}, f'{time.time() - t0:.0f}s', flush=True)
    for k, p in files.items(): p.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in recs[k]))
    meta = {'n': len(ev), 'runs': [f'{s}|{m}' for s, m in files], 'adapters': {k: str(v) for k, v in ADAPTERS.items()}, 'seconds_total': round(time.time() - t0, 1),
            'gen_seconds_per_clip': {f'{s}|{m}': round(gen_t[(s, m)] / len(ev), 3) for s, m in files}, 'peak_reserved_gib': round(torch.cuda.max_memory_reserved(0) / 2 ** 30, 2),
            'watchdog_max_reserved_gib': round(wd['max_reserved_gib'], 3), 'prompt': PROMPT_TECH, 'max_new_tokens': 32, 'at': time.strftime('%F %T')}
    ft.write_json(out / 'eval_meta.json', meta); print('EVAL DONE', json.dumps(meta, ensure_ascii=False))


if __name__ == '__main__':
    main()
