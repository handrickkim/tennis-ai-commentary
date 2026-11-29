"""ZA 적응 재학습(B) + 같은 설정 재학습(A-R). 학습·평가 루프는 core3_fold.run_fold 그대로(코드 수정 없음).

  python -B run.py view          : data/view_za_split.jsonl 생성(ZA 행의 session_id 만 za_set1_train / za_set2_eval 로 바꿈, 라벨 값 불변 검사)
  python -B run.py probe         : 메모리 안전성 검사 — B 학습 데이터 중 가장 긴 입력 3개 forward+backward(옵티마이저 step 없음, 모델 폐기)
  python -B run.py train B|AR    : B = 학습44 + ZA S1 30 / AR = 학습44(ZA S1 제외) — 둘 다 테스트 = ZA S2 50
  python -B run.py constrained B|AR : 저장된 어댑터로 일반 생성 재현 확인 + 제약 생성(gate 규칙 동일)
공통: 시작 전 다른 GPU 프로세스 있으면 중단, 감시 스레드가 예약 메모리 최대값 > 11 GiB 면 즉시 중단.
모든 출력은 이 폴더(runs/<B|AR>/, results/) 아래. 기존 어댑터·데이터·평가 결과는 읽기만.
"""
from __future__ import annotations
import _thread, hashlib, json, os, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PREP = EXP / 'mm-retrain-prep-20261124'
sys.path.insert(0, str(PREP))
import train_v3 as tv  # noqa: E402  (core3_fold·common 경로 설정, v3 config 읽기)
c3 = tv.c3
CFG_TEXT, CFG = tv.CFG_TEXT, tv.CFG
VIEW_SRC = Path(CFG['view']); MAN = Path(CFG['frame_manifests']['variable16'])
VIEW = HERE / 'data/view_za_split.jsonl'
FOLD = 'za_set2_eval'
LIMIT = 11.0 * 2 ** 30
G = 2 ** 30


def sha(b): return hashlib.sha256(b).hexdigest()


def gpu_free_or_exit():
    if os.environ.get('PYTORCH_CUDA_ALLOC_CONF') != 'expandable_segments:True':
        raise SystemExit('승인된 메모리 설정 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True 가 없음 — 시작하지 않음')
    q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'], capture_output=True, text=True, check=True).stdout.strip()
    if q: raise SystemExit(f'GPU 에 다른 프로세스 있음 — 시작하지 않음:\n{q}')


def watchdog(tag):
    import torch
    state = {'max_reserved_gib': 0.0, 'tripped': False}

    def loop():
        while True:
            try:
                m = torch.cuda.max_memory_reserved(0)
            except Exception:   # noqa: BLE001  (CUDA 초기화 전)
                m = 0
            state['max_reserved_gib'] = max(state['max_reserved_gib'], m / G)
            if m > LIMIT and not state['tripped']:
                state['tripped'] = True
                (HERE / 'logs').mkdir(exist_ok=True)
                (HERE / f'logs/{tag}_memory_abort.json').write_text(json.dumps({'reserved_bytes': m, 'limit_bytes': LIMIT, 'at': time.strftime('%H:%M:%S')}))
                print(f'!! 예약 메모리 {m / G:.2f} GiB > 11 GiB — 중단', flush=True); _thread.interrupt_main(); return
            time.sleep(0.05)
    threading.Thread(target=loop, daemon=True).start()
    return state


def make_view():
    src = [json.loads(l) for l in VIEW_SRC.read_text().splitlines() if l.strip()]
    out = []
    for r in src:
        r2 = dict(r)
        if r['session_id'] == 'zverev_alcaraz_match_01':
            r2['session_id'] = 'za_set1_train' if r['set_id'] == 'set_01' else 'za_set2_eval'
        assert {k: v for k, v in r2.items() if k != 'session_id'} == {k: v for k, v in r.items() if k != 'session_id'}
        out.append(r2)
    text = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in out)
    VIEW.parent.mkdir(exist_ok=True)
    if VIEW.exists() and VIEW.read_text() != text: raise SystemExit('기존 view 사본과 다름 — 덮어쓰지 않음')
    VIEW.write_text(text)
    info = {'source_view': str(VIEW_SRC), 'source_sha256': sha(VIEW_SRC.read_bytes()), 'view_sha256': sha(VIEW.read_bytes()),
            'changed_field': 'session_id (ZA 행만)', 'counts': {s: sum(r['session_id'] == s for r in out) for s in ('za_set1_train', 'za_set2_eval')}}
    (HERE / 'data/view_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=1)); print(info)


def setup(name):
    """train_v3.setup 과 같은 전역값 설정. 다른 점: ROOT = runs/<name>, DATASET = ZA 세트 분리 view 사본, FOLDS = (za_set2_eval,)."""
    assert sha(CFG_TEXT.encode()) == sha((PREP / 'config.json').read_bytes()), 'v3 config 변경됨'
    assert sha(MAN.read_bytes()) == CFG['frame_manifest_sha256']['variable16'], 'variable16 manifest 변경됨'
    assert sha(VIEW_SRC.read_bytes()) == CFG['view_sha256'], '원본 view 변경됨'
    info = json.loads((HERE / 'data/view_info.json').read_text()); assert sha(VIEW.read_bytes()) == info['view_sha256']
    rows = [json.loads(l) for l in VIEW.read_text().splitlines() if l.strip()]
    run = HERE / 'runs' / name; run.mkdir(parents=True, exist_ok=True)
    if not (run / 'config.json').exists(): (run / 'config.json').write_text(CFG_TEXT)
    excluded = set(CFG['excluded_clips'])
    if name == 'AR': excluded |= {r['clip_id'] for r in rows if r['session_id'] == 'za_set1_train'}
    c3.ROOT = run; c3.CFG_TEXT = CFG_TEXT; c3.DATASET = VIEW; c3.FRAME_MANIFEST = MAN; c3.FOLDS = (FOLD,)
    c3.EXCLUDED = tuple(sorted(excluded))
    c3.CONFIG = {**CFG, 'dataset_sha256': info['view_sha256'], 'experiment': CFG['experiment'] + f' [variable16] [za-adapt {name}]'}
    return run, rows


def probe():
    import gc, torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    gpu_free_or_exit(); torch.cuda.init(); wd = watchdog('probe')
    run, rows = setup('B'); clips = json.loads(MAN.read_text())['clips']
    train, _ = c3.split(rows, FOLD)
    processor = c3.ft.load_processor()
    enc = sorted(((c3.encode(processor, clips[r['clip_id']], c3.target_of(r)), r['clip_id']) for r in train),
                 key=lambda x: (-x[0][1]['prompt_tokens'], -x[0][1]['supervised_tokens']))[:3]
    torch.cuda.reset_peak_memory_stats(0)
    model = prepare_model_for_kbit_training(c3.ft.load_base(training=True), use_gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False})
    model.model.visual.to(dtype=torch.bfloat16); L = CFG['lora']
    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=L['r'], lora_alpha=L['alpha'], lora_dropout=L['dropout'], bias='none', target_modules=L['target_modules_regex']))
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=CFG['learning_rate'])   # run_fold 과 같은 옵티마이저(실제 step 포함)
    tokens = sum(i['supervised_tokens'] for (b, i), _ in enc)
    res = {'train_pool': len(train), 'alloc_conf': os.environ.get('PYTORCH_CUDA_ALLOC_CONF'), 'after_load': c3.ft.gpu_memory(), 'runs': [],
           'note': '긴 클립 3개 × 2회 = forward+backward(누적)+clip_grad_norm+AdamW.step. 두 번째 회차는 옵티마이저 상태가 잡힌 뒤의 최대치. 검사용 모델·옵티마이저는 폐기, 저장 없음'}
    for rnd in (1, 2):
        opt.zero_grad(set_to_none=True)
        for (b, info), cid in enc:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(**{k: v.to(0) for k, v in b.items()}).loss
            (loss * (info['supervised_tokens'] / tokens)).backward(); g = c3.ft.gpu_memory()
            res['runs'].append({'round': rnd, 'phase': 'backward', 'clip': cid, **info, 'peak_allocated_gib': round(g['peak_allocated_bytes'] / G, 2), 'peak_reserved_gib': round(g['peak_reserved_bytes'] / G, 2)})
            print(res['runs'][-1], flush=True)
        torch.nn.utils.clip_grad_norm_(trainable, CFG['max_grad_norm']); opt.step(); g = c3.ft.gpu_memory()
        res['runs'].append({'round': rnd, 'phase': 'optimizer.step', 'peak_allocated_gib': round(g['peak_allocated_bytes'] / G, 2), 'peak_reserved_gib': round(g['peak_reserved_bytes'] / G, 2)})
        print(res['runs'][-1], flush=True)
    res['max_peak_reserved_gib'] = max(r['peak_reserved_gib'] for r in res['runs']); res['max_peak_allocated_gib'] = max(r['peak_allocated_gib'] for r in res['runs'])
    res['watchdog_max_reserved_gib'] = round(wd['max_reserved_gib'], 2)
    res['ok'] = res['max_peak_reserved_gib'] <= 11.0 and not wd['tripped']
    (HERE / 'results').mkdir(exist_ok=True); c3.ft.write_json(HERE / 'results/memory_probe_expandable.json', res)
    del model, opt, trainable; gc.collect(); torch.cuda.empty_cache()
    print('PROBE', 'OK' if res['ok'] else 'FAIL', res['max_peak_reserved_gib'], flush=True)
    if not res['ok']: raise SystemExit(2)


def train(name):
    import torch
    assert json.loads((HERE / 'results/memory_probe_expandable.json').read_text())['ok'], '메모리 검사(expandable_segments) 미통과'
    gpu_free_or_exit(); torch.cuda.init(); wd = watchdog(f'train_{name}')
    setup(name)
    try:
        c3.run_fold(FOLD)
    finally:
        (HERE / 'logs').mkdir(exist_ok=True)
        (HERE / f'logs/train_{name}_watchdog.json').write_text(json.dumps({'max_reserved_gib': round(wd['max_reserved_gib'], 3), 'tripped': wd['tripped'],
                                                                         'alloc_conf': os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}))
    print('TRAINED', name, 'watchdog max reserved', round(wd['max_reserved_gib'], 2), flush=True)


def constrained(name):
    """finish-analysis 제약 생성과 같은 방식. gate = 규칙('학습 데이터 서브 종료 최대 길이')을 이 어댑터 학습 데이터에 적용 — 기존 7.9 와 같아야 함."""
    import torch
    from peft import PeftModel
    sys.path.insert(0, str(EXP / 'finish-analysis-20261124'))
    import constrained_gen as cg
    gpu_free_or_exit(); torch.cuda.init(); wd = watchdog(f'constrained_{name}')
    run, rows = setup(name)
    rep = json.loads((run / 'folds' / FOLD / 'training_report.json').read_text()); assert rep['status'] == 'success'
    R = {r['clip_id']: r for r in rows}
    gate_rule = max(cg.cs.dur(R[c]) for c in rep['train_ids'] if R[c]['finish_type'] in ('서비스 위너', '서브 에이스', '더블폴트'))
    ocfg = json.loads((EXP / 'finish-analysis-20261124/runs/constrained-gen/config.json').read_text())
    gate = ocfg['gates']['zverev_alcaraz_match_01']; mx = ocfg['max_new_tokens']
    assert round(gate_rule, 1) == gate, (gate_rule, gate)
    lora = {p['clip_id']: p['output'] for p in (json.loads(l) for l in (run / 'folds' / FOLD / 'predictions.jsonl').read_text().splitlines()) if p['system'] == 'lora'}
    clips = json.loads(MAN.read_text())['clips']; processor = c3.ft.load_processor()
    model = PeftModel.from_pretrained(c3.ft.load_base(training=False), str(run / 'adapters' / FOLD)); model.eval()
    recs = []
    for cid in rep['test_ids']:
        r = R[cid]; T = cg.cs.dur(r); gated = T > gate
        b, _ = c3.encode(processor, clips[cid]); b = {k: v.to(0) for k, v in b.items()}
        plain, _ = c3.ft.generate(model, processor, b, max_new_tokens=mx)
        con, st = cg.gen_constrained(model, processor, b, cg.RALLY, mx) if gated else (plain, None)
        recs.append({'clip_id': cid, 'duration_s': round(T, 3), 'gated': gated, 'plain_regen': plain, 'plain_equal_run_fold': plain == lora[cid],
                     'constrained': con, 'stats': st}); print(cid, plain == lora[cid], con, flush=True)
    (run / 'constrained.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in recs))
    print('CONSTRAINED', name, 'plain reproduced', sum(x['plain_equal_run_fold'] for x in recs), '/', len(recs), 'max reserved', round(wd['max_reserved_gib'], 2), flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    {'view': make_view, 'probe': probe}.get(cmd, lambda: None)()
    if cmd == 'train': train(sys.argv[2])
    if cmd == 'constrained': constrained(sys.argv[2])
