"""F형(6종 직접) / H형(end_phase → finish_type) 비교. 학습은 core3_fold.run_fold 그대로(파일 수정 없음).
H형은 이 프로세스 안에서 core3_fold.target_of·PROMPT 만 바꿔 실행한다(다른 설정·데이터·프레임 동일).

  python -B hier.py prep                 : (CPU) view 사본, H형 목표·프롬프트 생성·검증 → results/prep_check.json
  python -B hier.py probe                : H형 목표로 메모리 검사(긴 클립 3개 × 2회, AdamW step 포함, 모델 폐기)
  python -B hier.py train F|H <seed>     : 학습 74 / 평가 ZA S2 50, seed 만 바꿈 → runs/<F|H><seed>/
  python -B hier.py eval F|H <seed>      : 추론 — F: 자유(A) + 정답 그룹 제한(A-G, Oracle) / H: 자유 + B3(예측 그룹 제한) + B2(정답 그룹 고정, Oracle) + 반대 그룹 고정(진단)
                                           F42 는 기존 za-adapt B 어댑터(읽기만)
공통: 승인된 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True 필수, 다른 GPU 프로세스 있으면 중단, 예약 메모리 > 11 GiB 면 즉시 중단.
"""
from __future__ import annotations
import _thread, hashlib, json, os, random, shutil, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / 'mm-retrain-prep-20261124')); sys.path.insert(0, str(EXP / 'finish-analysis-20261124'))
import train_v3 as tv  # noqa: E402
import constrained_gen as cg  # noqa: E402  (FinishConstraint·gen_constrained 만 사용, load() 는 쓰지 않음)
c3 = tv.c3
CFG_TEXT, CFG = tv.CFG_TEXT, tv.CFG
MAN = Path(CFG['frame_manifests']['variable16'])
VIEW_SRC = EXP / 'za-adapt-20261125/data/view_za_split.jsonl'
VIEW = HERE / 'data/view_za_split.jsonl'
F42_ADAPTER = EXP / 'za-adapt-20261125/runs/B/adapters/za_set2_eval'
F42_PRED = EXP / 'za-adapt-20261125/runs/B/folds/za_set2_eval/predictions.jsonl'
FOLD = 'za_set2_eval'; LIMIT = 11.0 * 2 ** 30; G = 2 ** 30
SERVE = ('서브 에이스', '서비스 위너', '더블폴트'); RALLY = ('위너', '아웃', '네트 실수')
PHASE = {**{f: '서브 종료' for f in SERVE}, **{f: '랠리 종료' for f in RALLY}}
GROUP = {'서브 종료': SERVE, '랠리 종료': RALLY}
OTHER = {'서브 종료': '랠리 종료', '랠리 종료': '서브 종료'}
PROMPT_F = c3.PROMPT


def build_prompt_h():
    p = PROMPT_F
    reps = [('아래 세 항목을', '아래 네 항목을'),
            ('"point_winner": 포인트를 딴 선수, "finish_type": 종료 방식}', '"point_winner": 포인트를 딴 선수, "end_phase": 종료 단계, "finish_type": 종료 방식}'),
            ('- finish_type: 위너, 네트 실수, 아웃, 더블폴트, 서브 에이스, 서비스 위너 중 하나\n',
             '- end_phase: 서브 종료(서브 에이스, 서비스 위너, 더블폴트) 또는 랠리 종료(위너, 네트 실수, 아웃)\n'
             '- finish_type: end_phase 그룹 안의 세 가지 중 하나\n')]
    for a, b in reps:
        assert p.count(a) == 1, a
        p = p.replace(a, b)
    return p


PROMPT_H = build_prompt_h()


def target_h(r):
    return json.dumps({'server': r['server_position'], 'point_winner': r['point_winner'], 'end_phase': PHASE[r['finish_type']],
                       'finish_type': r['finish_type']}, ensure_ascii=False, separators=(',', ':'))


TARGET_F = c3.target_of


def sha(b): return hashlib.sha256(b).hexdigest()


def gpu_free_or_exit():
    if os.environ.get('PYTORCH_CUDA_ALLOC_CONF') != 'expandable_segments:True':
        raise SystemExit('승인된 메모리 설정이 없음 — 시작하지 않음')
    q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'], capture_output=True, text=True, check=True).stdout.strip()
    if q: raise SystemExit(f'GPU 에 다른 프로세스 있음 — 시작하지 않음:\n{q}')


def watchdog(tag):
    import torch
    st = {'max_reserved_gib': 0.0, 'tripped': False}

    def loop():
        while True:
            try: m = torch.cuda.max_memory_reserved(0)
            except Exception: m = 0  # noqa: E701
            st['max_reserved_gib'] = max(st['max_reserved_gib'], m / G)
            if m > LIMIT and not st['tripped']:
                st['tripped'] = True; (HERE / 'logs').mkdir(exist_ok=True)
                (HERE / f'logs/{tag}_memory_abort.json').write_text(json.dumps({'reserved_bytes': m, 'at': time.strftime('%H:%M:%S')}))
                print(f'!! 예약 메모리 {m / G:.2f} GiB > 11 GiB — 중단', flush=True); _thread.interrupt_main(); return
            time.sleep(0.05)
    threading.Thread(target=loop, daemon=True).start(); return st


def setup(form, seed):
    assert sha(CFG_TEXT.encode()) == sha((EXP / 'mm-retrain-prep-20261124/config.json').read_bytes()), 'v3 config 변경됨'
    assert sha(MAN.read_bytes()) == CFG['frame_manifest_sha256']['variable16'], 'variable16 manifest 변경됨'
    info = json.loads((HERE / 'data/view_info.json').read_text()); assert sha(VIEW.read_bytes()) == info['view_sha256']
    rows = [json.loads(l) for l in VIEW.read_text().splitlines() if l.strip()]
    run = HERE / 'runs' / f'{form}{seed}'; run.mkdir(parents=True, exist_ok=True)
    if not (run / 'config.json').exists(): (run / 'config.json').write_text(CFG_TEXT)
    (run / 'condition.json').write_text(json.dumps({'form': form, 'seed': seed, 'prompt': PROMPT_H if form == 'H' else PROMPT_F,
                                                    'target_example': (target_h if form == 'H' else TARGET_F)(rows[0]),
                                                    'alloc_conf': os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}, ensure_ascii=False, indent=1))
    c3.ROOT = run; c3.CFG_TEXT = CFG_TEXT; c3.DATASET = VIEW; c3.FRAME_MANIFEST = MAN; c3.FOLDS = (FOLD,)
    c3.EXCLUDED = tuple(CFG['excluded_clips'])
    c3.CONFIG = {**CFG, 'dataset_sha256': info['view_sha256'], 'seed': seed, 'experiment': CFG['experiment'] + f' [variable16] [hier-finish {form} seed {seed}]'}
    c3.PROMPT = PROMPT_H if form == 'H' else PROMPT_F
    c3.target_of = target_h if form == 'H' else TARGET_F
    return run, rows


def prep():
    (HERE / 'data').mkdir(exist_ok=True)
    src = VIEW_SRC.read_bytes()
    if VIEW.exists() and VIEW.read_bytes() != src: raise SystemExit('view 사본 다름')
    VIEW.write_bytes(src)
    zinfo = json.loads((EXP / 'za-adapt-20261125/data/view_info.json').read_text()); assert sha(src) == zinfo['view_sha256']
    (HERE / 'data/view_info.json').write_text(json.dumps({**zinfo, 'copied_from': str(VIEW_SRC)}, ensure_ascii=False, indent=1))
    run, rows = setup('H', 42)
    train, test = c3.split(rows, FOLD)
    tok = c3.ft.load_processor().tokenizer
    chk = {'train': len(train), 'test': len(test), 'test_in_train': len({r['clip_id'] for r in train} & {r['clip_id'] for r in test}),
           'train_groups': sorted({r['session_id'] for r in train}), 'test_groups': sorted({r['session_id'] for r in test}),
           'prompt_f': PROMPT_F, 'prompt_h': PROMPT_H, 'targets_ok': 0, 'target_token_len': {'F': [], 'H': []}, 'examples': []}
    for r in train:
        t = target_h(r); d = json.loads(t)
        assert list(d) == ['server', 'point_winner', 'end_phase', 'finish_type'] and d['finish_type'] in GROUP[d['end_phase']]
        assert json.loads(TARGET_F(r)) == {k: d[k] for k in ('server', 'point_winner', 'finish_type')}
        m, pred, gold = c3.score(t, r); assert m['all3']
        chk['targets_ok'] += 1
        chk['target_token_len']['F'].append(len(tok(TARGET_F(r), add_special_tokens=False)['input_ids']))
        chk['target_token_len']['H'].append(len(tok(t, add_special_tokens=False)['input_ids']))
    random.Random(0).shuffle(ex := list(train)); chk['examples'] = [{'clip': r['clip_id'], 'F': TARGET_F(r), 'H': target_h(r)} for r in ex[:5]]
    L = chk['target_token_len']; chk['target_token_len'] = {k: {'min': min(v), 'max': max(v), 'mean': round(sum(v) / len(v), 1)} for k, v in L.items()}
    chk['prompt_token_len'] = {'F': len(tok(PROMPT_F)['input_ids']), 'H': len(tok(PROMPT_H)['input_ids'])}
    chk['h_phase_dist_train'] = {p: sum(PHASE[r['finish_type']] == p for r in train) for p in GROUP}
    # 강제 접두부 토큰화 확인(디코딩 B2·반대 고정)
    pre = '{"server":"아래쪽","point_winner":"위쪽","end_phase":"랠리 종료","finish_type":"'
    chk['forced_prefix_roundtrip'] = tok.decode(tok(pre, add_special_tokens=False)['input_ids']) == pre
    ok = chk['train'] == 74 and chk['test'] == 50 and chk['test_in_train'] == 0 and chk['targets_ok'] == 74 and chk['forced_prefix_roundtrip']
    chk['ok'] = ok
    (HERE / 'results').mkdir(exist_ok=True); c3.ft.write_json(HERE / 'results/prep_check.json', chk)
    shutil.rmtree(run)   # prep 용 임시 runs/H42 (설정 사본만) 제거 — 학습 때 다시 생성
    print(json.dumps({k: v for k, v in chk.items() if k not in ('prompt_f',)}, ensure_ascii=False, indent=1))
    if not ok: raise SystemExit('준비 검사 실패')


def probe():
    import gc, torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    gpu_free_or_exit(); torch.cuda.init(); wd = watchdog('probe_H')
    run, rows = setup('H', 42); clips = json.loads(MAN.read_text())['clips']
    train, _ = c3.split(rows, FOLD); processor = c3.ft.load_processor()
    enc = sorted(((c3.encode(processor, clips[r['clip_id']], c3.target_of(r)), r['clip_id']) for r in train),
                 key=lambda x: (-x[0][1]['prompt_tokens'], -x[0][1]['supervised_tokens']))[:3]
    torch.cuda.reset_peak_memory_stats(0)
    model = prepare_model_for_kbit_training(c3.ft.load_base(training=True), use_gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False})
    model.model.visual.to(dtype=torch.bfloat16); L = CFG['lora']
    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=L['r'], lora_alpha=L['alpha'], lora_dropout=L['dropout'], bias='none', target_modules=L['target_modules_regex']))
    model.train(); params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=CFG['learning_rate']); tokens = sum(i['supervised_tokens'] for (b, i), _ in enc)
    res = {'form': 'H', 'alloc_conf': os.environ.get('PYTORCH_CUDA_ALLOC_CONF'), 'runs': [], 'note': '긴 클립 3개 × 2회 forward+backward+clip+AdamW.step, 검사 모델·옵티마이저 폐기, 저장 없음'}
    for rnd in (1, 2):
        opt.zero_grad(set_to_none=True)
        for (b, info), cid in enc:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(**{k: v.to(0) for k, v in b.items()}).loss
            (loss * (info['supervised_tokens'] / tokens)).backward(); g = c3.ft.gpu_memory()
            res['runs'].append({'round': rnd, 'clip': cid, **info, 'peak_reserved_gib': round(g['peak_reserved_bytes'] / G, 2), 'peak_allocated_gib': round(g['peak_allocated_bytes'] / G, 2)})
        torch.nn.utils.clip_grad_norm_(params, CFG['max_grad_norm']); opt.step(); g = c3.ft.gpu_memory()
        res['runs'].append({'round': rnd, 'phase': 'optimizer.step', 'peak_reserved_gib': round(g['peak_reserved_bytes'] / G, 2), 'peak_allocated_gib': round(g['peak_allocated_bytes'] / G, 2)})
        print(res['runs'][-1], flush=True)
    res['max_peak_reserved_gib'] = max(r['peak_reserved_gib'] for r in res['runs']); res['ok'] = res['max_peak_reserved_gib'] <= 11.0 and not wd['tripped']
    c3.ft.write_json(HERE / 'results/memory_probe_H.json', res)
    del model, opt, params; gc.collect(); torch.cuda.empty_cache()
    shutil.rmtree(run)
    print('PROBE', 'OK' if res['ok'] else 'FAIL', res['max_peak_reserved_gib'], flush=True)
    if not res['ok']: raise SystemExit(2)


def train(form, seed):
    import torch
    assert json.loads((HERE / 'results/memory_probe_H.json').read_text())['ok'], '메모리 검사 미통과'
    gpu_free_or_exit(); torch.cuda.init(); wd = watchdog(f'train_{form}{seed}')
    setup(form, seed)
    try:
        c3.run_fold(FOLD)
    finally:
        (HERE / 'logs').mkdir(exist_ok=True)
        (HERE / f'logs/train_{form}{seed}_watchdog.json').write_text(json.dumps({'max_reserved_gib': round(wd['max_reserved_gib'], 3), 'tripped': wd['tripped']}))
    print('TRAINED', form, seed, round(wd['max_reserved_gib'], 2), flush=True)


def gen_forced(model, processor, b, prefix, allowed, mx):
    """어시스턴트 출력 앞부분(prefix)을 고정하고 이어서 생성. finish_type 값은 allowed 로 제한(cg.FinishConstraint 그대로)."""
    import torch
    from transformers import LogitsProcessorList
    tok = processor.tokenizer; plen = b['input_ids'].shape[-1]
    suf = tok(prefix, add_special_tokens=False, return_tensors='pt')['input_ids'].to(b['input_ids'].device)
    b2 = dict(b); b2['input_ids'] = torch.cat((b['input_ids'], suf), 1); b2['attention_mask'] = torch.ones_like(b2['input_ids'])
    if 'mm_token_type_ids' in b:
        m = b['mm_token_type_ids']; b2['mm_token_type_ids'] = torch.cat((m, torch.zeros_like(suf, dtype=m.dtype)), 1)
    settings = dict(c3.ft.GENERATION); settings['max_new_tokens'] = mx
    eos = model.generation_config.eos_token_id; eos = [eos] if isinstance(eos, int) else list(eos)
    fc = cg.FinishConstraint(tok, plen, allowed, eos)   # 생성 부분 = 고정 접두부 + 새 토큰 → 접두부 안의 표식 뒤 값만 제한
    with torch.inference_mode():
        ids = model.generate(**b2, **settings, logits_processor=LogitsProcessorList([fc]))
    ans = ids[0, b2['input_ids'].shape[-1]:]
    return prefix + processor.decode(ans, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip(), {'interventions': fc.interventions, 'no_valid': fc.no_valid}


def evaluate(form, seed):
    import torch
    from peft import PeftModel
    gpu_free_or_exit(); torch.cuda.init(); wd = watchdog(f'eval_{form}{seed}')
    run, rows = setup(form, seed); R = {r['clip_id']: r for r in rows}
    if form == 'F' and seed == 42:
        adapter = F42_ADAPTER; stored = F42_PRED
    else:
        adapter = run / 'adapters' / FOLD; stored = run / 'folds' / FOLD / 'predictions.jsonl'
        assert json.loads((run / 'folds' / FOLD / 'training_report.json').read_text())['status'] == 'success'
    lora = {p['clip_id']: p['output'] for p in (json.loads(l) for l in stored.read_text().splitlines()) if p['system'] == 'lora'}
    _, test = c3.split(rows, FOLD); clips = json.loads(MAN.read_text())['clips']; processor = c3.ft.load_processor()
    mx = CFG['generation']['max_new_tokens']
    model = PeftModel.from_pretrained(c3.ft.load_base(training=False), str(adapter)); model.eval()
    out = run / 'eval.jsonl'
    if out.exists(): raise FileExistsError(out)
    recs = []
    for r in test:
        cid = r['clip_id']; gold_phase = PHASE[r['finish_type']]
        b, _ = c3.encode(processor, clips[cid]); b = {k: v.to(0) for k, v in b.items()}
        free, _ = c3.ft.generate(model, processor, b, max_new_tokens=mx)
        rec = {'clip_id': cid, 'gold_finish': r['finish_type'], 'gold_phase': gold_phase, 'free': free, 'free_equal_stored': free == lora[cid]}
        if form == 'F':
            rec['A_G_oracle'], rec['A_G_stats'] = cg.gen_constrained(model, processor, b, GROUP[gold_phase], mx)
        else:
            _, p = c3.parse(free); ph = (p or {}).get('end_phase')
            rec['pred_phase'] = ph if ph in GROUP else None
            rec['B3'] = cg.gen_constrained(model, processor, b, GROUP[ph], mx)[0] if ph in GROUP else None
            k = free.find('"end_phase":"')
            if k >= 0:
                for name, phase in (('B2_oracle', gold_phase), ('reverse_diag', OTHER[gold_phase])):
                    rec[name], _ = gen_forced(model, processor, b, free[:k] + f'"end_phase":"{phase}","finish_type":"', GROUP[phase], mx)
            else:
                rec['B2_oracle'] = rec['reverse_diag'] = None; rec['note'] = 'end_phase 표식 없음 — 고정 디코딩 불가(무효로 집계)'
        recs.append(rec); print(cid, rec['free_equal_stored'], free, '|', rec.get('A_G_oracle') or rec.get('B3'), '|', rec.get('B2_oracle', ''), flush=True)
    out.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in recs))
    (HERE / 'logs').mkdir(exist_ok=True)
    (HERE / f'logs/eval_{form}{seed}_watchdog.json').write_text(json.dumps({'max_reserved_gib': round(wd['max_reserved_gib'], 3), 'tripped': wd['tripped']}))
    print('EVAL', form, seed, 'free==stored', sum(x['free_equal_stored'] for x in recs), '/', len(recs), 'max reserved', round(wd['max_reserved_gib'], 2), flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'prep': prep()
    elif a[0] == 'probe': probe()
    elif a[0] == 'train': train(a[1], int(a[2]))
    elif a[0] == 'eval': evaluate(a[1], int(a[2]))
