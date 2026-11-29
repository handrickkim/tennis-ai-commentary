"""mm-retrain-v3 실행기 — 기존 core3_fold.py 의 학습·평가 루프를 그대로 재사용(경로·데이터·프레임만 바꿈).

이 파일은 준비 단계에서 작성만 했고 학습은 실행하지 않았다(--dry-run 만 실행).
기존 어댑터·데이터셋은 읽기만 하며, 산출물은 이 폴더의 runs/<frames>/ 에만 생긴다.

단계(순서 고정):
  0) --dry-run      : GPU 없이 프로세서만 로드. 분할·누수 검사, 모든 클립 인코딩(영상 토큰 수) 확인
  1) --memory-probe : 학습 메모리 측정(가장 긴 학습 입력 3개로 forward+backward, 옵티마이저 step 없음, 어댑터 저장 없음)
                      예약 메모리 > 11 GiB 이면 fold 학습 금지 → config.memory_gate.fallback 순서로 조정
  2) --fold <그룹>  : core3_fold.run_fold 그대로(학습 → 저장 → 재로드 검증 → 같은 프레임으로 base/lora 영상 단독 예측)
  3) --eval-existing: 기존 core3 어댑터를 같은 프레임·프롬프트·생성 설정으로 평가(가중치 변경 없음)
  4) --summarize    : 영상 단독 예측 해시 고정 → 지표 집계 → (그 뒤) 점수판 보조 비교
사용법: python -I -B train_v3.py --frames variable16 --dry-run
"""
from __future__ import annotations
import argparse, hashlib, json, math, shutil, sys, time
from collections import Counter
from pathlib import Path

EXP = Path(__file__).resolve().parent
PROJECT = EXP.parents[1]
sys.path.insert(0, str(PROJECT / 'experiments/multimodal-core3-20261122'))
import core3_fold as c3  # noqa: E402  (ft·load_frames·parse·sign_test 경로도 함께 추가됨)

CFG_TEXT = (EXP / 'config.json').read_text()
CFG = json.loads(CFG_TEXT)
FOLDS = tuple(CFG['folds'])
OLD_FOLDS = tuple(c3.FOLDS)   # 기존 core3 어댑터 이름(setup 이 c3.FOLDS 를 바꾸기 전에 보관)
CORE3_ADAPTERS = PROJECT / 'experiments/multimodal-core3-20261122/adapters'
REGISTRY = PROJECT / 'semiauto-commentary/match_review_data/zverev_alcaraz_match_01/registry.json'
G = 2 ** 30


def sha(b): return hashlib.sha256(b).hexdigest()


def setup(frames):
    """core3_fold 모듈 전역값만 바꿔서 run_fold/encode/score 를 재사용한다(core3_fold.py 파일은 수정하지 않음)."""
    if sha(CFG_TEXT.encode()) != sha((EXP / 'config.json').read_bytes()):
        raise SystemExit('config 변경됨')
    view = Path(CFG['view']); man = Path(CFG['frame_manifests'][frames])
    if sha(view.read_bytes()) != CFG['view_sha256'] or sha(man.read_bytes()) != CFG['frame_manifest_sha256'][frames]:
        raise SystemExit('view/프레임 manifest 해시 불일치')
    run = EXP / 'runs' / frames; run.mkdir(parents=True, exist_ok=True)
    if not (run / 'config.json').exists():
        shutil.copyfile(EXP / 'config.json', run / 'config.json')
    c3.ROOT = run; c3.CFG_TEXT = CFG_TEXT; c3.DATASET = view; c3.FRAME_MANIFEST = man; c3.FOLDS = FOLDS
    c3.EXCLUDED = tuple(CFG['excluded_clips'])
    c3.CONFIG = {**CFG, 'dataset_sha256': CFG['view_sha256'], 'experiment': CFG['experiment'] + f' [{frames}]'}
    rows = [json.loads(l) for l in view.read_text().splitlines() if l.strip()]
    return run, rows, json.loads(man.read_text())['clips']


def dry_run(frames):
    run, rows, clips = setup(frames)
    processor = c3.ft.load_processor(); rep = {'frames': frames, 'folds': {}, 'clips': {}}
    for r in rows:
        b, info = c3.encode(processor, clips[r['clip_id']], c3.target_of(r))
        rep['clips'][r['clip_id']] = {'frames': len(clips[r['clip_id']]['frames']), **info,
                                      'pixel_mib': round(b['pixel_values_videos'].numel() * b['pixel_values_videos'].element_size() / 2**20, 1)}
    for fold in FOLDS:
        train, test = c3.split(rows, fold)
        fr = lambda rs: {f['rgb_sha256'] for r in rs for f in clips[r['clip_id']]['frames']}
        rep['folds'][fold] = {'train': len(train), 'test': len(test), 'test_groups': sorted({r['session_id'] for r in test}),
                              'group_overlap': sorted({r['session_id'] for r in train} & {r['session_id'] for r in test}),
                              'frame_rgb_overlap': len(fr(train) & fr(test)),
                              'train_prompt_tokens_max': max(rep['clips'][r['clip_id']]['prompt_tokens'] + rep['clips'][r['clip_id']]['supervised_tokens'] for r in train),
                              'train_pixel_gib_cpu': round(sum(rep['clips'][r['clip_id']]['pixel_mib'] for r in train) / 1024, 2),
                              'optimizer_steps': CFG['epochs'] * math.ceil(len(train) / CFG['gradient_accumulation'])}
        assert rep['folds'][fold]['test_groups'] == [fold] and not rep['folds'][fold]['group_overlap'] and not rep['folds'][fold]['frame_rgb_overlap']
    vt = [c['video_tokens'] for c in rep['clips'].values()]
    rep['video_tokens'] = {'min': min(vt), 'max': max(vt), 'mean': round(sum(vt) / len(vt))}
    c3.ft.write_json(run / 'dry_run.json', rep)
    print(json.dumps({k: v for k, v in rep.items() if k != 'clips'}, ensure_ascii=False, indent=1))


def memory_probe(frames):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    run, rows, clips = setup(frames)
    out = run / 'memory_probe.json'
    processor = c3.ft.load_processor()
    enc = sorted(((c3.encode(processor, clips[r['clip_id']], c3.target_of(r)), r['clip_id']) for r in rows),
                 key=lambda x: -x[0][1]['prompt_tokens'])[:3]
    torch.cuda.reset_peak_memory_stats(0)
    model = prepare_model_for_kbit_training(c3.ft.load_base(training=True), use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={'use_reentrant': False})
    model.model.visual.to(dtype=torch.bfloat16); L = CFG['lora']
    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=L['r'], lora_alpha=L['alpha'], lora_dropout=L['dropout'],
                                             bias='none', target_modules=L['target_modules_regex']))
    model.train(); res = {'frames': frames, 'gpu': torch.cuda.get_device_name(0), 'after_load': c3.ft.gpu_memory(), 'runs': [],
                          'note': 'forward+backward 만, optimizer step·어댑터 저장 없음'}
    for (b, info), cid in enc:
        torch.cuda.reset_peak_memory_stats(0)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = model(**{k: v.to(0) for k, v in b.items()}).loss
        loss.backward(); model.zero_grad(set_to_none=True); g = c3.ft.gpu_memory()
        res['runs'].append({'clip': cid, **info, 'peak_allocated_gib': round(g['peak_allocated_bytes'] / G, 2),
                            'peak_reserved_gib': round(g['peak_reserved_bytes'] / G, 2)})
        print(res['runs'][-1], flush=True)
    res['ok'] = max(r['peak_reserved_gib'] for r in res['runs']) <= CFG['memory_gate']['stop_reserved_gib']
    c3.ft.write_json(out, res); print('OK' if res['ok'] else '메모리 한도 초과 — fold 학습 금지, fallback 적용')


def eval_existing(frames, fold):
    """기존 core3 어댑터(가중치 그대로)를 같은 프레임으로 평가. M0k fold 는 그 fold 의 어댑터, 신규 경기는 4개 각각."""
    import torch
    from peft import PeftModel
    run, rows, clips = setup(frames)
    out = run / 'existing' / f'{fold}.jsonl'
    if out.exists():
        raise FileExistsError('기존 결과 보존')
    use = [fold] if fold in OLD_FOLDS else list(OLD_FOLDS)
    processor = c3.ft.load_processor()
    model = PeftModel.from_pretrained(c3.ft.load_base(training=False), CORE3_ADAPTERS / use[0], adapter_name=use[0])
    for n in use[1:]:
        model.load_adapter(CORE3_ADAPTERS / n, adapter_name=n)
    model.eval(); preds = []
    _, test = c3.split(rows, fold)
    for r in test:
        b, _ = c3.encode(processor, clips[r['clip_id']]); b = {k: v.to(0) for k, v in b.items()}
        for n in use:
            model.set_adapter(n)
            text, stats = c3.ft.generate(model, processor, b, max_new_tokens=CFG['generation']['max_new_tokens'])
            m, pred, gold = c3.score(text, r)
            preds.append({'fold': fold, 'clip_id': r['clip_id'], 'system': f'existing_core3:{n}', 'output': text, 'pred': pred, 'gold': gold, 'metrics': m})
        print(r['clip_id'], [p['pred'] for p in preds[-len(use):]], flush=True)
    out.parent.mkdir(exist_ok=True)
    out.write_text(''.join(json.dumps(p, ensure_ascii=False) + '\n' for p in preds))


def summarize(frames):
    run, rows, _ = setup(frames)
    preds = []
    for fold in FOLDS:
        for p in (run / 'folds' / fold / 'predictions.jsonl', run / 'existing' / f'{fold}.jsonl'):
            if p.exists():
                preds += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    if not preds:
        raise SystemExit('예측 없음')
    frozen = {str(p): sha(p.read_bytes()) for fold in FOLDS for p in (run / 'folds' / fold / 'predictions.jsonl', run / 'existing' / f'{fold}.jsonl') if p.exists()}
    c3.ft.write_json(run / 'results/video_only_frozen.json', {'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'sha256': frozen})
    # 기존 어댑터 4개의 다수결(신규 경기 fold) — fullmatch 1차 분석과 같은 집계(4개 중 3개 이상)
    za = [p for p in preds if p['system'].startswith('existing_core3:') and p['fold'] == 'zverev_alcaraz_match_01']
    by = {}
    for p in za:
        by.setdefault(p['clip_id'], []).append(p)
    for cid, ps in by.items():
        vote = {}
        for k in ('server', 'point_winner', 'finish_type'):
            v, n = Counter(x['pred'][k] for x in ps).most_common(1)[0]; vote[k] = v if n >= 3 else None
        g = ps[0]['gold']; m = {k: vote[k] == g[k] for k in g}; m['all3'] = all(m.values())
        preds.append({'fold': ps[0]['fold'], 'clip_id': cid, 'system': 'existing_core3:vote', 'pred': vote, 'gold': g, 'metrics': m})
    for p in preds:
        if p['system'].startswith('existing_core3:match_session') and p['fold'] != 'zverev_alcaraz_match_01':
            p['system'] = 'existing_core3'
    K = ('server', 'point_winner', 'finish_type', 'all3')
    SERVE = ('서브 에이스', '서비스 위너', '더블폴트')

    def agg(ps):
        a = {'n': len(ps), **{k: sum(bool(p['metrics'][k]) for p in ps) for k in K}}
        a['pred_server_wins'] = sum(p['pred']['point_winner'] is not None and p['pred']['point_winner'] == p['pred']['server'] for p in ps)
        a['gold_server_wins'] = sum(p['gold']['point_winner'] == p['gold']['server'] for p in ps)
        a['pred_service_winner'] = sum(p['pred']['finish_type'] == '서비스 위너' for p in ps)
        a['serve_vs_rally_correct'] = sum((p['pred']['finish_type'] in SERVE) == (p['gold']['finish_type'] in SERVE) for p in ps)
        a['winner_acc_server_won'] = [sum(p['metrics']['point_winner'] for p in ps if p['gold']['point_winner'] == p['gold']['server']), a['gold_server_wins']]
        a['winner_acc_receiver_won'] = [sum(p['metrics']['point_winner'] for p in ps if p['gold']['point_winner'] != p['gold']['server']), a['n'] - a['gold_server_wins']]
        a['by_gold_finish'] = {f: [sum(p['metrics']['finish_type'] for p in ps if p['gold']['finish_type'] == f), sum(p['gold']['finish_type'] == f for p in ps)]
                               for f in c3.FINISHES}
        a['finish_confusion'] = dict(Counter(f"{p['gold']['finish_type']} → {p['pred']['finish_type']}" for p in ps).most_common())
        return a
    systems = sorted({p['system'] for p in preds})
    res = {'frames': frames, 'note': '영상 단독 예측(점수판 미사용) 지표. 점수판 보조 비교는 아래 scoreboard_aux 에 따로', 'systems': {}, 'paired': {}}
    for s in systems:
        ps = [p for p in preds if p['system'] == s]
        res['systems'][s] = {'overall': agg(ps), 'by_fold': {f: agg([p for p in ps if p['fold'] == f]) for f in FOLDS if any(p['fold'] == f for p in ps)}}
    idx = {(p['system'], p['clip_id']): p for p in preds}
    for a, b in (('lora', 'base'), ('lora', 'existing_core3'), ('lora', 'existing_core3:vote')):
        common = [c for (s, c) in idx if s == a and (b, c) in idx]
        if common:
            res['paired'][f'{a} vs {b}'] = {k: {'a_only': (x := sum(idx[(a, c)]['metrics'][k] and not idx[(b, c)]['metrics'][k] for c in common)),
                                                'b_only': (y := sum(idx[(b, c)]['metrics'][k] and not idx[(a, c)]['metrics'][k] for c in common)),
                                                'sign_test_p': round(c3.sign_test(x, y), 4)} for k in K} | {'n': len(common)}
    # 점수판 보조 비교(영상 예측 고정 후, 신규 경기만): 득점 선수 예측 vs 점수판 판정 — 예측은 바꾸지 않음
    reg = {p['point_id']: p for p in json.loads(REGISTRY.read_text())['points']}
    sb = {}
    for s in systems:
        ps = [p for p in preds if p['system'] == s and p['clip_id'] in reg and (reg[p['clip_id']].get('scoreboard') or {}).get('winner_side') in ('위쪽', '아래쪽')]
        if ps:
            sb[s] = {'scoreboard_decided': len(ps), 'pred_equals_scoreboard': sum(p['pred']['point_winner'] == reg[p['clip_id']]['scoreboard']['winner_side'] for p in ps)}
    res['scoreboard_aux'] = sb
    c3.ft.write_json(run / 'results/summary_v3.json', res)
    print(json.dumps({s: {k: v for k, v in res['systems'][s]['overall'].items() if k not in ('finish_confusion',)} for s in systems}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', choices=tuple(CFG['frame_manifests']), default=CFG['primary_frames'])
    ap.add_argument('--fold', choices=FOLDS)
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ('dry-run', 'memory-probe', 'train', 'eval-existing', 'summarize'):
        g.add_argument('--' + f, action='store_true')
    a = ap.parse_args()
    if a.dry_run:
        dry_run(a.frames)
    elif a.memory_probe:
        memory_probe(a.frames)
    elif a.summarize:
        summarize(a.frames)
    else:
        if not a.fold:
            raise SystemExit('--fold 필요')
        if a.train:
            if not (EXP / 'runs' / a.frames / 'memory_probe.json').exists() or not json.loads((EXP / 'runs' / a.frames / 'memory_probe.json').read_text())['ok']:
                raise SystemExit('memory_probe 통과 기록이 없음 — 먼저 --memory-probe')
            setup(a.frames); c3.run_fold(a.fold)
        else:
            eval_existing(a.frames, a.fold)
