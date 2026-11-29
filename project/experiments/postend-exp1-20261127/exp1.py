"""실험 1 학습·평가 — 기존 F형(hier-finish F, za-adapt B) 과 같은 설정에서 입력 프레임 manifest 만 교체.

  python -B exp1.py tokens        : (CPU) 124 클립을 기존/새 manifest 로 인코딩해 영상·프롬프트 토큰 수가 모두 같은지 확인 → results/token_check.json
  python -B exp1.py train <seed>  : 학습 74 / 평가 ZA 2세트 50 (core3_fold.run_fold 그대로) → runs/E1_<seed>/
  python -B exp1.py score         : 기존 F42·F43·F44 저장 예측과 새 E1 예측을 같은 지표로 비교 → results/
고정: freeze_exp1.json 해시가 맞아야 실행. 프롬프트·목표·LoRA·epoch·lr·데이터 분할 = v3 config + hier F형 그대로. AF 미사용.
"""
from __future__ import annotations
import _thread, hashlib, json, math, os, subprocess, sys, threading, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent; EXP = HERE.parent
sys.path.insert(0, str(EXP / 'mm-retrain-prep-20261124'))
import train_v3 as tv  # noqa: E402
c3 = tv.c3; CFG_TEXT, CFG = tv.CFG_TEXT, tv.CFG
MAN = HERE / 'manifest_postend.json'; BASE_MAN = Path(CFG['frame_manifests']['variable16'])
VIEW = EXP / 'hier-finish-20261125/data/view_za_split.jsonl'; VIEW_INFO = EXP / 'hier-finish-20261125/data/view_info.json'
FOLD = 'za_set2_eval'; LIMIT = 11.0 * 2 ** 30; G = 2 ** 30
BASELINE = {42: EXP / 'za-adapt-20261125/runs/B/folds/za_set2_eval/predictions.jsonl',
            43: EXP / 'hier-finish-20261125/runs/F43/folds/za_set2_eval/predictions.jsonl',
            44: EXP / 'hier-finish-20261125/runs/F44/folds/za_set2_eval/predictions.jsonl'}
FIN = ['위너', '아웃', '네트 실수', '서브 에이스', '서비스 위너', '더블폴트']
sha = lambda b: hashlib.sha256(b).hexdigest()


def verify():
    fz = json.loads((HERE / 'freeze_exp1.json').read_text())
    bad = [f for f, h in fz['sha256'].items() if sha((Path(f) if f.startswith('/') else HERE / f).read_bytes()) != h]
    if bad: raise SystemExit(f'고정 해시 불일치: {bad}')


def setup(seed):
    assert sha(CFG_TEXT.encode()) == sha((EXP / 'mm-retrain-prep-20261124/config.json').read_bytes())
    info = json.loads(VIEW_INFO.read_text()); assert sha(VIEW.read_bytes()) == info['view_sha256']
    run = HERE / 'runs' / f'E1_{seed}'; run.mkdir(parents=True, exist_ok=True)
    if not (run / 'config.json').exists(): (run / 'config.json').write_text(CFG_TEXT)
    c3.ROOT = run; c3.CFG_TEXT = CFG_TEXT; c3.DATASET = VIEW; c3.FRAME_MANIFEST = MAN; c3.FOLDS = (FOLD,)
    c3.EXCLUDED = tuple(CFG['excluded_clips'])
    c3.CONFIG = {**CFG, 'dataset_sha256': info['view_sha256'], 'seed': seed, 'experiment': CFG['experiment'] + f' [postend-exp1 seed {seed}] (variable16 + 종료 후 최대 2초)'}
    (run / 'condition.json').write_text(json.dumps({'seed': seed, 'manifest': str(MAN), 'manifest_sha256': sha(MAN.read_bytes()), 'prompt': c3.PROMPT,
                                                    'alloc_conf': os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}, ensure_ascii=False, indent=1))
    return run


def tokens():
    verify(); proc = c3.ft.load_processor()
    new = json.loads(MAN.read_text())['clips']; old = json.loads(BASE_MAN.read_text())['clips']; bad = []; ptd = []; n = 0
    for cid in new:
        b1, i1 = c3.encode(proc, old[cid]); b2, i2 = c3.encode(proc, new[cid]); n += 1
        if i1['video_tokens'] != i2['video_tokens'] or tuple(b1['video_grid_thw'][0].tolist()) != tuple(b2['video_grid_thw'][0].tolist()): bad.append((cid, i1, i2))
        if i1['prompt_tokens'] != i2['prompt_tokens']: ptd.append((cid, i2['prompt_tokens'] - i1['prompt_tokens']))
    # 프레임 수·해상도 = 영상 토큰·grid 로 확인. 프롬프트 토큰은 프레임 시각 문자열(타임스탬프) 자릿수 변화로 ±몇 개 달라질 수 있어 기록만
    rep = {'clips': n, 'video_token_or_grid_mismatch': bad, 'prompt_token_diff(new-old)': ptd, 'ok': not bad}; (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results/token_check.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1) + '\n'); print(rep)
    if bad: raise SystemExit('토큰 수 불일치')


def gpu_free_or_exit():
    if os.environ.get('PYTORCH_CUDA_ALLOC_CONF') != 'expandable_segments:True': raise SystemExit('메모리 설정 없음')
    q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'], capture_output=True, text=True, check=True).stdout.strip()
    if q: raise SystemExit(f'GPU 사용 중:\n{q}')


def watchdog(tag):
    import torch
    st = {'max_reserved_gib': 0.0, 'tripped': False}
    def loop():
        while True:
            try: m = torch.cuda.max_memory_reserved(0)
            except Exception: m = 0  # noqa: E701
            st['max_reserved_gib'] = max(st['max_reserved_gib'], m / G)
            if m > LIMIT and not st['tripped']:
                st['tripped'] = True; print(f'!! 예약 메모리 {m / G:.2f} GiB > 11 GiB — 중단', flush=True); _thread.interrupt_main(); return
            time.sleep(0.05)
    threading.Thread(target=loop, daemon=True).start(); return st


def train(seed):
    verify(); assert json.loads((HERE / 'results/token_check.json').read_text())['ok']
    import torch
    gpu_free_or_exit(); torch.cuda.init(); wd = watchdog(f'E1_{seed}'); setup(seed); t0 = time.time()
    try:
        c3.run_fold(FOLD)
    finally:
        (HERE / 'logs').mkdir(exist_ok=True)
        (HERE / f'logs/train_E1_{seed}.json').write_text(json.dumps({'max_reserved_gib': round(wd['max_reserved_gib'], 3), 'tripped': wd['tripped'], 'seconds': round(time.time() - t0, 1)}))
    print('TRAINED', seed, round(wd['max_reserved_gib'], 2), flush=True)


def load_preds(path):
    out = {}
    for l in Path(path).read_text().splitlines():
        x = json.loads(l)
        if x['system'] == 'lora': out[x['clip_id']] = (x['pred'], x['gold'])
    return out


def f1_macro(gold, pred, labels):
    fs = []
    for c in labels:
        tp = sum(g == c and p == c for g, p in zip(gold, pred)); fp = sum(g != c and p == c for g, p in zip(gold, pred)); fn = sum(g == c and p != c for g, p in zip(gold, pred))
        if tp + fp + fn == 0: continue
        fs.append(0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(fs) / len(fs)


def metrics(P):
    ids = sorted(P); gold = [P[i][1] for i in ids]; pred = [P[i][0] for i in ids]; n = len(ids)
    gw = [g['point_winner'] for g in gold]; pw = [p.get('point_winner') for p in pred]; gf = [g['finish_type'] for g in gold]; pf = [p.get('finish_type') for p in pred]
    rec = lambda f: (sum(a == f and b == f for a, b in zip(gf, pf)), sum(a == f for a in gf))
    recv = [i for i, g in enumerate(gold) if g['point_winner'] != g['server']]
    o, on = rec('아웃'); nt, nn = rec('네트 실수')
    return {'n': n, 'server_acc': sum(p.get('server') == g['server'] for p, g in zip(pred, gold)) / n,
            'winner_acc': sum(a == b for a, b in zip(gw, pw)) / n, 'winner_macro_f1': f1_macro(gw, pw, ['위쪽', '아래쪽']),
            'finish_acc': sum(a == b for a, b in zip(gf, pf)) / n, 'finish_macro_f1': f1_macro(gf, pf, FIN),
            'out_recall': o / on, 'net_recall': nt / nn, 'out_net_recall': (o + nt) / (on + nn),
            'receiver_win_recall': sum(pw[i] == gw[i] for i in recv) / len(recv),
            'pred_server_win_rate': sum(p.get('point_winner') is not None and p.get('point_winner') == p.get('server') for p in pred) / n,
            'all3_acc': sum(p.get('server') == g['server'] and p.get('point_winner') == g['point_winner'] and p.get('finish_type') == g['finish_type'] for p, g in zip(pred, gold)) / n,
            'pred_finish_dist': dict(Counter(pf)), 'pred_service_winner': sum(f == '서비스 위너' for f in pf),
            'confusion': {g: dict(Counter(p for gg, p in zip(gf, pf) if gg == g)) for g in FIN}}


def score():
    verify(); res = {'baseline_F': {}, 'E1': {}}
    for s, p in BASELINE.items(): res['baseline_F'][s] = metrics(load_preds(p))
    for s in (42, 43, 44): res['E1'][s] = metrics(load_preds(HERE / f'runs/E1_{s}/folds/{FOLD}/predictions.jsonl'))
    keys = [k for k, v in res['E1'][42].items() if isinstance(v, (int, float)) and k != 'n']
    def ms(xs):
        m = sum(xs) / len(xs); return round(m, 4), round(math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)), 4)
    res['summary'] = {k: {'F_mean_sd': ms([res['baseline_F'][s][k] for s in (42, 43, 44)]), 'E1_mean_sd': ms([res['E1'][s][k] for s in (42, 43, 44)]),
                          'delta_mean': round(ms([res['E1'][s][k] for s in (42, 43, 44)])[0] - ms([res['baseline_F'][s][k] for s in (42, 43, 44)])[0], 4),
                          'per_seed_delta': {s: round(res['E1'][s][k] - res['baseline_F'][s][k], 4) for s in (42, 43, 44)}} for k in keys}
    agg = lambda grp: {g: dict(sum((Counter(res[grp][s]['confusion'][g]) for s in (42, 43, 44)), Counter())) for g in FIN}
    res['confusion_sum_3seeds'] = {'F': agg('baseline_F'), 'E1': agg('E1')}
    (HERE / 'results/exp1_vs_F.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n'); print(json.dumps(res['summary'], ensure_ascii=False, indent=1))


if __name__ == '__main__':
    a = sys.argv[1:]
    {'tokens': lambda: tokens(), 'train': lambda: train(int(a[1])), 'score': lambda: score()}[a[0]]()
