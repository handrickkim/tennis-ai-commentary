"""시간 정보 보존 Linear Probe — 기존 linear-probe-20261127 의 추출 방식·분류기(probe.py 함수)를 수정 없이 재사용.

  extract : (GPU, 추론만) Qwen3-VL-4B 기본 모델 visual+merger(동결) → 클립별 '시간 패치별 토큰 평균' [T, 2560] 저장 → patch_means.npz
            기존 features.npz 에는 평균 벡터만 있어 재추출 필요(같은 manifest·같은 전처리)
  probe   : (CPU) 표현 time4 = 시간 패치들을 순서대로 4개 구간(np.array_split)으로 묶어 각 평균 → 4×2560 연결
            (T=4/6/8 → 구간당 패치 1·[2,2,1,1]·2 개. 프레임 수·길이·라벨·경기 ID 는 입력에 넣지 않음)
            기준선: 기존 all_mean·tail_mean(기존 features.npz 재사용), 길이만, 다수, F42·F43·F44
            분류기·λ 선택·평가 = 기존 probe.py 그대로(표준화 + L2 다항 로지스틱, balanced, 학습 74 층화 5-fold). ZA 2세트 50 1회 평가. AF 미사용
"""
from __future__ import annotations
import hashlib, json, math, sys, time
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; EXP = HERE.parent; OLD = EXP / 'linear-probe-20261127'
sys.path.insert(0, str(OLD)); sys.path.insert(0, str(EXP / 'mm-retrain-prep-20261124'))
import probe as P  # noqa: E402  (기존 분류기·평가 함수, 수정 없음)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
K = 4


def extract():
    import torch, train_v3 as tv
    out = HERE / 'patch_means.npz'
    if out.exists(): raise FileExistsError(out)
    c3 = tv.c3; man = json.loads(Path(tv.CFG['frame_manifests']['variable16']).read_text())['clips']
    ids = [json.loads(l)['clip_id'] for l in P.VIEW.read_text().splitlines() if l.strip()]
    proc = c3.ft.load_processor(); model = c3.ft.load_base(training=False); model.eval(); vm = model.model; sm = vm.visual.spatial_merge_size
    torch.cuda.reset_peak_memory_stats(0); t0 = time.time(); arr = {}
    for cid in ids:
        b, info = c3.encode(proc, man[cid]); thw = b['video_grid_thw']
        with torch.inference_mode():
            tok = vm.get_video_features(b['pixel_values_videos'].to(0), thw.to(0)).pooler_output[0].float().cpu()
        T, H, W = thw[0].tolist(); per = (H // sm) * (W // sm); assert tok.shape[0] == T * per
        arr[cid] = tok.reshape(T, per, -1).mean(1).numpy()                     # [T, 2560]
    np.savez_compressed(out, **arr)
    (HERE / 'patch_means_meta.json').write_text(json.dumps({'seconds': round(time.time() - t0, 1), 'peak_reserved_gib': round(torch.cuda.max_memory_reserved(0) / 2 ** 30, 3),
        'peak_allocated_gib': round(torch.cuda.max_memory_allocated(0) / 2 ** 30, 3), 'T_counts': dict(Counter(int(v.shape[0]) for v in arr.values())), 'D': 2560}, indent=1) + '\n')
    # 일관성: 시간 패치 평균의 평균 = 기존 all_mean (같은 추출이면 거의 같아야 함)
    old = np.load(OLD / 'features.npz'); oid = list(old['ids']); diff = max(float(np.abs(arr[c].mean(0) - old['all_mean'][oid.index(c)]).max()) for c in ids)
    print('saved', sha(out), 'max |mean(patch_means) - old all_mean| =', diff)


def time_bins(pm):
    return np.concatenate([g.mean(0) for g in np.array_split(pm, K, axis=0)])


def run_probe():
    V = [json.loads(l) for l in P.VIEW.read_text().splitlines() if l.strip()]; Vd = {v['clip_id']: v for v in V}
    old = np.load(OLD / 'features.npz'); ids = list(old['ids']); pm = np.load(HERE / 'patch_means.npz')
    X_time = np.stack([time_bins(pm[c]) for c in ids])
    tr = [i for i, c in enumerate(ids) if Vd[c]['session_id'] != 'za_set2_eval']; te = [i for i, c in enumerate(ids) if Vd[c]['session_id'] == 'za_set2_eval']
    L = {c: P.labels(Vd[c]) for c in ids}
    dur = np.array([[math.log((Vd[c]['window'][1] - Vd[c]['window'][0]) / Vd[c]['source_fps'])] for c in ids])
    CLS = {'role': ['server_won', 'receiver_won'], 'finish6': P.FIN, 'phase': ['serve_end', 'rally_end']}
    res = {'settings': __doc__, 'inputs_sha256': {'patch_means.npz': sha(HERE / 'patch_means.npz'), 'old_features.npz': sha(OLD / 'features.npz'), 'old_probe.py': sha(OLD / 'probe.py')},
           'time4_dim': int(X_time.shape[1]), 'results': {}}
    for t, classes in CLS.items():
        ytr = [L[ids[i]][t] for i in tr]; yte = [L[ids[i]][t] for i in te]; R = {}
        maj = Counter(ytr).most_common(1)[0][0]; R['majority'] = P.evaluate(yte, [maj] * len(yte), classes)
        for name, X in (('length_only', dur), ('old_all_mean', old['all_mean']), ('old_tail_mean', old['tail_mean']), ('time4_new', X_time)):
            lam, cv = P.select_and_fit(X[tr], ytr, classes); a, b = P.standardize(X[tr], X[te]); m = P.fit(a, ytr, classes, lam)
            R[name] = {**P.evaluate(yte, P.predict(m, b, classes), classes), 'lambda': lam, 'train_cv_macro_f1': round(cv[lam], 4)}
        for s, fp in P.F_PRED.items():
            Pp = {json.loads(l)['clip_id']: json.loads(l)['pred'] for l in fp.read_text().splitlines() if json.loads(l)['system'] == 'lora'}
            conv = lambda p: {'role': 'server_won' if p.get('point_winner') is not None and p.get('point_winner') == p.get('server') else 'receiver_won',
                              'finish6': p.get('finish_type'), 'phase': 'serve_end' if p.get('finish_type') in P.SE else 'rally_end'}[t]
            R[f'F{s}'] = P.evaluate(yte, [conv(Pp[ids[i]]) for i in te], classes)
        res['results'][t] = R
    (HERE / 'results').mkdir(exist_ok=True); (HERE / 'results/temporal_probe_results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n')
    for t in CLS:
        print('==', t)
        for k, v in res['results'][t].items(): print(f'  {k:14s} acc {v["acc"]:.2f} F1 {v["macro_f1"]:.3f}', '' if 'lambda' not in v else f'λ {v["lambda"]} cv {v["train_cv_macro_f1"]}', v['recall'])


if __name__ == '__main__':
    {'extract': extract, 'probe': run_probe}[sys.argv[1]]()
