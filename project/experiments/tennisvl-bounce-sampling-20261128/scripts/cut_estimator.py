"""정답 주석 없이 바운스 후보 시각을 추정하는 최소 영상 방법(OpenCV·numpy 만): 
  E0 '클립 끝 기준'   : 추정 = 클립 끝 − 상수
  E1 '장면 전환 기준' : 0.08초 간격 HSV 히스토그램 상관이 0.5 미만이면 화면 전환(중계 카메라 컷). 클립 2초 이후 첫 전환이 있으면 추정 = 전환 − 상수, 없으면 E0.
상수(오프셋)는 학습 경기의 절반(A, match_id 해시 짝수)에서 중앙값으로만 정하고, 나머지 절반(B)에서 평가 — 같은 데이터로 맞추고 평가하지 않음.
표본: A·B 각 250클립(seed 42), CPU 2코어(taskset 18-19)·nice 15. 출력: results/cut_estimator.json"""
import hashlib, json, sys, time
from pathlib import Path
import cv2, numpy as np
cv2.setNumThreads(1)
sys.path.insert(0, str(Path(__file__).resolve().parent)); import common as C  # noqa: E402
cases, _ = C.load()
half = lambda m: 'A' if int(hashlib.md5(m.encode()).hexdigest(), 16) % 2 == 0 else 'B'
rng = np.random.default_rng(42); S = {}
for h in 'AB':
    pool = [c for c in cases if half(c['match_id']) == h]; S[h] = [pool[i] for i in rng.choice(len(pool), 250, replace=False)]
def cuts(c, step_s=0.08, thr=0.5):
    cap = cv2.VideoCapture(str(C.R1 / 'data/clips' / f"{c['clip_id']}.mp4")); fps = c['fps']; step = max(1, int(round(step_s * fps))); prev = None; out = []; i = 0
    while True:
        ok = cap.grab()
        if not ok: break
        if i % step == 0:
            ok, f = cap.retrieve()
            if not ok: break
            hsv = cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2HSV); hst = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]); cv2.normalize(hst, hst)
            if prev is not None and cv2.compareHist(prev, hst, cv2.HISTCMP_CORREL) < thr: out.append(i / fps)
            prev = hst
        i += 1
    return out
t0 = time.time()
for h in 'AB':
    for c in S[h]: c['cuts'] = cuts(c)
dt = time.time() - t0
first_cut = lambda c: next((x for x in c['cuts'] if x > 2.0), None)
A = S['A']
off_end = float(np.median([c['T'] - c['bounce'] for c in A]))
withcut = [c for c in A if first_cut(c)]; off_cut = float(np.median([first_cut(c) - c['bounce'] for c in withcut]))
def est(c, kind):
    if kind == 'E0': return c['T'] - off_end
    fc = first_cut(c); return (fc - off_cut) if fc else c['T'] - off_end
TOL = (0.08, 0.15, 0.25)
def evaluate(R):
    out = {'n': len(R), 'with_cut_after_2s': sum(bool(first_cut(c)) for c in R)}
    for kind in ('E0', 'E1'):
        e = []; cap = {t: 0 for t in TOL}; capu = {t: 0 for t in TOL}
        for c in R:
            ce = min(max(0.0, est(c, kind)), c['T'] - 1 / c['fps']); e.append(abs(ce - c['bounce']))
            fr = C.dense(c['n_src'], c['fps'], ce); d = min(abs(x - c['bounce']) for x in fr)
            for t in TOL: cap[t] += d <= t
        e = np.array(e)
        out[kind] = {'estimate_abs_err_median_s': round(float(np.median(e)), 3), 'estimate_abs_err_p75_s': round(float(np.quantile(e, .75)), 3),
                     'estimate_within_0.3s': f'{int((e <= .3).sum())}/{len(e)}', **{f'dense_capture_within_{t}s': f'{cap[t]}/{len(R)} ({cap[t] / len(R):.1%})' for t in TOL}}
    for m in ('uniform', 'endfocus'):
        d = [min(abs(x - c['bounce']) for x in c[m]) for c in R]; out[m] = {f'capture_within_{t}s': f'{sum(x <= t for x in d)}/{len(R)} ({np.mean([x <= t for x in d]):.1%})' for t in TOL}
    by = {}
    for b in ('1-2', '3-4', '5+'):
        Rb = [c for c in R if C.bucket(c['shot_count']) == b]
        by[b] = {'n': len(Rb), **{k: f"{sum(min(abs(x - c['bounce']) for x in C.dense(c['n_src'], c['fps'], min(max(0.0, est(c, k)), c['T'] - 1 / c['fps']))) <= .08 for c in Rb)}/{len(Rb)}" for k in ('E0', 'E1')},
                 'uniform': f"{sum(min(abs(x - c['bounce']) for x in c['uniform']) <= .08 for c in Rb)}/{len(Rb)}"}
    out['by_bucket_within_0.08s'] = by
    return out
res = {'note': 'E0·E1 은 정답 주석 없이 영상(클립 길이·장면 전환)만 사용. 오프셋만 A 절반에서 추정. 성능은 B 절반.', 'decode_seconds': round(dt, 1),
       'offsets_fit_on_A': {'clip_end_minus_bounce_median_s': round(off_end, 3), 'first_cut_minus_bounce_median_s': round(off_cut, 3), 'A_with_cut': len(withcut)},
       'eval_B': evaluate(S['B']), 'fit_A(참고)': evaluate(S['A'])}
(C.ROOT / 'results/cut_estimator.json').write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False, indent=1))
