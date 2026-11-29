"""E0(클립 끝 − A 절반 중앙값 오프셋) 중심 Dense 의 창 간격 비교(영상 디코딩 없음). 오프셋은 A 절반 전체에서, 평가는 B 절반 전체.
간격 step = 2·3·4 원본 프레임(≈0.08·0.12·0.16초@25fps). 출력: results/e0_spacing.json"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import common as C  # noqa: E402
cases, _ = C.load(); half = lambda m: 'A' if int(hashlib.md5(m.encode()).hexdigest(), 16) % 2 == 0 else 'B'
A = [c for c in cases if half(c['match_id']) == 'A']; B = [c for c in cases if half(c['match_id']) == 'B']
off = float(np.median([c['T'] - c['bounce'] for c in A]))
TOL = (0.08, 0.15, 0.25); res = {'offset_fit_on_A_s': round(off, 3), 'n_A': len(A), 'n_B': len(B), 'eval_B': {}}
def cap(R, fn):
    d = np.array([min(abs(x - c['bounce']) for x in fn(c)) for c in R]); return {f'within_{t}s': f'{int((d <= t).sum())}/{len(d)} ({(d <= t).mean():.1%})' for t in TOL}
for name, fn in [('uniform', lambda c: c['uniform']), ('endfocus', lambda c: c['endfocus'])] + \
                [(f'E0_dense_step{s}', (lambda s: lambda c: C.dense(c['n_src'], c['fps'], min(max(0.0, c['T'] - off), c['T'] - 1 / c['fps']), s))(s)) for s in (2, 3, 4)] + \
                [(f'oracle_dense_step{s}', (lambda s: lambda c: C.dense(c['n_src'], c['fps'], c['bounce'], s))(s)) for s in (2, 3, 4)]:
    res['eval_B'][name] = {'all': cap(B, fn), **{b: cap([c for c in B if C.bucket(c['shot_count']) == b], fn) for b in ('1-2', '3-4', '5+')}}
e = np.array([abs((c['T'] - off) - c['bounce']) for c in B]); res['E0_estimate_err_B'] = {'median_s': round(float(np.median(e)), 3), 'p75_s': round(float(np.quantile(e, .75)), 3), 'within_0.3s': f'{(e <= .3).mean():.1%}'}
(C.ROOT / 'results/e0_spacing.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
print('offset', res['offset_fit_on_A_s'], 'nB', len(B), res['E0_estimate_err_B'])
for k, v in res['eval_B'].items(): print(f"{k:20s}", v['all'], '| 5+ ±0.08', v['5+']['within_0.08s'], '| 1-2 ±0.08', v['1-2']['within_0.08s'])
