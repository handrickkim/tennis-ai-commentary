"""세 방식 비교(Oracle 진단) + 추정 오차 모의(바운스 위치를 σ초 가우시안 오차로 추정했다고 가정한 Dense). 출력: results/oracle_capture.json, results/per_clip.csv"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import common as C  # noqa: E402
cases, why = C.load(); rng = np.random.default_rng(42)
TOL = (0.08, 0.15, 0.25); METHODS = ['uniform', 'endfocus', 'dense_oracle', 'dense_jitter0.15', 'dense_jitter0.3', 'dense_jitter0.5']
rows = []
for c in cases:
    fr = {'uniform': c['uniform'], 'endfocus': c['endfocus'], 'dense_oracle': C.dense(c['n_src'], c['fps'], c['bounce'])}
    for s in (0.15, 0.3, 0.5): fr[f'dense_jitter{s}'] = C.dense(c['n_src'], c['fps'], min(max(0.0, c['bounce'] + rng.normal(0, s)), c['T'] - 1 / c['fps']))
    r = {'clip_id': c['clip_id'], 'bucket': C.bucket(c['shot_count']), 'shot_count': c['shot_count'], 'subtype': c['subtype'], 'T': round(c['T'], 2), 'bounce_s': round(c['bounce'], 3)}
    for k, t in fr.items():
        assert len(t) <= 16 and len(t) == len(c['uniform']) or k != 'dense_oracle', (k, len(t), len(c['uniform']))
        r[f'{k}_n'] = len(t); r[f'{k}_err'] = round(min(abs(x - c['bounce']) for x in t), 4)
        r[f'{k}_frames_in_±0.5s'] = sum(abs(x - c['bounce']) <= 0.5 for x in t)
    rows.append(r)
def summ(R):
    out = {'n': len(R)}
    for m in METHODS:
        e = np.array([r[f'{m}_err'] for r in R])
        out[m] = {**{f'within_{t}s': f'{int((e <= t).sum())}/{len(e)} ({(e <= t).mean():.1%})' for t in TOL}, 'median_err_s': round(float(np.median(e)), 3),
                  'p90_err_s': round(float(np.quantile(e, .9)), 3), 'mean_frames_within_±0.5s': round(float(np.mean([r[f'{m}_frames_in_±0.5s'] for r in R])), 2)}
    return out
res = {'ORACLE_NOTE': '바운스 시각 = 정답 주석. 실제 추론에서는 사용할 수 없는 진단용 상한. dense_jitter* = 바운스 추정 오차 σ초를 가정한 모의.',
       'case_selection': why, 'frame_count_check': {'all_same_N_as_uniform': all(r['dense_oracle_n'] == r['uniform_n'] == r['endfocus_n'] for r in rows), 'max_frames': max(r['uniform_n'] for r in rows)},
       'all': summ(rows), 'by_bucket': {b: summ([r for r in rows if r['bucket'] == b]) for b in ('1-2', '3-4', '5+')},
       'by_N': {n: summ([r for r in rows if r['uniform_n'] == n]) for n in (8, 12, 16)}}
(C.ROOT / 'results/oracle_capture.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
with open(C.ROOT / 'results/per_clip.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(json.dumps({k: res[k] for k in ('case_selection', 'frame_count_check', 'all')}, ensure_ascii=False, indent=1))
for b, v in res['by_bucket'].items(): print(b, v['n'], {m: v[m]['within_0.08s'] for m in METHODS})
