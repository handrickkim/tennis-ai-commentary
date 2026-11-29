"""ZA 에서 '본 적 없는 값' 위험 점검: 값 하나를 템플릿에서 빼고(leave-one-value-out) 그 값의 ZA 표본이 TH 안에서 다른 값으로 받아들여지는지.
결과가 0 이 아니면 그 값 쌍은 판독 불가가 아니라 오인식될 수 있다는 뜻(게임 7·타이브레이크 9+ 위험의 ZA 대리 지표)."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import build_templates_v3 as b, sbz3
L = {v: b.labelled(v) for v in b.SETS}; T = sbz3.load_templates(); out = {}
for kind in ('game', 'point'):
    S = L['1SET'][kind] + L['2SET'][kind]; reps, labs = T[kind]; th = T['TH'][kind]; out[kind] = {}
    for val in sorted(set(map(str, labs))):
        keep = labs != val; X = np.array([x for v, x in S if v == val])
        d = (X[:, None, :] != reps[keep][None]).mean(2); j = d.argmin(1); dm = d.min(1)
        acc = dm < th
        out[kind][val] = {'n': int(len(X)), 'accepted_as_other': int(acc.sum()), 'min_dist': round(float(dm.min()), 4),
                          'as': dict(zip(*np.unique(labs[keep][j[acc]], return_counts=True))) if acc.any() else {}}
        out[kind][val]['as'] = {str(k): int(v) for k, v in out[kind][val]['as'].items()}
(HERE / 'results/unseen_value_check_v3.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
print(json.dumps(out, ensure_ascii=False))
