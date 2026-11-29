"""v3 템플릿·임계값 — ZA 1·2세트만 사용(AF 미사용).

1) 값 이전: scan/(v2 판독) 와 scan_v3/(v3 판독) 는 같은 시각 표본이다. v2 템플릿(사람이 값 부여) 거리 < 0.06(v2 묶음 기준)인
   칸만 그 값을 v3 글자에 붙인다 → 새 수작업 없음.
2) 묶음: 값별로 해밍거리 < 0.06 선착 묶음, 표본 ≥ 10 묶음의 다수결 모양 = 템플릿(v2 와 같은 규칙).
3) 임계값(칸 종류별): 세트 교차 — 한 세트 표본으로 만든 템플릿에 다른 세트 표본을 대어
   정상 = 최근접 템플릿 값이 맞음, 오인식 = 최근접 템플릿 값이 틀림(또는 그 값의 템플릿이 없음).
   TH = 오인식 최근접 거리의 최솟값 × 0.9 (ZA 교차에서 오인식 0건이 되는 값에 10% 여유). 오인식이 없으면 정상 거리 최댓값 × 1.1.
   최종 템플릿은 두 세트 합쳐 같은 규칙으로 만든다.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sbz  # noqa: E402

SETS = ('1SET', '2SET')
OLD_T = sbz.load_templates()


def labelled(v):
    old, new = np.load(HERE / f'scan/ZA_{v}.npz'), np.load(HERE / f'scan_v3/ZA_{v}.npz')
    assert np.allclose(old['t'], new['t'])
    out = {'game': [], 'point': []}
    for i in range(len(old['t'])):
        if not (old['present'][i] and new['present'][i]): continue
        for k in range(4):
            kind = 'game' if k % 2 == 0 else 'point'
            go, gn = old['glyph'][i, k], new['glyph'][i, k]
            if not (go[-1] and gn[-1]): continue
            reps, lab = OLD_T[kind]; d = np.mean(reps != go[:-1][None], 1); j = int(np.argmin(d))
            if d[j] < 0.06: out[kind].append((str(lab[j]), gn[:-1].astype(bool)))
    return out


def cluster(samples, th=0.06, minn=10):
    reps, labs, cnts = [], [], []
    for val in sorted({s[0] for s in samples}):
        X = np.array([s[1] for s in samples if s[0] == val]); lead, mem = [], []
        for x in X:
            if lead:
                d = np.mean(np.array(lead) != x[None], 1); j = int(np.argmin(d))
                if d[j] < th: mem[j].append(x); continue
            lead.append(x); mem.append([x])
        for m in mem:
            if len(m) >= minn: reps.append(np.mean(m, 0) > 0.5); labs.append(val); cnts.append(len(m))
    return np.array(reps), np.array(labs), cnts


def cross(tr, te):
    reps, labs, _ = cluster(tr); ok, bad = [], []
    for val, x in te:
        d = np.mean(reps != x[None], 1); j = int(np.argmin(d))
        (ok if labs[j] == val else bad).append((float(d[j]), val, str(labs[j])))
    return ok, bad


def main():
    L = {v: labelled(v) for v in SETS}; meta = {'source': 'ZA 1·2세트(scan_v3, 값은 v2 판독에서 이전). AF 미사용', 'TH': {}, 'cross': {}}
    arrs = {}
    for kind in ('game', 'point'):
        ok, bad = [], []
        for a, b in ((0, 1), (1, 0)):
            o, bd = cross(L[SETS[a]][kind], L[SETS[b]][kind]); ok += o; bad += bd
        okd = np.array([x[0] for x in ok]); badd = np.array([x[0] for x in bad])
        th = float(badd.min() * 0.9) if len(badd) else float(okd.max() * 1.1)
        meta['TH'][kind] = round(th, 4)
        meta['cross'][kind] = {'n_correct': len(ok), 'n_misread_nearest': len(bad),
                               'correct_dist_pct': {p: round(float(np.percentile(okd, p)), 4) for p in (50, 90, 99, 99.9, 100)},
                               'misread_min_dist': None if not len(badd) else round(float(badd.min()), 4),
                               'misread_examples': sorted(bad)[:10],
                               'correct_accepted_at_TH': round(float(np.mean(okd < th)), 4), 'misread_accepted_at_TH': int(np.sum(badd < th)),
                               'v2_TH_0.08': {'correct_accepted': round(float(np.mean(okd < 0.08)), 4), 'misread_accepted': int(np.sum(badd < 0.08))}}
        reps, labs, cnts = cluster(L[SETS[0]][kind] + L[SETS[1]][kind])
        arrs[kind] = reps; arrs[kind + '_label'] = labs
        meta[kind] = [{'label': str(l), 'count': c} for l, c in zip(labs, cnts)]
        meta[kind + '_values'] = sorted(set(map(str, labs)))
    np.savez_compressed(HERE / 'templates_v3.npz', **arrs)
    (HERE / 'templates_v3.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps({k: meta[k] for k in ('TH', 'cross', 'game_values', 'point_values')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
