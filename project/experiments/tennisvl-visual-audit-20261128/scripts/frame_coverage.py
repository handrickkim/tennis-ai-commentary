"""모델이 보는 샘플 프레임(r1 균등 / End-focused)에 결정 순간(마지막 타구 시각·마지막 바운스 시각)이 들어오는지 — 원본 주석 시각 기준(CPU).
대상: 이번 30포인트 + r1 학습 3,113 전체(참고). 허용 오차: ±1/12.5초(=2프레임@25fps) 와 ±0.25초. 출력: analysis/frame_coverage.json"""
import json, re, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent; R1 = EXP / 'tennisvl-qlora-20261128'; EF = EXP / 'tennisvl-endfocus-20261128'; INT = EXP / 'tennisvl-integration-20261127'
r1m = json.loads((R1 / 'data/frame_manifest.json').read_text())['clips']; efm = json.loads((EF / 'data/frame_manifest.json').read_text())['clips']
ids = [json.loads(l)['clip_id'] for l in open(R1 / 'data/train.jsonl')]; idset = set(ids)
sel = {p['clip_id'] for p in json.loads((ROOT / 'results/selection.json').read_text())['points']}
raw = {}
for l in open(INT / 'meta/rallies_train.jsonl'):
    j = json.loads(l); c = Path(j['video']).stem
    if c in idset: raw[c] = j['meta']
def times(m):
    fps = m['source_fps']; out = []
    for f in m['frames']:
        if isinstance(f, dict) and 'time_seconds' in f: out.append(f['time_seconds'])
        else:
            s = f['file'] if isinstance(f, dict) else str(f); k = re.findall(r'_(\d{5})\.', s); out.append(int(k[0]) / fps)
    return out
def num(x):
    try: return float(x)
    except (TypeError, ValueError): return None
def cov(scope):
    res = {}
    for name, man in (('r1_uniform', r1m), ('endfocus', efm)):
        hit = {('hit', 0.08): 0, ('hit', 0.25): 0, ('bounce', 0.08): 0, ('bounce', 0.25): 0}; nb = 0; gaps = []
        for c in scope:
            m = raw[c]; fps = r1m[c]['source_fps']; t0 = int(re.findall(r'_(\d+)_(\d+)$', c)[0][0]) / fps; T = times(man[c])
            lh = m['rally'][-1]['hit_timestamp_second'] - t0; b = num(m['rally'][-1].get('bounce_timestamp_second'))
            gaps.append(st.median([b2 - a2 for a2, b2 in zip(T, T[1:])]) if len(T) > 1 else None)
            for tol in (0.08, 0.25):
                hit[('hit', tol)] += any(abs(t - lh) <= tol for t in T)
                if b is not None: hit[('bounce', tol)] += any(abs(t - (b - t0)) <= tol for t in T)
            nb += b is not None
        n = len(scope)
        res[name] = {'n': n, 'last_hit_within_0.08s': f"{hit[('hit', .08)]}/{n}", 'last_hit_within_0.25s': f"{hit[('hit', .25)]}/{n}",
                     'last_bounce_annotated': nb, 'last_bounce_within_0.08s': f"{hit[('bounce', .08)]}/{nb}", 'last_bounce_within_0.25s': f"{hit[('bounce', .25)]}/{nb}",
                     'median_frame_spacing_s': round(st.median(g for g in gaps if g), 3)}
    return res
out = {'audit30': cov([c for c in ids if c in sel]), 'r1_train_3113': cov(ids),
       'note': '마지막 바운스 = 마지막 타구의 bounce_timestamp_second(실수의 경우 아웃/네트 지점, 위너는 상대 코트 착지). 주석이 없으면 분모에서 제외.'}
(ROOT / 'analysis/frame_coverage.json').write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False, indent=1))
