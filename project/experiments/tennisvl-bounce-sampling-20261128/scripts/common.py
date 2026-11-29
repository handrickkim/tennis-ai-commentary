"""공통: 신뢰 가능한 마지막 바운스 사례 선정 + 세 추출 방식의 프레임 시각(초) 계산. 원본·기존 manifest 는 읽기만 함.
※ Oracle 진단: 바운스 시각은 정답 주석(bounce_timestamp_second)에서 얻음 — 실제 추론에서는 쓸 수 없음."""
import json, re
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent
R1 = EXP / 'tennisvl-qlora-20261128'; EF = EXP / 'tennisvl-endfocus-20261128'; INT = EXP / 'tennisvl-integration-20261127'; DEC = EXP / 'tennisvl-decomposed-20261128'

def var_count16(T): return min(8 if T <= 5 else 12 if T <= 10 else 16, 16)

def load():
    r1m = json.loads((R1 / 'data/frame_manifest.json').read_text())['clips']; efm = json.loads((EF / 'data/frame_manifest.json').read_text())['clips']
    rows = [json.loads(l) for l in open(R1 / 'data/train.jsonl')]; ids = {r['clip_id'] for r in rows}
    O = {json.loads(l)['clip_id']: json.loads(l) for l in open(DEC / 'results/intermediate_train.jsonl')}
    raw = {}
    for l in open(INT / 'meta/rallies_train.jsonl'):
        j = json.loads(l); c = Path(j['video']).stem
        if c in ids: raw[c] = j['meta']
    cases, why = [], {}
    for r in rows:
        c = r['clip_id']; m = raw[c]; fps = r1m[c]['source_fps']; n = r1m[c]['source_frames']; T = n / fps
        t0 = int(re.findall(r'_(\d+)_(\d+)$', c)[0][0]) / fps; last = m['rally'][-1]; lh = last['hit_timestamp_second'] - t0
        try: b = float(last.get('bounce_timestamp_second')) - t0
        except (TypeError, ValueError): b = None
        o = O[c]
        reason = ('no_bounce_annotation' if b is None else 'bounce_before_last_hit' if b <= lh else 'bounce_>2.5s_after_last_hit' if b - lh > 2.5
                  else 'bounce_outside_clip' if not (0 <= b < T) else 'label_A≠C_or_C_undecided' if not (o['C_score'] and o['A_rule'] == o['C_score']) else None)
        why[reason or 'kept'] = why.get(reason or 'kept', 0) + 1
        if reason: continue
        cases.append({'clip_id': c, 'match_id': r['match_id'], 'fps': fps, 'n_src': n, 'T': T, 'last_hit': lh, 'bounce': b, 'shot_count': r['target']['shot_count'],
                      'subtype': o['it_outcome_subtype'], 'uniform': times(r1m[c]), 'endfocus': times(efm[c])})
    return cases, why

def times(m):
    out = []
    for f in m['frames']:
        if isinstance(f, dict) and 'time_seconds' in f: out.append(float(f['time_seconds']))
        else: out.append(int(re.findall(r'_(\d{5})\.', f['file'] if isinstance(f, dict) else str(f))[0]) / m['source_fps'])
    return out

def dense(n_src, fps, center_s, step_frames=2):
    """바운스(또는 추정 바운스) 중심 Dense: 장 수 N = r1 과 같음(최대 16).
    맥락 N_c = N//4 (16→4, 12→3, 8→2): 첫 프레임 + 창 시작 전 구간 균등(서브·랠리 맥락).
    집중 N_d = N − N_c : 중심 프레임 포함, step_frames(=2프레임≈0.08초@25fps) 간격, 중심 앞 ⌊N_d/2⌋장·뒤 나머지. 클립 경계에서는 창을 안쪽으로 밀어 넣음."""
    T = n_src / fps; N = var_count16(T); nc = N // 4; nd = N - nc
    cf = int(round(center_s * fps)); before = nd // 2
    start = cf - before * step_frames; end = start + (nd - 1) * step_frames
    if end > n_src - 1: start -= end - (n_src - 1); end = n_src - 1
    if start < 0: end -= start; start = 0
    d = list(range(start, end + 1, step_frames))[:nd]
    ctx = [0] + ([int(x) for x in np.linspace(0, max(0, start - 1), nc + 1)[1:-1]] if nc > 1 else []) if start > 0 else []
    idx = sorted(set(ctx + d))
    k = 1
    while len(idx) < N and start - k * step_frames > 0: idx = sorted(set(idx + [start - k * step_frames])); k += 1   # 겹침으로 모자라면 창 앞쪽으로 채움
    return [i / fps for i in idx][:N]

def bucket(n): return '1-2' if n <= 2 else '3-4' if n <= 4 else '5+'
