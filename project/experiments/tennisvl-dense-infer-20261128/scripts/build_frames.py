"""검증 340 Dense 프레임 생성(CPU). 설정은 학습 데이터에서 이미 확정한 값만 사용(검증으로 조정 금지):
  E0 중심 = 클립 끝 − 1.2초 (학습 경기 절반 A 의 '클립 끝 − 바운스' 중앙값, ../tennisvl-bounce-sampling-20261128/results/e0_spacing.json)
  간격 step = 4 원본 프레임, 맥락 N//4 (첫 프레임 포함), 장 수 N = r1 과 동일(var_count16, 최대 16) — bounce-sampling/scripts/common.py 의 dense() 재사용
Oracle(진단 전용): 중심 = 정답 주석의 마지막 바운스 시각. 학습 분석과 같은 신뢰 조건(바운스 주석 있음, 마지막 타구 뒤 2.5초 이내, 클립 안, 랠리 규칙=점수 전이)을 만족하는 검증 클립만.
저장 형식·해상도: r1 과 동일(extract_frames_var.save, 긴 변 640). 출력: e0/data/frame_manifest.json, oracle/data/frame_manifest.json, results/frames_build.json"""
import hashlib, json, re, sys
from multiprocessing import Pool
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent; R1 = EXP / 'tennisvl-qlora-20261128'; BS = EXP / 'tennisvl-bounce-sampling-20261128'
sys.path.insert(0, str(BS / 'scripts')); import common as C  # noqa: E402
sys.path.insert(0, str(EXP / 'tennisvl-decomposed-20261128/scripts')); import decompose as D  # noqa: E402
sys.path.insert(0, str(EXP / 'fullmatch-zverev-alcaraz-20261123'))
E0 = json.loads((BS / 'results/e0_spacing.json').read_text()); OFFSET = E0['offset_fit_on_A_s']; STEP = 4
assert abs(OFFSET - 1.2) < 1e-9
r1m = json.loads((R1 / 'data/frame_manifest.json').read_text())['clips']
val = [json.loads(l) for l in open(R1 / 'data/val.jsonl')]
sp = json.loads((R1 / 'data/split.json').read_text()); VA = set(sp['val_matches']); bym = {}; raw = {}
for l in open(D.INT / 'meta/rallies_train.jsonl'):
    r = json.loads(l)
    if r['match_id'] in VA: bym.setdefault(r['match_id'], {})[r['turn']] = r; raw[Path(r['video']).stem] = r
def oracle_center(v):
    c = v['clip_id']; r = raw[c]; m = r['meta']; fps = r1m[c]['source_fps']; T = r1m[c]['source_frames'] / fps
    t0 = int(re.findall(r'_(\d+)_(\d+)$', c)[0][0]) / fps; last = m['rally'][-1]; lh = last['hit_timestamp_second'] - t0
    try: b = float(last.get('bounce_timestamp_second')) - t0
    except (TypeError, ValueError): return None, 'no_bounce_annotation'
    if b <= lh: return None, 'bounce_before_last_hit'
    if b - lh > 2.5: return None, 'bounce_>2.5s_after_last_hit'
    if not (0 <= b < T): return None, 'bounce_outside_clip'
    nx = bym[v['match_id']].get(r['turn'] + 1); w, _ = D.score_winner(m, nx['meta']) if nx else (None, None)
    Cr = None if w is None else ('server' if w == m['score_state']['server'] else 'returner')
    A = D.rule_winner(D.intermediate(m))
    if not (Cr and A == Cr): return None, 'label_A≠C_or_C_undecided'
    return b, 'kept'
def work(a):
    variant, c, center = a
    import cv2, extract_frames_var as xf
    m = r1m[c]; n, fps = m['source_frames'], m['source_fps']
    ts = C.dense(n, fps, min(max(0.0, center), n / fps - 1 / fps), STEP); idx = sorted({min(n - 1, int(round(t * fps))) for t in ts})
    assert len(idx) == len(m['frames']), (c, len(idx), len(m['frames']))
    d = ROOT / variant / 'data/frames' / c; d.mkdir(parents=True, exist_ok=True); cap = cv2.VideoCapture(str(R1 / 'data/clips' / f'{c}.mp4'))
    frames = [xf.save(cap, i, d / f'f{k:02d}_{i:05d}.png', fps)[0] for k, i in enumerate(idx)]
    return variant, c, {'frames': frames, 'source_frames': n, 'source_fps': fps, 'video_sha256': m.get('video_sha256'), 'center_s': round(center, 3)}
if __name__ == '__main__':
    for v in ('e0', 'oracle'):
        if (ROOT / v / 'data/frame_manifest.json').exists(): raise FileExistsError('기존 결과 보존')
    jobs = []; why = {}
    for v in val:
        c = v['clip_id']; T = r1m[c]['source_frames'] / r1m[c]['source_fps']; jobs.append(('e0', c, T - OFFSET))
        b, w = oracle_center(v); why[w] = why.get(w, 0) + 1
        if b is not None: jobs.append(('oracle', c, b))
    man = {'e0': {}, 'oracle': {}}
    with Pool(3) as p:
        for variant, c, m in p.imap_unordered(work, jobs, chunksize=4): man[variant][c] = m
    for v in ('e0', 'oracle'):
        (ROOT / v / 'data/frame_manifest.json').write_text(json.dumps({'rule': __doc__, 'variant': v, 'offset_s': OFFSET, 'step_frames': STEP, 'clips': man[v]}, ensure_ascii=False))
    info = {'e0_clips': len(man['e0']), 'oracle_clips': len(man['oracle']), 'oracle_selection': why, 'offset_s': OFFSET, 'step_frames': STEP,
            'frame_counts_equal_r1': all(len(man[v][c]['frames']) == len(r1m[c]['frames']) for v in man for c in man[v]), 'max_frames': max(len(m['frames']) for v in man for m in man[v].values()),
            'manifest_sha256': {v: hashlib.sha256((ROOT / v / 'data/frame_manifest.json').read_bytes()).hexdigest() for v in man}}
    (ROOT / 'results/frames_build.json').write_text(json.dumps(info, ensure_ascii=False, indent=1)); print(json.dumps(info, ensure_ascii=False, indent=1))
