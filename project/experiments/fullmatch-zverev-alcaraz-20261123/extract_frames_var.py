"""확정 포인트의 모델 입력 프레임 추출 (원본 MP4 읽기만, 라벨·점수판 미사용). 규칙은 실행 전 고정.

입력: results/points_final.json 의 status == 'confirmed' 포인트 (경기 구간 [a, e), 종료 후 구간 [e, pe))
모델 입력(경기 구간만):
 - uniform8 : 기존 방식 그대로 np.linspace(a, e-1, 8) — 비교 기준
 - variable : 경기 길이 T(초)에 따라 N = ≤5:8, ≤10:12, ≤20:16, ≤25:24, >25:32
              T ≤ 5초: 균등(짧은 포인트는 전체가 서브~종료)
              T > 5초: 시작 H=min(2.5, T/4)초에 N/4장(서브 순간), 끝 H초에 N/4장(마지막 타구·종료), 가운데에 N/2장(랠리)
              첫 프레임(a)과 마지막 프레임(e-1)은 항상 포함
점수판 교차 검증 전용(모델에 넣지 않음):
 - post : 종료 후 구간에서 0.5초 간격 원본 해상도 점수판 영역 (scoreboard.crop) → frames/post/<pid>/*.png
해상도·색·저장: 기존과 동일(긴 변 640px, 32 배수, INTER_AREA, PNG 무손실, SHA-256 기록)
출력: frames/{uniform8,variable}/<pid>/*.png, results/frame_manifest.json
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / 'experiments/multimodal-varframes-scoreboard-20261122'))
import scoreboard as sb  # noqa: E402
MAX_SIDE = 640


def var_count(T):
    return 8 if T <= 5 else 12 if T <= 10 else 16 if T <= 20 else 24 if T <= 25 else 32


def var_indices(a, e, fps):
    T = (e - a) / fps; n = var_count(T)
    if T <= 5:
        return np.linspace(a, e - 1, n).round().astype(int).tolist(), {'T': T, 'N': n, 'layout': 'uniform'}
    H = int(min(2.5, T / 4) * fps); q = n // 4
    head = np.linspace(a, a + H, q, endpoint=False)
    tail = np.linspace(e - 1 - H, e - 1, q + 1)[1:]
    mid = np.linspace(a + H, e - 1 - H, n - 2 * q + 2)[1:-1]
    idx = sorted(set(np.concatenate([head, mid, tail]).round().astype(int).tolist()))
    assert idx[0] == a and idx[-1] == e - 1 and len(idx) == n, (a, e, n, len(idx))
    return idx, {'T': T, 'N': n, 'layout': f'head {q} in {H / fps:.2f}s / mid {n - 2 * q} / tail {q} in {H / fps:.2f}s'}


def save(cap, i, path, fps):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f'decode {i}')
    h, w = frame.shape[:2]; s = MAX_SIDE / max(w, h)
    size = tuple(max(32, round(x * s / 32) * 32) for x in (w, h))
    small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA); cv2.imwrite(str(path), small)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    return {'file': str(path), 'source_index': int(i), 'time_seconds': round(i / fps, 3),
            'png_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'rgb_sha256': hashlib.sha256(rgb.tobytes()).hexdigest()}, frame


def main():
    out_p = ROOT / 'results/frame_manifest.json'
    if out_p.exists():
        raise FileExistsError('기존 결과 보존')
    pts = [p for p in json.loads((ROOT / 'results/points_final.json').read_text())['points'] if p['status'] == 'confirmed']
    man = {'settings': {'module_doc': __doc__, 'labels_used': False, 'scoreboard_used_for_selection': False}, 'points': {}}
    caps = {}
    for p in pts:
        pid = p['point_id']; cap = caps.setdefault(p['video_path'], cv2.VideoCapture(p['video_path'])); fps = p['source_fps']
        a, e = p['window']; pe = p['post'][1]
        ent = {'video_path': p['video_path'], 'source_fps': fps, 'source_frames': p['source_frames'], 'window': [a, e],
               'play_seconds': round((e - a) / fps, 2), 'post': [e, pe], 'post_seconds': round((pe - e) / fps, 2)}
        for kind, idx in (('uniform8', np.linspace(a, e - 1, 8).round().astype(int).tolist()), ('variable', None)):
            info = None
            if idx is None:
                idx, info = var_indices(a, e, fps)
            d = ROOT / 'frames' / kind / pid; d.mkdir(parents=True, exist_ok=True)
            ent[kind] = [save(cap, i, d / f'f{k:02d}_{i:05d}.png', fps)[0] for k, i in enumerate(idx)]
            if info:
                ent['variable_rule'] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in info.items()}
        d = ROOT / 'frames' / 'post' / pid; d.mkdir(parents=True, exist_ok=True); post = []
        for i in range(e, pe, 15):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read()
            fp = d / f'sb_{i:05d}.png'; cv2.imwrite(str(fp), cv2.cvtColor(sb.crop(f), cv2.COLOR_RGB2BGR))
            post.append({'file': str(fp), 'source_index': i, 'time_seconds': round(i / fps, 3)})
        ent['post_scoreboard_crops'] = post
        man['points'][pid] = ent
        print(pid, ent['play_seconds'], 's', ent['variable_rule'], 'post', len(post), flush=True)
    out_p.write_text(json.dumps(man, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    main()
