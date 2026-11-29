"""[탐색 실험] 평가 18개 영상의 12/16/24프레임 추출 (원본 MP4는 읽기만).

- 경기 구간: 기존 8프레임 실험과 같은 구간(multimodal-smoke frame_manifest 의 window, 라벨 미사용 규칙 + 기록된 수동 수정)
- 프레임 시점: 구간 안 np.linspace(start, end-1, N).round() — 첫 프레임(서브 직전 장면)과 마지막 프레임(포인트 종료 직후)을 항상 포함
- 해상도·색·크기: 기존과 동일(긴 변 640px, 32 배수, INTER_AREA, PNG 무손실)
- 가변 규칙(실험 후보): 구간 길이 ≤5초 8, ≤10초 12, ≤20초 16, 그 외 24
정답 라벨은 사용하지 않는다. 8프레임은 기존 PNG를 그대로 쓴다(재추출하지 않음).
출력: frames/N{12,16,24}/<clip>/*.png, results/frame_manifest_variable.json
"""
from __future__ import annotations
import hashlib, json, os
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
SMOKE = PROJECT / 'experiments/multimodal-smoke-20261122-1160ee81'
FM = SMOKE / 'results/frame_manifest.json'
COUNTS = (12, 16, 24)
MAX_SIDE = 640


def rule_count(seconds: float) -> int:
    if seconds <= 5:
        return 8
    if seconds <= 10:
        return 12
    if seconds <= 20:
        return 16
    return 24


def main():
    base = json.loads(FM.read_text())
    out = {'settings': {'counts': (8,) + COUNTS, 'rule': '≤5s:8, ≤10s:12, ≤20s:16, >20s:24 (window seconds)',
                        'window_source': str(FM), 'sampling': 'np.linspace(start, end-1, N).round()', 'max_side': MAX_SIDE,
                        'labels_used': False, 'note': '8프레임은 기존 smoke 실험 PNG 재사용'},
           'clips': {}}
    for cid, c in base['clips'].items():
        if not cid.startswith('M'):
            continue
        start, end = c['window']; fps = c['source_fps']; secs = (end - start) / fps
        entry = {'video_path': c['video_path'], 'source_fps': fps, 'source_frames': c['source_frames'], 'window': [start, end],
                 'window_seconds': round(secs, 3), 'rule_count': rule_count(secs),
                 'by_count': {'8': c['frames']}}
        cap = cv2.VideoCapture(c['video_path'])
        try:
            for n in COUNTS:
                d = ROOT / 'frames' / f'N{n}' / cid; d.mkdir(parents=True, exist_ok=True)
                files = []
                for k, i in enumerate(np.linspace(start, end - 1, n).round().astype(int).tolist()):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError(f'{cid} frame {i}')
                    h, w = frame.shape[:2]; s = MAX_SIDE / max(w, h)
                    size = tuple(max(32, round(a * s / 32) * 32) for a in (w, h))
                    small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                    fp = d / f'f{k:02d}_{i:05d}.png'; cv2.imwrite(str(fp), small)
                    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                    files.append({'file': os.path.relpath(fp, SMOKE), 'source_index': i, 'time_seconds': round(i / fps, 3),
                                  'png_sha256': hashlib.sha256(fp.read_bytes()).hexdigest(),
                                  'rgb_sha256': hashlib.sha256(rgb.tobytes()).hexdigest()})
                entry['by_count'][str(n)] = files
        finally:
            cap.release()
        out['clips'][cid] = entry
        print(cid, f'{secs:.2f}s rule N={entry["rule_count"]}', flush=True)
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results/frame_manifest_variable.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    main()
