"""학습 입력 프레임 추출 (원본 MP4는 읽기만 한다).

1) probe_videos.probe 로 장면 전환(cut)·검은 화면 측정
2) 각 구간의 '코트 화면 점수'(중앙 하단부에서 가장 넓은 단일 색상 영역 비율, 5프레임 중앙값)
3) 경기 구간 = 검은 화면(>50%)·0.5초 미만 구간을 뺀 나머지 중 (코트 점수 × 길이) 최대 구간
   - 2등 점수가 1등의 80% 이상이면 auto_flag=near_tie (사람 확인 필요)
   - 사람 확인 후 바꾼 구간은 MANUAL_OVERRIDES 에 이유와 함께 기록
4) 경기 구간에서 균등 간격 8프레임 → 긴 변 640px(32 배수) RGB PNG 로 저장 + SHA-256
정답 이벤트·해설·파일명(후보 종료 유형)은 전혀 사용하지 않는다. 같은 규칙을 학습/평가 모든 영상에 적용한다.
출력: frames/<clip_id>/fNN_<source_index>.png, frames/contact_sheets/*.jpg, results/frame_manifest.json
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from probe_videos import probe, DATASET, BLACK_LUMA, CUT_DIST  # noqa: E402

FRAME_COUNT = 8
MAX_SIDE = 640
MIN_SEGMENT_SECONDS = 0.5
NEAR_TIE = 0.8
# 사람이 접촉 시트를 보고 정한 경기 구간 수정 (clip_id: (start, end, 이유)). 라벨은 보지 않고 화면 종류만 판단.
MANUAL_OVERRIDES: dict[str, tuple[int, int, str]] = {
    'ADD_06': (0, 71, '자동 선택(71-131)은 선수 클로즈업 화면. 0-71 이 코트 전체 화면(0-13 프레임에 재생 버튼 오버레이 있음)'),
    'ADD_25': (12, 405, '0-11 프레임은 방송 전환 와이프 그래픽(점진적 전환이라 cut 검출 안 됨). 12 이후 코트 전체 화면'),
}


def court_score(frame):
    s = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)[27:81, 16:144]
    ok = (hsv[..., 1] > 50) & (hsv[..., 2] > 70)
    h = (hsv[..., 0] // 6)[ok]
    if h.size == 0:
        return 0.0
    c = np.bincount(h, minlength=30)
    top = int(np.argmax(c))
    return float(c[top] + c[(top - 1) % 30] + c[(top + 1) % 30]) / hsv[..., 0].size


def read_frame(cap, index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f'frame {index} decode failed')
    return frame


def choose_window(cap, info):
    fps = info['fps']; cands = []
    for s in info['segments']:
        if s['black_fraction'] > 0.5 or (s['end'] - s['start']) < MIN_SEGMENT_SECONDS * fps:
            s['excluded'] = 'black' if s['black_fraction'] > 0.5 else 'short'
            continue
        idx = np.linspace(s['start'], s['end'] - 1, min(5, s['end'] - s['start'])).round().astype(int)
        s['court_score'] = round(float(np.median([court_score(read_frame(cap, i)) for i in idx])), 3)
        s['selection_score'] = round(s['court_score'] * s['seconds'], 3)
        cands.append(s)
    cands.sort(key=lambda s: s['selection_score'], reverse=True)
    best = cands[0]
    flag = 'near_tie' if len(cands) > 1 and cands[1]['selection_score'] >= NEAR_TIE * best['selection_score'] else None
    return best['start'], best['end'], flag


def main():
    rows = [json.loads(l) for l in DATASET.read_text().splitlines() if l.strip()]
    out_dir = ROOT / 'frames'; sheets = out_dir / 'contact_sheets'
    sheets.mkdir(parents=True, exist_ok=True)
    manifest = {'settings': {'frame_count': FRAME_COUNT, 'max_side': MAX_SIDE, 'size_multiple': 32, 'color': 'RGB PNG (lossless)',
                             'resize': 'cv2.INTER_AREA', 'black_luma_lt': BLACK_LUMA, 'cut_bhattacharyya_gt': CUT_DIST,
                             'min_segment_seconds': MIN_SEGMENT_SECONDS, 'near_tie_ratio': NEAR_TIE,
                             'window_rule': 'argmax(court_score*seconds) over non-black segments >= 0.5s',
                             'sampling': 'np.linspace(start, end-1, 8).round() inside the play window',
                             'labels_used': False, 'filename_used': False},
                'manual_overrides': {k: {'start': a, 'end': b, 'reason': r} for k, (a, b, r) in MANUAL_OVERRIDES.items()},
                'clips': {}}
    tiles_all = []
    for r in rows:
        cid = r['clip_id']; path = r['video_path']
        info = probe(path)
        cap = cv2.VideoCapture(path)
        try:
            start, end, flag = choose_window(cap, info)
            auto = (start, end)
            if cid in MANUAL_OVERRIDES:
                start, end, _ = MANUAL_OVERRIDES[cid]
            indices = np.linspace(start, end - 1, FRAME_COUNT).round().astype(int).tolist()
            clip_dir = out_dir / cid; clip_dir.mkdir(exist_ok=True)
            files, tiles = [], []
            for k, i in enumerate(indices):
                frame = read_frame(cap, i)
                h, w = frame.shape[:2]; scale = MAX_SIDE / max(w, h)
                size = tuple(max(32, round(a * scale / 32) * 32) for a in (w, h))
                small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                fp = clip_dir / f'f{k:02d}_{i:05d}.png'
                cv2.imwrite(str(fp), small)
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                files.append({'file': str(fp.relative_to(ROOT)), 'source_index': i, 'time_seconds': round(i / info['fps'], 3),
                              'png_sha256': hashlib.sha256(fp.read_bytes()).hexdigest(),
                              'rgb_sha256': hashlib.sha256(rgb.tobytes()).hexdigest()})
                t = cv2.resize(small, (240, 135)); cv2.putText(t, f'{i}', (4, 16), 0, 0.5, (0, 0, 255), 1)
                tiles.append(t)
        finally:
            cap.release()
        label = np.full((135, 160, 3), 255, np.uint8)
        cv2.putText(label, cid, (6, 40), 0, 0.6, (0, 0, 0), 2)
        cv2.putText(label, f'{start}-{end}/{info["frames_decoded"]}', (6, 75), 0, 0.45, (0, 0, 0), 1)
        if flag or cid in MANUAL_OVERRIDES:
            cv2.putText(label, flag or 'override', (6, 105), 0, 0.45, (0, 0, 255), 1)
        tiles_all.append(np.hstack([label] + tiles))
        manifest['clips'][cid] = {'video_path': path, 'source_fps': info['fps'], 'source_frames': info['frames_decoded'],
                                  'source_size': [info['width'], info['height']], 'frame_size': list(size),
                                  'black_frames': info['black_frames'], 'cuts': info['cuts'], 'segments': info['segments'],
                                  'auto_window': list(auto), 'auto_flag': flag, 'window': [start, end],
                                  'window_seconds': [round(start / info['fps'], 3), round(end / info['fps'], 3)],
                                  'manual_override': cid in MANUAL_OVERRIDES, 'frames': files}
        print(cid, f'window {start}-{end} of {info["frames_decoded"]}', flag or '', 'override' if cid in MANUAL_OVERRIDES else '',
              indices, flush=True)
    for k in range(0, len(tiles_all), 12):
        cv2.imwrite(str(sheets / f'sheet_{k // 12:02d}.jpg'), np.vstack(tiles_all[k:k + 12]), [cv2.IMWRITE_JPEG_QUALITY, 80])
    (ROOT / 'results/frame_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    main()
