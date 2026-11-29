"""추가 영상 28개를 실제 로컬 HTTP(/video/ADD_xx)로 열어 OpenCV/FFmpeg로 디코딩·탐색하고, 원본 파일 디코딩과 프레임이 같은지 확인한다.
미디어 전송·디코딩 검사이며 브라우저 화면 렌더링 검사는 아니다. 기본으로 아무 파일도 쓰지 않는다(--out 지정 시에만 저장).
사용법: python -I -B tests/check_additional_streams.py http://127.0.0.1:<port> [--out result.json]"""
from pathlib import Path
import hashlib, json, sys, time
import cv2
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from additional_store import build_registry
from server import DEFAULT_ADDITIONAL_VIDEOS

base = sys.argv[1]
out = Path(sys.argv[sys.argv.index('--out') + 1]) if '--out' in sys.argv else None
registry, _ = build_registry(DEFAULT_ADDITIONAL_VIDEOS)
cv2.setNumThreads(2)
records, began = [], time.perf_counter()
for meta in registry:
    cid = meta['clip_id']
    network = cv2.VideoCapture(f'{base}/video/{cid}', cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    local = cv2.VideoCapture(meta['video_path'], cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        assert network.isOpened() and local.isOpened(), cid
        n = int(network.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = network.get(cv2.CAP_PROP_FPS)
        assert n > 0 and fps > 0 and n == int(local.get(cv2.CAP_PROP_FRAME_COUNT)), cid
        fourcc = int(network.get(cv2.CAP_PROP_FOURCC))
        codec = ''.join(chr((fourcc >> (8 * i)) & 255) for i in range(4))
        frames = []
        for index in [0, 1, n // 2, max(0, n - 3)]:
            assert network.set(cv2.CAP_PROP_POS_FRAMES, index) and local.set(cv2.CAP_PROP_POS_FRAMES, index), (cid, index)
            ok, frame = network.read()
            ok2, expected = local.read()
            assert ok and ok2, (cid, index)
            h = hashlib.sha256(frame.tobytes()).hexdigest()
            assert h == hashlib.sha256(expected.tobytes()).hexdigest(), (cid, index, 'HTTP/local decode mismatch')
            frames.append({'frame_index': index, 'shape': list(frame.shape), 'sha256': h})
        records.append({'clip_id': cid, 'file': meta['source_filename'], 'frame_count': n, 'fps': fps, 'codec': codec, 'frames': frames})
        print(cid, meta['source_filename'], n, fps, codec, 'HTTP/local frames matched', flush=True)
    finally:
        network.release()
        local.release()
result = {'success': len(records) == len(registry) == 28, 'clips_tested': len(records), 'seconds': round(time.perf_counter() - began, 1),
          'browser_native_playback_tested': False, 'records': records}
if out:
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
print(f"ALL {len(records)} additional HTTP video streams decoded (seek 4 positions) and matched local original frames." if result['success'] else 'FAILED')
sys.exit(0 if result['success'] else 1)
