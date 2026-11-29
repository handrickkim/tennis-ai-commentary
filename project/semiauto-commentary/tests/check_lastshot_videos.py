"""/lastshot 재생용 MP4 24개 변환·검증(브라우저 대신 OpenCV(FFmpeg) 로 디코딩).
검사: 변환 성공, H.264 + moov 앞(faststart), 프레임 수 = AVI = 양식 범위, 프레임 k 타임스탬프 = k/30초,
      MP4 프레임 k 가 원본 세트 영상 프레임 (first_frame + k) 와 가장 비슷한지(k−1, k+1 보다) — 프레임 번호 매핑 확인.
사용: python -I -B tests/check_lastshot_videos.py   (결과: artifacts/lastshot_video_check.json)
"""
import json, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from server import DEFAULT_LASTSHOT_DIR, DEFAULT_LASTSHOT_STATE, DEFAULT_FFMPEG
from lastshot_store import LastshotStore

SETS = {'set_01': ROOT.parent / 'full-match-videos/zverev-alcaraz/즈베알카1SET.mp4', 'set_02': ROOT.parent / 'full-match-videos/zverev-alcaraz/즈베알카2SET.mp4'}


def boxes(path):
    out = []; b = path.read_bytes(); i = 0
    while i + 8 <= len(b):
        n = int.from_bytes(b[i:i + 4], 'big'); out.append(b[i + 4:i + 8].decode('latin1'))
        if n < 8: break
        i += n
    return out


def gray(f):
    return cv2.cvtColor(cv2.resize(f, (656, 369), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)[40:, :]   # 위쪽 번호 표시 영역 제외


def main():
    st = LastshotStore(DEFAULT_LASTSHOT_DIR, DEFAULT_LASTSHOT_STATE, DEFAULT_FFMPEG, labels_path=Path('/nonexistent/labels.csv'))
    results = []
    for pid in st.order:
        p = st.points[pid]; mp4 = st.mp4_path(pid); bx = boxes(mp4)
        cap = cv2.VideoCapture(str(mp4)); frames = []; pts = []
        while True:
            ok, f = cap.read()
            if not ok: break
            pts.append(cap.get(cv2.CAP_PROP_POS_MSEC)); frames.append(gray(f))
        fourcc = int(cv2.VideoCapture(str(mp4)).get(cv2.CAP_PROP_FOURCC)).to_bytes(4, 'little').decode('latin1')
        src = cv2.VideoCapture(str(SETS[p['set_id']])); src.set(cv2.CAP_PROP_POS_FRAMES, p['first_frame'] - 1)
        orig = []
        for _ in range(p['frame_count'] + 2):
            ok, f = src.read(); orig.append(gray(f) if ok else None)
        # orig[j] = 원본 프레임 first_frame - 1 + j
        best_ok = 0; checked = 0
        for k in range(len(frames)):
            cands = {d: orig[k + 1 + d] for d in (-1, 0, 1) if orig[k + 1 + d] is not None}
            err = {d: float(np.abs(frames[k] - g).mean()) for d, g in cands.items()}
            # 정지 장면(인접 프레임이 거의 같음)은 판별 불가라 제외
            if len(err) == 3 and min(abs(err[-1] - err[0]), abs(err[1] - err[0])) > 0.05:
                checked += 1; best_ok += min(err, key=err.get) == 0
        pts_ok = all(abs(t - k * 1000 / 30) < 1.0 for k, t in enumerate(pts))
        r = {'point_id': pid, 'mp4_bytes': mp4.stat().st_size, 'codec': fourcc, 'moov_before_mdat': bx.index('moov') < bx.index('mdat'),
             'frames_mp4': len(frames), 'frames_expected': p['frame_count'], 'pts_k_over_30': pts_ok,
             'mapping_checked_frames': checked, 'mapping_best_is_same_frame': best_ok}
        r['ok'] = (r['frames_mp4'] == r['frames_expected'] and r['moov_before_mdat'] and fourcc.lower() in ('avc1', 'h264') and pts_ok
                   and checked > 0 and best_ok == checked)
        results.append(r); print(r, flush=True)
    summary = {'points': len(results), 'all_ok': all(r['ok'] for r in results), 'mapping_frames_checked': sum(r['mapping_checked_frames'] for r in results),
               'mapping_frames_correct': sum(r['mapping_best_is_same_frame'] for r in results), 'tool': 'OpenCV(FFmpeg) decode — 실제 브라우저 재생 검사가 아님'}
    (ROOT / 'artifacts/lastshot_video_check.json').write_text(json.dumps({'summary': summary, 'results': results}, ensure_ascii=False, indent=1))
    print(summary); return summary['all_ok']


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
