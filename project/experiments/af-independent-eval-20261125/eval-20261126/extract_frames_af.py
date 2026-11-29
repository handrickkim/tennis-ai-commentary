"""AF 독립 평가 — variable16 모델 입력 프레임 추출 (CPU, 원본 MP4 읽기만, 정답 라벨·메모 읽지 않음).

ZA 와 같은 규칙(mm-retrain-prep prepare_v3 = fullmatch extract_frames_var.var_indices + var_count16, xf.save):
  경기 구간 [a, e) 만 · 길이 T 에 따라 8/12/16장 · 앞 H초 N/4 · 끝 H초 N/4 · 가운데 · 긴 변 640(32 배수) · INTER_AREA · PNG
  모델 메타데이터(VideoMetadata): source_index / source_fps → 재생 시각
세트별 디코딩
  S2·S3 (고정 30fps): ZA 와 같은 코드(xf.save = 프레임 번호 seek). a = round(start×30), e = round(end×30)
  S1 (가변 프레임률): 프레임 번호 seek 가 다른 프레임을 주므로 순차 디코딩 + 프레임 재생 시각(PTS)으로 선택.
      a = PTS ≥ start 인 첫 프레임, e = PTS ≥ end 인 첫 프레임, var_indices 의 fps = 구간 실제 프레임률((e−a)/(end−start))
      메타데이터는 재생 시각이 맞도록 30fps 가상 번호(round(PTS×30), source_fps 30)로 기록
검증(--verify-za): ZA 포인트 3개를 (1) seek 경로 (2) 순차 경로로 다시 뽑아 기존 ZA variable16 RGB 해시와 비교
입력: labels/freeze-*.json 의 eval_point_ids, 고정된 segments 사본 + 기준 구간(시각만)
출력: frames/<pid>/*.png, frame_manifest_af.json
"""
from __future__ import annotations
import hashlib, json, sys, tempfile
from pathlib import Path
import cv2

HERE = Path(__file__).resolve().parent
AF = HERE.parent
PROJECT = AF.parents[1]
EXP = PROJECT / 'experiments'
sys.path.insert(0, str(EXP / 'fullmatch-zverev-alcaraz-20261123'))
sys.path.insert(0, str(PROJECT / 'semiauto-commentary'))
import extract_frames_var as xf  # noqa: E402
from af_label_store import AFLabelStore  # noqa: E402

FREEZE = AF / 'labels/freeze-20261126-052014.json'
MAX_FRAMES = 16


def var_count16(T):   # prepare_v3.var_count16 그대로
    return min(8 if T <= 5 else 12 if T <= 10 else 16 if T <= 20 else 24 if T <= 25 else 32, MAX_FRAMES)


xf.var_count = var_count16


def sha(b): return hashlib.sha256(b).hexdigest()


def save_frame(frame, path):
    """xf.save 의 크기 변환·저장 부분과 동일(디코딩만 호출자가 함)."""
    h, w = frame.shape[:2]; s = xf.MAX_SIDE / max(w, h)
    size = tuple(max(32, round(x * s / 32) * 32) for x in (w, h))
    small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA); cv2.imwrite(str(path), small)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    return {'file': str(path), 'png_sha256': sha(Path(path).read_bytes()), 'rgb_sha256': sha(rgb.tobytes())}


def pts_table(path):
    cap = cv2.VideoCapture(str(path)); t = []
    while cap.grab():
        t.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
    return t


def sequential_grab(path, want):
    """want: 순차 프레임 번호 집합 → {번호: BGR}"""
    cap = cv2.VideoCapture(str(path)); out = {}; i = 0; last = max(want)
    while i <= last and cap.grab():
        if i in want:
            ok, f = cap.retrieve()
            if not ok: raise RuntimeError(f'decode {i}')
            out[i] = f
        i += 1
    if set(out) != set(want): raise RuntimeError('missing frames')
    return out


def points():
    fr = json.loads(FREEZE.read_text())
    seg = AF / fr['segments_af_json']['path']; base = AF / fr['base_points']['path']
    assert sha(seg.read_bytes()) == fr['segments_af_json']['sha256'] and sha(base.read_bytes()) == fr['base_points']['sha256']
    with tempfile.TemporaryDirectory() as t:   # 라벨 CSV 는 읽지 않음(존재하지 않는 임시 경로)
        st = AFLabelStore(AF, labels_path=Path(t) / 'none.csv', state_dir=Path(t), segments_path=seg, points_file=base)
        pts = {p: dict(st.points[p]) for p in fr['eval_point_ids']}
    return fr, pts


def main():
    out_p = HERE / 'frame_manifest_af.json'
    if out_p.exists(): raise FileExistsError('기존 결과 보존')
    fr, pts = points()
    vm = json.loads((AF / 'results/videos_manifest.json').read_text())
    man = {'settings': {'doc': __doc__, 'freeze': str(FREEZE), 'labels_used': False, 'max_frames': MAX_FRAMES, 'max_side': xf.MAX_SIDE}, 'clips': {}}
    for s in ('S1', 'S2', 'S3'):
        ids = [p for p in fr['eval_point_ids'] if pts[p]['set_key'] == s]
        path = vm[s]['path']; cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS); nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        plan = {}
        if s == 'S1':
            T = pts_table(path); dur_total = T[-1]
            for p in ids:
                st, en = pts[p]['start_seconds'], pts[p]['end_seconds']
                a = next(i for i, x in enumerate(T) if x >= st - 1e-6); e = next(i for i, x in enumerate(T) if x >= en - 1e-6)
                idx, info = xf.var_indices(a, e, (e - a) / (en - st))
                plan[p] = (idx, info, {i: round(T[i] * 30) for i in idx})
            frames = sequential_grab(path, {i for v in plan.values() for i in v[0]})
            meta_fps, meta_frames = 30.0, round(dur_total * 30)
        else:
            assert abs(fps - 30) < 1e-6
            for p in ids:
                a, e = round(pts[p]['start_seconds'] * 30), round(pts[p]['end_seconds'] * 30)
                idx, info = xf.var_indices(a, e, fps); plan[p] = (idx, info, {i: i for i in idx})
            meta_fps, meta_frames = fps, nfr
        for p in ids:
            idx, info, vidx = plan[p]; d = HERE / 'frames' / p; d.mkdir(parents=True, exist_ok=True); fl = []
            for k, i in enumerate(idx):
                fp = d / f'f{k:02d}_{vidx[i]:05d}.png'
                if s == 'S1':
                    rec = save_frame(frames[i], fp)
                else:
                    rec, _ = xf.save(cap, i, fp, fps); rec = {k2: rec[k2] for k2 in ('file', 'png_sha256', 'rgb_sha256')}
                fl.append({**rec, 'source_index': vidx[i], 'decode_index': i, 'time_seconds': round(vidx[i] / 30, 3)})
            man['clips'][p] = {'set_key': s, 'video': vm[s]['filename'], 'start_seconds': pts[p]['start_seconds'], 'end_seconds': pts[p]['end_seconds'],
                               'duration_seconds': round(pts[p]['end_seconds'] - pts[p]['start_seconds'], 3),
                               'decode': 'sequential+PTS' if s == 'S1' else 'seek (ZA 동일)', 'frames': fl,
                               'source_frames': meta_frames, 'source_fps': meta_fps,
                               'rule': {k2: (round(v, 2) if isinstance(v, float) else v) for k2, v in info.items()}}
        print(s, len(ids), 'points', flush=True)
    out_p.write_text(json.dumps(man, ensure_ascii=False, indent=1) + '\n')
    print('frames', sum(len(c['frames']) for c in man['clips'].values()), 'manifest sha', sha(out_p.read_bytes()))


def verify_za():
    """기존 ZA variable16 프레임을 두 경로로 다시 뽑아 RGB 해시 비교(임시 폴더, 결과만 기록)."""
    man = json.loads((EXP / 'mm-retrain-prep-20261124/results/frame_manifest_variable16.json').read_text())['clips']
    view = {json.loads(l)['clip_id']: json.loads(l) for l in (EXP / 'mm-retrain-prep-20261124/data/mm_events_v3_view.jsonl').read_text().splitlines() if l.strip()}
    res = []
    with tempfile.TemporaryDirectory() as t:
        for cid in ('ZA_S1_P03', 'ZA_S2_P10', 'ZA_S2_P40'):
            r = view[cid]; a, e = r['window']; old = [f['rgb_sha256'] for f in man[cid]['frames']]
            idx, _ = xf.var_indices(a, e, r['source_fps'])
            cap = cv2.VideoCapture(r['video_path'])
            seek = [xf.save(cap, i, Path(t) / f's{k}.png', r['source_fps'])[0]['rgb_sha256'] for k, i in enumerate(idx)]
            fr = sequential_grab(r['video_path'], set(idx))
            seq = [save_frame(fr[i], Path(t) / f'q{k}.png')['rgb_sha256'] for k, i in enumerate(idx)]
            res.append({'clip': cid, 'n': len(old), 'indices_equal': idx == [f['source_index'] for f in man[cid]['frames']],
                        'seek_equal': seek == old, 'sequential_equal': seq == old})
            print(res[-1], flush=True)
    (HERE / 'za_reextract_check.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    verify_za() if sys.argv[1:] == ['--verify-za'] else main()
