"""MediaPipe Pose(Full·Heavy) vs YOLO Pose 비교 — 개발용, 별도 가상환경($TENNIS_WORKSPACE/pose-env), 기본 CPU.

입력(세 모델 동일 프레임): TennisVL 검증(val, 개발용) 클립 원본 MP4(1280×720)에서 타구 순간 프레임을 읽기 전용 디코드.
  클립마다 서브 타구·랠리 중간 타구·마지막 타구 시각(원시 주석 hit_timestamp)의 프레임. 공식 평가(test)·AF 는 사용하지 않음.
  tennisvl-qlora-20261128 의 파일은 읽기만 한다.
모델:
  mediapipe_full / mediapipe_heavy : PoseLandmarker(.task, float16), num_poses=1, 화면 위/아래 절반 크롭(±10% 겹침)에 각각 실행
                                     (MediaPipe 는 단일 인물·근거리 전제 → 두 선수를 따로 보기 위한 최소 처리. 전체 프레임 모드는 --mp-full-frame)
  yolo                             : ultralytics YOLO11m-pose, 전체 프레임, conf 0.25
  null                             : 구조 확인용(모델 없음)
선수 배정(휴리스틱): 위쪽 = 중심 y 0.15H–0.55H 중 가장 큰 bbox, 아래쪽 = 0.45H 이상 중 가장 큰 bbox(볼키즈·심판 오배정 가능 → 오버레이로 확인)
출력(runs/<tag>/): joints.csv(관절별 x·y·신뢰도), angles.csv(팔꿈치 검출 여부·관절 각도), summary.json, overlay/*.jpg(3모델 나란히), env.json"""
from __future__ import annotations
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import argparse, csv, json, math, platform, subprocess, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TVL = HERE.parent / 'tennisvl-qlora-20261128'
INT = HERE.parent / 'tennisvl-integration-20261127'
COCO = ['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 'l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow', 'l_wrist', 'r_wrist',
        'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ankle', 'r_ankle']
J = {n: i for i, n in enumerate(COCO)}
MP33_TO_COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
CONF_OK = 0.5   # 관절 '검출 성공' 기준(모델 간 신뢰도 척도가 달라 같은 기준을 쓰되 해석 주의)
ANGLES = {'elbow_L': ('l_shoulder', 'l_elbow', 'l_wrist'), 'elbow_R': ('r_shoulder', 'r_elbow', 'r_wrist'),
          'shoulder_L': ('l_hip', 'l_shoulder', 'l_elbow'), 'shoulder_R': ('r_hip', 'r_shoulder', 'r_elbow'),
          'knee_L': ('l_hip', 'l_knee', 'l_ankle'), 'knee_R': ('r_hip', 'r_knee', 'r_ankle')}


# ---------------- 입력 ----------------
def select_frames(n_clips, seed=0):
    import random
    rows = [json.loads(l) for l in open(TVL / 'data/val.jsonl')]
    rows = [r for r in rows if (TVL / 'data/clips' / f"{r['clip_id']}.mp4").exists() and r['target']['shot_count'] >= 3]
    random.Random(seed).shuffle(rows); seen, pick = set(), []
    for r in rows:   # 경기당 1개(편중 방지)
        if r['match_id'] not in seen and len(pick) < n_clips: pick.append(r); seen.add(r['match_id'])
    raw = {}
    for l in open(INT / 'meta/rallies_train.jsonl'):
        x = json.loads(l); raw[Path(x['video']).stem] = x['meta']
    items = []
    for r in pick:
        meta = raw[r['clip_id']]; a = int(r['clip_id'].rsplit('_', 2)[1]); hits = meta['rally']
        for tag, sh in (('serve', hits[0]), ('mid', hits[len(hits) // 2]), ('last', hits[-1])):
            items.append({'clip_id': r['clip_id'], 'match_id': r['match_id'], 'moment': tag, 'hit_t': sh['hit_timestamp_second'], 'start_frame': a,
                          'hitter_pos': ('위쪽' if sh['hitter_pos_xy'] and sh['hitter_pos_xy'][1] < 0 else '아래쪽'),
                          'video': str(TVL / 'data/clips' / f"{r['clip_id']}.mp4")})
    return items


def decode(it):
    import cv2
    cap = cv2.VideoCapture(it['video']); fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    k = max(0, min(n - 1, round(it['hit_t'] * fps) - it['start_frame'])); cap.set(cv2.CAP_PROP_POS_FRAMES, k); ok, fr = cap.read()
    it['frame_in_clip'] = k; it['fps'] = fps
    return fr if ok else None


# ---------------- 백엔드 ----------------
class NullBackend:
    name = 'null'
    def __call__(self, bgr): return []


class YoloBackend:
    def __init__(self, weights, device):
        from ultralytics import YOLO
        self.m = YOLO(str(weights)); self.device = device; self.name = 'yolo11m_pose'

    def __call__(self, bgr):
        r = self.m.predict(bgr, device=self.device, verbose=False, conf=0.25)[0]
        if r.keypoints is None or r.boxes is None: return []
        kxy = r.keypoints.xy.cpu().numpy(); kc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else None
        boxes = r.boxes.xyxy.cpu().numpy(); bconf = r.boxes.conf.cpu().numpy()
        return [{'bbox': boxes[j].tolist(), 'score': float(bconf[j]),
                 'kp': [[float(kxy[j][q][0]), float(kxy[j][q][1]), float(kc[j][q]) if kc is not None else 1.0] for q in range(17)]} for j in range(len(boxes))]


class MediaPipeBackend:
    def __init__(self, model_path, variant, full_frame=False):
        import mediapipe as mp
        from mediapipe.tasks.python import vision, BaseOptions
        self.mp = mp; self.full = full_frame; self.name = f'mediapipe_{variant}'
        opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_path), delegate=BaseOptions.Delegate.CPU),
                                            running_mode=vision.RunningMode.IMAGE, num_poses=2 if full_frame else 1,
                                            min_pose_detection_confidence=0.3, min_pose_presence_confidence=0.3, min_tracking_confidence=0.3)
        self.lm = vision.PoseLandmarker.create_from_options(opts)

    def _run(self, bgr, y0=0):
        import cv2, numpy as np
        h, w = bgr.shape[:2]
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        out = []
        for pose in self.lm.detect(img).pose_landmarks:
            kp = [[pose[q].x * w, pose[q].y * h + y0, float(pose[q].visibility if pose[q].visibility is not None else 0.0)] for q in MP33_TO_COCO]
            xs = [p[0] for p in kp]; ys = [p[1] for p in kp]
            out.append({'bbox': [min(xs), min(ys), max(xs), max(ys)], 'score': sum(p[2] for p in kp) / 17, 'kp': kp})
        return out

    def __call__(self, bgr):
        if self.full: return self._run(bgr)
        h = bgr.shape[0]; mid = h // 2; ov = h // 10
        return self._run(bgr[:mid + ov]) + self._run(bgr[mid - ov:], mid - ov)


# ---------------- 후처리 ----------------
def assign_players(dets, h):
    area = lambda d: (d['bbox'][2] - d['bbox'][0]) * (d['bbox'][3] - d['bbox'][1]); cy = lambda d: (d['bbox'][1] + d['bbox'][3]) / 2
    top = [d for d in dets if 0.15 * h <= cy(d) <= 0.55 * h]; t = max(top, key=area) if top else None
    b = max([d for d in dets if cy(d) >= 0.45 * h and d is not t], key=area, default=None)
    return {'위쪽': t, '아래쪽': b}


def angle(d, a, b, c):
    if not d: return None
    p, q, r = (d['kp'][J[x]] for x in (a, b, c))
    if min(p[2], q[2], r[2]) < CONF_OK: return None
    v1 = (p[0] - q[0], p[1] - q[1]); v2 = (r[0] - q[0], r[1] - q[1]); n1 = math.hypot(*v1); n2 = math.hypot(*v2)
    if n1 < 1e-6 or n2 < 1e-6: return None
    return round(math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2))))), 1)


def panel(bgr, players, title):
    import cv2
    im = bgr.copy(); E = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
    for side, d in players.items():
        if not d: continue
        col = (0, 255, 255) if side == '위쪽' else (255, 160, 0)
        x0, y0, x1, y1 = map(int, d['bbox']); cv2.rectangle(im, (x0, y0), (x1, y1), col, 1)
        for i, j in E:
            if d['kp'][i][2] >= CONF_OK and d['kp'][j][2] >= CONF_OK: cv2.line(im, tuple(map(int, d['kp'][i][:2])), tuple(map(int, d['kp'][j][:2])), col, 2)
        for i in (7, 8):   # 팔꿈치: 성공 초록 / 실패 빨강
            p = d['kp'][i]; cv2.circle(im, (int(p[0]), int(p[1])), 4, (0, 200, 0) if p[2] >= CONF_OK else (0, 0, 255), -1)
    cv2.rectangle(im, (0, 0), (im.shape[1], 34), (0, 0, 0), -1); cv2.putText(im, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return im


def env_info(device):
    import importlib.metadata as md
    v = {}
    for p in ('mediapipe', 'ultralytics', 'torch', 'torchvision', 'opencv-python', 'opencv-contrib-python', 'numpy', 'protobuf'):
        try: v[p] = md.version(p)
        except md.PackageNotFoundError: v[p] = None
    import torch
    g = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
    return {'python': platform.python_version(), 'venv': (_WS + '/pose-env'), 'packages': v, 'device_used': device,
            'torch_cuda_available_in_pose_env': torch.cuda.is_available(), 'nvidia_smi': g,
            'models': {f.name: __import__('hashlib').sha256(f.read_bytes()).hexdigest() for f in sorted((HERE / 'models').glob('*')) if f.is_file()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backends', default='mediapipe_full,mediapipe_heavy,yolo'); ap.add_argument('--n-clips', type=int, default=8)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--mp-full-frame', action='store_true'); ap.add_argument('--tag', default=time.strftime('%Y%m%d-%H%M%S'))
    a = ap.parse_args()
    out = HERE / 'runs' / a.tag
    if out.exists(): raise FileExistsError(out)
    (out / 'overlay').mkdir(parents=True)
    B = []; status = {}
    for name in a.backends.split(','):
        try:
            if name == 'null': B.append(NullBackend())
            elif name == 'yolo': B.append(YoloBackend(HERE / 'models/yolo11m-pose.pt', a.device))
            elif name.startswith('mediapipe_'): B.append(MediaPipeBackend(HERE / f"models/pose_landmarker_{name.split('_')[1]}.task", name.split('_')[1], a.mp_full_frame))
            status[name] = 'ok'
        except Exception as e:  # noqa: BLE001
            status[name] = f'unavailable ({type(e).__name__}: {str(e)[:160]})'
    items = select_frames(a.n_clips); jrows, arows = [], []; timing = {b.name: [] for b in B}
    for fi, it in enumerate(items):
        fr = decode(it)
        if fr is None: continue
        panels = []
        for b in B:
            for _ in range(1 if fi else 2):   # 첫 프레임은 워밍업 1회 추가(시간 측정 제외)
                t0 = time.perf_counter(); dets = b(fr); dt = time.perf_counter() - t0
            timing[b.name].append(dt); pl = assign_players(dets, fr.shape[0])
            fid = f"{it['clip_id']}|{it['moment']}"
            for side, d in pl.items():
                base = {'frame_id': fid, 'clip_id': it['clip_id'], 'match_id': it['match_id'], 'moment': it['moment'], 'hitter_side': it['hitter_pos'],
                        'model': b.name, 'player': side, 'detected': d is not None}
                for jn in COCO:
                    kp = d['kp'][J[jn]] if d else None
                    jrows.append({**base, 'joint': jn, 'x': round(kp[0], 1) if kp else '', 'y': round(kp[1], 1) if kp else '', 'conf': round(kp[2], 4) if kp else ''})
                el = {s: (d is not None and d['kp'][J[f'{s}_elbow']][2] >= CONF_OK) for s in ('l', 'r')}
                arows.append({**base, 'n_detections': len(dets), 'bbox_height_px': round(d['bbox'][3] - d['bbox'][1], 1) if d else '',
                              'mean_conf': round(sum(p[2] for p in d['kp']) / 17, 4) if d else '',
                              'elbow_L_detected': el['l'], 'elbow_R_detected': el['r'], 'elbow_any_detected': el['l'] or el['r'],
                              **{k: (angle(d, *v) if angle(d, *v) is not None else '') for k, v in ANGLES.items()}, 'ms': round(dt * 1000, 1)})
            panels.append(panel(fr, pl, f"{b.name}  {it['moment']}  dets={len(dets)}"))
        if panels:
            import cv2, numpy as np
            small = [cv2.resize(p, (640, 360)) for p in panels]; cv2.imwrite(str(out / 'overlay' / f"{fi:02d}_{it['moment']}_{it['clip_id'][-30:]}.jpg"), np.hstack(small))
    for name, rows in (('joints.csv', jrows), ('angles.csv', arows)):
        if rows:
            with open(out / name, 'w', newline='', encoding='utf-8-sig') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    S = {'inputs': {'frames': len(items), 'clips': len({i['clip_id'] for i in items}), 'matches': len({i['match_id'] for i in items}),
                    'source': 'TennisVL val(개발용) 원본 1280×720, 서브·중간·마지막 타구 순간'}, 'backend_status': status, 'mp_mode': 'full_frame' if a.mp_full_frame else 'halves',
         'conf_ok_threshold': CONF_OK, 'per_model': {}}
    for b in B:
        R = [r for r in arows if r['model'] == b.name]
        for side in ('위쪽', '아래쪽', 'hitter'):
            rr = [r for r in R if (r['player'] == r['hitter_side'] if side == 'hitter' else r['player'] == side)]
            det = [r for r in rr if r['detected']]
            S['per_model'].setdefault(b.name, {})[side] = {
                'frames': len(rr), 'player_detected': len(det), 'elbow_any_detected': sum(r['elbow_any_detected'] for r in rr),
                'elbow_both_detected': sum(r['elbow_L_detected'] and r['elbow_R_detected'] for r in rr),
                'mean_conf_detected': round(sum(r['mean_conf'] for r in det) / len(det), 3) if det else None,
                'bbox_height_px_median': sorted(r['bbox_height_px'] for r in det)[len(det) // 2] if det else None,
                'angle_measurable': {k: sum(r[k] != '' for r in rr) for k in ANGLES}}
        S['per_model'][b.name]['cpu_ms_per_frame_median'] = round(sorted(timing[b.name])[len(timing[b.name]) // 2] * 1000, 1) if timing[b.name] else None
        jc = {}
        for jn in COCO:
            v = [r['conf'] for r in jrows if r['model'] == b.name and r['joint'] == jn and r['conf'] != '']
            jc[jn] = round(sum(v) / len(v), 3) if v else None
        S['per_model'][b.name]['mean_conf_by_joint'] = jc
    env = env_info(a.device); (out / 'env.json').write_text(json.dumps(env, ensure_ascii=False, indent=1))
    (out / 'summary.json').write_text(json.dumps(S, ensure_ascii=False, indent=1)); print(json.dumps(S, ensure_ascii=False, indent=1)[:5000]); print(json.dumps(env, ensure_ascii=False))


if __name__ == '__main__':
    main()
