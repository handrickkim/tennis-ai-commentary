"""Pose 비교 v2 — 세 모델이 '같은 프레임·같은 선수'를 보도록 표준화. (보조 실험: Qwen 득점 선수·종료 방식 인식 개선용이 아님)

v1(runs/cpu-8clips) 문제: 원거리 위쪽 선수(원본 키 ~40px)가 모델 내부 축소(YOLO 640, MediaPipe 256)에서 사라져, 모델마다 다른 사람을 잡거나 못 잡음.
v2 절차:
 1) 프레임: v1 과 같은 선택 규칙(검증 val 8클립 × 서브·중간·마지막 타구 순간, 원본 1280×720, 읽기 전용)
 2) 공통 선수 위치: YOLO11m-pose 를 원본 해상도(imgsz=1280)로 1회 실행 → 위/아래 선수 bbox(위쪽: 가로 0.25–0.75W·세로 0.03–0.45H 중 최대, 아래쪽: 0.45H 이상 중 최대)
    ※ 위치 결정이 YOLO 에 의존(편향 기록). YOLO 가 못 찾은 선수는 세 모델 모두 제외(같은 표본 유지)
 3) 공통 크롭: bbox 중심, 긴 변 × 1.6 정사각형(최소 96px, 화면 밖은 검정 패딩) → 세 모델에 같은 크롭 입력
    YOLO(크롭, imgsz=640) / MediaPipe Full / MediaPipe Heavy(크롭, num_poses=1)
 4) 표준화: COCO-17 순서(MediaPipe 33 → COCO 17 매핑), 좌표는 원본 프레임 픽셀로 환산, 신뢰도는 각 모델 고유 척도(YOLO keypoint conf / MediaPipe visibility)
    → 신뢰도는 모델 간 정확도 비교에 쓰지 않는다. 검출 판정은 각 모델 신뢰도 ≥ 0.5 로 통일하되 해석 주의
 5) 기록: joints.csv(관절별 좌표·신뢰도·누락), angles.csv(팔꿈치 검출·관절 각도·추론 시간), agreement.csv(모델 쌍 각도 차이·관절 거리)
    정답 관절 라벨은 프로젝트에 없음 → 오차(정확도)는 측정 불가, 모델 간 일치도만 보고
GPU 미사용(CUDA_VISIBLE_DEVICES='' 로 실행) — 다운로드·추출·QLoRA 학습과 자원 충돌 없음."""
from __future__ import annotations
import argparse, csv, itertools, json, math, time
from pathlib import Path

import pose_compare as V1   # 같은 폴더의 v1(입력 선택·MediaPipe 매핑·각도 함수 재사용)

HERE = Path(__file__).resolve().parent
COCO, J, ANGLES, CONF_OK = V1.COCO, V1.J, V1.ANGLES, V1.CONF_OK


def locate(yolo_full, fr):
    dets = yolo_full(fr); h = fr.shape[0]
    area = lambda d: (d['bbox'][2] - d['bbox'][0]) * (d['bbox'][3] - d['bbox'][1]); cy = lambda d: (d['bbox'][1] + d['bbox'][3]) / 2
    W = fr.shape[1]; cx = lambda d: (d['bbox'][0] + d['bbox'][2]) / 2
    # v2b: 위쪽 후보를 화면 가로 중앙(0.25W–0.75W)·세로 0.03H–0.45H 로 제한(v2 에서 관중석 관중이 '가장 큰 bbox'로 잡힘)
    top = [d for d in dets if 0.03 * h <= cy(d) <= 0.45 * h and 0.25 * W <= cx(d) <= 0.75 * W]; t = max(top, key=area) if top else None
    b = max([d for d in dets if cy(d) >= 0.45 * h and d is not t], key=area, default=None)
    return {'위쪽': t, '아래쪽': b}, len(dets)


def crop(fr, bbox):
    import numpy as np
    x0, y0, x1, y1 = bbox; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; s = max(96, int(max(x1 - x0, y1 - y0) * 1.6))
    X0, Y0 = int(cx - s / 2), int(cy - s / 2); H, W = fr.shape[:2]
    out = np.zeros((s, s, 3), dtype=fr.dtype)
    sx0, sy0, sx1, sy1 = max(0, X0), max(0, Y0), min(W, X0 + s), min(H, Y0 + s)
    out[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0] = fr[sy0:sy1, sx0:sx1]
    return out, X0, Y0, s


def best(dets, s):
    """크롭 중심에 가장 가까운 사람 1명(같은 선수 보장)."""
    if not dets: return None
    c = s / 2
    return min(dets, key=lambda d: math.hypot((d['bbox'][0] + d['bbox'][2]) / 2 - c, (d['bbox'][1] + d['bbox'][3]) / 2 - c))


def shift(d, X0, Y0):
    if not d: return None
    return {'bbox': [d['bbox'][0] + X0, d['bbox'][1] + Y0, d['bbox'][2] + X0, d['bbox'][3] + Y0], 'score': d['score'],
            'kp': [[p[0] + X0, p[1] + Y0, p[2]] for p in d['kp']]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n-clips', type=int, default=8); ap.add_argument('--tag', default=time.strftime('v2-%Y%m%d-%H%M%S'))
    a = ap.parse_args(); out = HERE / 'runs' / a.tag
    if out.exists(): raise FileExistsError(out)
    (out / 'overlay').mkdir(parents=True)
    import cv2, numpy as np
    from ultralytics import YOLO
    ym = YOLO(str(HERE / 'models/yolo11m-pose.pt'))

    def yolo_run(img, imgsz):
        r = ym.predict(img, device='cpu', verbose=False, conf=0.25, imgsz=imgsz)[0]
        if r.keypoints is None or r.boxes is None: return []
        kxy = r.keypoints.xy.cpu().numpy(); kc = r.keypoints.conf.cpu().numpy(); bx = r.boxes.xyxy.cpu().numpy(); bc = r.boxes.conf.cpu().numpy()
        return [{'bbox': bx[j].tolist(), 'score': float(bc[j]), 'kp': [[float(kxy[j][q][0]), float(kxy[j][q][1]), float(kc[j][q])] for q in range(17)]} for j in range(len(bx))]
    models = {'yolo11m_pose': lambda im: yolo_run(im, 640),
              'mediapipe_full': V1.MediaPipeBackend(HERE / 'models/pose_landmarker_full.task', 'full', full_frame=True),
              'mediapipe_heavy': V1.MediaPipeBackend(HERE / 'models/pose_landmarker_heavy.task', 'heavy', full_frame=True)}
    items = V1.select_frames(a.n_clips); jrows, arows, grows, loc = [], [], [], []
    warm = np.zeros((256, 256, 3), dtype=np.uint8)
    for f in models.values(): f(warm)   # 워밍업(시간 측정 제외)
    for fi, it in enumerate(items):
        fr = V1.decode(it)
        if fr is None: continue
        t0 = time.perf_counter(); pl, nd = locate(lambda im: yolo_run(im, 1280), fr); tloc = time.perf_counter() - t0
        fid = f"{it['clip_id']}|{it['moment']}"
        loc.append({'frame_id': fid, 'detections_full_1280': nd, **{f'{s}_located': pl[s] is not None for s in pl}, 'locate_ms': round(tloc * 1000, 1)})
        tiles = []
        for side, d0 in pl.items():
            if d0 is None: continue
            cimg, X0, Y0, s = crop(fr, d0['bbox']); res = {}
            for name, f in models.items():
                t0 = time.perf_counter(); dets = f(cimg); dt = time.perf_counter() - t0
                d = shift(best(dets, s), X0, Y0); res[name] = d
                base = {'frame_id': fid, 'clip_id': it['clip_id'], 'match_id': it['match_id'], 'moment': it['moment'], 'player': side,
                        'is_hitter': side == it['hitter_pos'], 'crop_px': s, 'player_bbox_h_px_yolo1280': round(d0['bbox'][3] - d0['bbox'][1], 1), 'model': name, 'detected': d is not None}
                for jn in COCO:
                    kp = d['kp'][J[jn]] if d else None
                    jrows.append({**base, 'joint_index_coco': J[jn], 'joint': jn, 'x_px': round(kp[0], 1) if kp else '', 'y_px': round(kp[1], 1) if kp else '',
                                  'conf_model_native': round(kp[2], 4) if kp else '', 'missing(conf<0.5 or no person)': (kp is None) or kp[2] < CONF_OK})
                miss = sum((d is None) or d['kp'][q][2] < CONF_OK for q in range(17))
                arows.append({**base, 'missing_joints_of_17': miss, 'elbow_L_detected': bool(d and d['kp'][7][2] >= CONF_OK), 'elbow_R_detected': bool(d and d['kp'][8][2] >= CONF_OK),
                              **{k: (V1.angle(d, *v) if V1.angle(d, *v) is not None else '') for k, v in ANGLES.items()}, 'infer_ms': round(dt * 1000, 1)})
            for m1, m2 in itertools.combinations(models, 2):
                d1, d2 = res[m1], res[m2]; row = {'frame_id': fid, 'player': side, 'pair': f'{m1} vs {m2}'}
                for k, v in ANGLES.items():
                    x, y = V1.angle(d1, *v), V1.angle(d2, *v); row[f'{k}_absdiff_deg'] = round(abs(x - y), 1) if x is not None and y is not None else ''
                hgt = max(1.0, d0['bbox'][3] - d0['bbox'][1]); ds = []
                if d1 and d2:
                    for q in range(5, 17):   # 몸통·팔·다리(얼굴 제외)
                        if d1['kp'][q][2] >= CONF_OK and d2['kp'][q][2] >= CONF_OK:
                            ds.append(math.hypot(d1['kp'][q][0] - d2['kp'][q][0], d1['kp'][q][1] - d2['kp'][q][1]) / hgt)
                row['mean_joint_dist_over_bbox_h'] = round(sum(ds) / len(ds), 3) if ds else ''; row['pck@0.1'] = round(sum(x <= 0.1 for x in ds) / len(ds), 3) if ds else ''
                row['joints_compared'] = len(ds); grows.append(row)
            if fi < 12:
                for name, d in res.items():
                    t = cimg.copy()
                    if d:
                        loc_d = shift(d, -X0, -Y0); t = V1.panel(t, {side: loc_d}, f'{name[:15]} {side}')
                    else: cv2.putText(t, f'{name[:15]} none', (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                    tiles.append(cv2.resize(t, (240, 240)))
        if tiles: cv2.imwrite(str(out / 'overlay' / f"{fi:02d}_{it['moment']}_{it['clip_id'][-26:]}.jpg"), np.hstack(tiles))
    for name, rows in (('joints.csv', jrows), ('angles.csv', arows), ('agreement.csv', grows), ('locate.csv', loc)):
        if rows:
            with open(out / name, 'w', newline='', encoding='utf-8-sig') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    S = {'note': '보조 실험(선수 자세 분석 적용 가능성). Qwen 득점 선수·종료 방식 인식 개선 실험 아님. 정답 관절 라벨 없음 → 정확도 아닌 검출률·일치도',
         'frames': len(loc), 'located': {s: sum(r[f'{s}_located'] for r in loc) for s in ('위쪽', '아래쪽')},
         'locate_ms_median_yolo1280': sorted(r['locate_ms'] for r in loc)[len(loc) // 2], 'per_model': {}, 'agreement': {}}
    for name in models:
        for side in ('위쪽', '아래쪽', 'all'):
            R = [r for r in arows if r['model'] == name and (side == 'all' or r['player'] == side)]
            if not R: continue
            S['per_model'].setdefault(name, {})[side] = {
                'crops': len(R), 'person_detected': sum(r['detected'] for r in R),
                'elbow_detect_rate(L,R)': [round(sum(r['elbow_L_detected'] for r in R) / len(R), 3), round(sum(r['elbow_R_detected'] for r in R) / len(R), 3)],
                'joint_missing_rate': round(sum(r['missing_joints_of_17'] for r in R) / (17 * len(R)), 3),
                'angle_measurable_rate': {k: round(sum(r[k] != '' for r in R) / len(R), 3) for k in ANGLES},
                'infer_ms_median': sorted(r['infer_ms'] for r in R)[len(R) // 2]}
    for pair in sorted({g['pair'] for g in grows}):
        G = [g for g in grows if g['pair'] == pair]; d = {}
        for k in ANGLES:
            v = [g[f'{k}_absdiff_deg'] for g in G if g[f'{k}_absdiff_deg'] != '']; d[f'{k}_median_absdiff_deg'] = sorted(v)[len(v) // 2] if v else None; d[f'{k}_n'] = len(v)
        v = [g['pck@0.1'] for g in G if g['pck@0.1'] != '']; d['pck@0.1_mean'] = round(sum(v) / len(v), 3) if v else None
        S['agreement'][pair] = d
    (out / 'summary.json').write_text(json.dumps(S, ensure_ascii=False, indent=1)); (out / 'env.json').write_text(json.dumps(V1.env_info('cpu'), ensure_ascii=False, indent=1))
    print(json.dumps(S, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
