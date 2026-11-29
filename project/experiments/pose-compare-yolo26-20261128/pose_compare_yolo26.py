"""YOLO26m-pose 재비교 — 기존 v2b(pose-compare-20261128/runs/v2b-cpu-8clips)와 같은 프레임·선수·크롭. (보조 실험)

- 기존 폴더·결과·가중치는 읽기만 한다(pose_compare.py / pose_compare_v2.py 를 import 해 함수 재사용).
- 선수 위치: v2b 와 동일하게 YOLO11m-pose(imgsz 1280) + v2b 규칙 → 같은 크롭(크롭 좌표 해시 기록, YOLO11m·MediaPipe 결과를 v2b 와 대조해 재현 확인)
- 같은 크롭에 yolo11m_pose / yolo26m_pose / mediapipe_full / mediapipe_heavy 실행. CPU, torch 스레드 8, 낮은 우선순위(학습 데이터 로딩 방해 방지)
- 출력: runs/<tag>/{joints,angles,agreement,locate,crops}.csv, summary.json, env.json, overlay/"""
from __future__ import annotations
import argparse, csv, hashlib, itertools, json, math, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'pose-compare-20261128'
sys.path.insert(0, str(OLD))
import pose_compare as V1      # noqa: E402
import pose_compare_v2 as V2   # noqa: E402
COCO, J, ANGLES, CONF_OK = V1.COCO, V1.J, V1.ANGLES, V1.CONF_OK


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n-clips', type=int, default=8); ap.add_argument('--tag', default='yolo26-cpu-8clips')
    a = ap.parse_args(); out = HERE / 'runs' / a.tag
    if out.exists(): raise FileExistsError(out)
    (out / 'overlay').mkdir(parents=True)
    import cv2, numpy as np, torch
    torch.set_num_threads(8)
    from ultralytics import YOLO
    Y = {'yolo11m_pose': YOLO(str(OLD / 'models/yolo11m-pose.pt')), 'yolo26m_pose': YOLO(str(OLD / 'models/yolo26m-pose.pt'))}

    def yrun(m, img, imgsz):
        r = m.predict(img, device='cpu', verbose=False, conf=0.25, imgsz=imgsz)[0]
        if r.keypoints is None or r.boxes is None: return []
        kxy = r.keypoints.xy.cpu().numpy(); kc = r.keypoints.conf.cpu().numpy(); bx = r.boxes.xyxy.cpu().numpy(); bc = r.boxes.conf.cpu().numpy()
        return [{'bbox': bx[j].tolist(), 'score': float(bc[j]), 'kp': [[float(kxy[j][q][0]), float(kxy[j][q][1]), float(kc[j][q])] for q in range(17)]} for j in range(len(bx))]
    models = {'yolo11m_pose': lambda im: yrun(Y['yolo11m_pose'], im, 640), 'yolo26m_pose': lambda im: yrun(Y['yolo26m_pose'], im, 640),
              'mediapipe_full': V1.MediaPipeBackend(OLD / 'models/pose_landmarker_full.task', 'full', full_frame=True),
              'mediapipe_heavy': V1.MediaPipeBackend(OLD / 'models/pose_landmarker_heavy.task', 'heavy', full_frame=True)}
    warm = np.zeros((256, 256, 3), dtype=np.uint8)
    for f in models.values(): f(warm)
    items = V1.select_frames(a.n_clips); jrows, arows, grows, loc, crops = [], [], [], [], []
    for fi, it in enumerate(items):
        fr = V1.decode(it)
        if fr is None: continue
        t0 = time.perf_counter(); pl, nd = V2.locate(lambda im: yrun(Y['yolo11m_pose'], im, 1280), fr); tloc = time.perf_counter() - t0
        fid = f"{it['clip_id']}|{it['moment']}"
        loc.append({'frame_id': fid, 'detections_full_1280': nd, **{f'{s}_located': pl[s] is not None for s in pl}, 'locate_ms': round(tloc * 1000, 1)})
        tiles = []
        for side, d0 in pl.items():
            if d0 is None: continue
            cimg, X0, Y0, s = V2.crop(fr, d0['bbox'])
            crops.append({'frame_id': fid, 'player': side, 'X0': X0, 'Y0': Y0, 'size': s, 'crop_sha256': hashlib.sha256(cimg.tobytes()).hexdigest()})
            res = {}
            for name, f in models.items():
                t0 = time.perf_counter(); dets = f(cimg); dt = time.perf_counter() - t0
                d = V2.shift(V2.best(dets, s), X0, Y0); res[name] = d
                base = {'frame_id': fid, 'clip_id': it['clip_id'], 'match_id': it['match_id'], 'moment': it['moment'], 'player': side, 'is_hitter': side == it['hitter_pos'],
                        'crop_px': s, 'model': name, 'detected': d is not None}
                for jn in COCO:
                    kp = d['kp'][J[jn]] if d else None
                    jrows.append({**base, 'joint_index_coco': J[jn], 'joint': jn, 'x_px': round(kp[0], 1) if kp else '', 'y_px': round(kp[1], 1) if kp else '',
                                  'conf_model_native': round(kp[2], 4) if kp else '', 'missing(conf<0.5 or no person)': (kp is None) or kp[2] < CONF_OK})
                arows.append({**base, 'missing_joints_of_17': sum((d is None) or d['kp'][q][2] < CONF_OK for q in range(17)),
                              'elbow_L_detected': bool(d and d['kp'][7][2] >= CONF_OK), 'elbow_R_detected': bool(d and d['kp'][8][2] >= CONF_OK),
                              **{k: (V1.angle(d, *v) if V1.angle(d, *v) is not None else '') for k, v in ANGLES.items()}, 'infer_ms': round(dt * 1000, 1)})
            for m1, m2 in itertools.combinations(models, 2):
                d1, d2 = res[m1], res[m2]; row = {'frame_id': fid, 'player': side, 'pair': f'{m1} vs {m2}'}
                for k, v in ANGLES.items():
                    x, y = V1.angle(d1, *v), V1.angle(d2, *v); row[f'{k}_absdiff_deg'] = round(abs(x - y), 1) if x is not None and y is not None else ''
                hgt = max(1.0, d0['bbox'][3] - d0['bbox'][1]); ds = []
                if d1 and d2:
                    ds = [math.hypot(d1['kp'][q][0] - d2['kp'][q][0], d1['kp'][q][1] - d2['kp'][q][1]) / hgt for q in range(5, 17) if d1['kp'][q][2] >= CONF_OK and d2['kp'][q][2] >= CONF_OK]
                row['pck@0.1'] = round(sum(x <= 0.1 for x in ds) / len(ds), 3) if ds else ''; row['joints_compared'] = len(ds); grows.append(row)
            if fi < 12:
                for name, d in res.items():
                    t = V1.panel(cimg.copy(), {side: V2.shift(d, -X0, -Y0)}, name[:15]) if d else cimg.copy()
                    tiles.append(cv2.resize(t, (240, 240)))
        if tiles: cv2.imwrite(str(out / 'overlay' / f"{fi:02d}_{it['moment']}_{it['clip_id'][-26:]}.jpg"), np.hstack(tiles))
    for name, rows in (('joints.csv', jrows), ('angles.csv', arows), ('agreement.csv', grows), ('locate.csv', loc), ('crops.csv', crops)):
        with open(out / name, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    S = {'note': '보조 실험. v2b 와 같은 프레임·선수·크롭(위치 결정 YOLO11m@1280 동일). 정답 관절 라벨 없음 → 검출률·일치도만',
         'frames': len(loc), 'located': {s: sum(r[f'{s}_located'] for r in loc) for s in ('위쪽', '아래쪽')}, 'per_model': {}, 'agreement': {}}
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
            v = sorted(g[f'{k}_absdiff_deg'] for g in G if g[f'{k}_absdiff_deg'] != ''); d[f'{k}_median_absdiff_deg'] = v[len(v) // 2] if v else None
        v = [g['pck@0.1'] for g in G if g['pck@0.1'] != '']; d['pck@0.1_mean'] = round(sum(v) / len(v), 3) if v else None; S['agreement'][pair] = d
    # v2b 재현 확인(같은 크롭이면 YOLO11m·MediaPipe 결과가 같아야 함)
    old = {(r['frame_id'], r['player'], r['model']): r for r in csv.DictReader(open(OLD / 'runs/v2b-cpu-8clips/angles.csv', encoding='utf-8-sig'))}
    rep = {'compared': 0, 'same_detected_and_angles': 0}
    for r in arows:
        o = old.get((r['frame_id'], r['player'], r['model']))
        if not o: continue
        rep['compared'] += 1
        rep['same_detected_and_angles'] += str(r['detected']) == o['detected'] and all(str(r[k]) == o[k] for k in ANGLES) and r['missing_joints_of_17'] == int(o['missing_joints_of_17'])
    S['reproduction_vs_v2b'] = rep
    env = V1.env_info('cpu'); env['models']['yolo26m-pose.pt'] = hashlib.sha256((OLD / 'models/yolo26m-pose.pt').read_bytes()).hexdigest()
    (out / 'env.json').write_text(json.dumps(env, ensure_ascii=False, indent=1)); (out / 'summary.json').write_text(json.dumps(S, ensure_ascii=False, indent=1))
    print(json.dumps(S, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
