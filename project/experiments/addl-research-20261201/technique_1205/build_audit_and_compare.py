"""CPU 전용. (1) 실험용 경기 분할(학습 경기 165 안에서만) (2) 라벨 검수 클립 선정(평가 경기에서, 경기 분산)
(3) 프레임 추출 방식 A8/B8/C1/C2 비교(같은 8프레임·640×360) (4) 검수 화면용 프레임 묶음 생성.
- test 분할·test-B·val·블라인드 8클립·B 학습 6,442클립은 쓰지 않는다(B 학습 클립은 영상이 B에 노출됐으므로 평가·검수에서 제외).
- C2 규칙은 아래에 한 번 정의하고 조정하지 않는다. 검수 화면에 넣을 C 방식은 '비교 표본(검수 클립과 다른 경기)에서 ±0.12 s 포착률이 높은 쪽'으로 미리 정한다.
usage: python -I -B build_audit_and_compare.py  → audit/, compare/ (있으면 거부)"""
import json, random, re, statistics as st, sys
from collections import Counter, defaultdict
from pathlib import Path
import cv2, numpy as np
H = Path(__file__).resolve().parent; A = H.parent; X = A.parent
OUT_A, OUT_C = H / 'audit', H / 'compare'
if OUT_A.exists() or OUT_C.exists(): sys.exit('audit/ 또는 compare/ 이미 있음 — 덮어쓰지 않음')
SEED = 1205; rng = random.Random(SEED)
TR = sorted(json.loads((A / 'B/data/split.json').read_text())['train_matches'])
MAN = json.loads((A / 'pool/data/frame_manifest.json').read_text())['clips']
BT = {json.loads(l)['clip_id'] for l in (A / 'B/data/train.jsonl').read_text().splitlines()}
mid = lambda k: re.sub(r'_\d+_\d+$', '', k)
TECH = ['serve', 'ground', 'slice', 'volley', 'smash', 'drop', 'lob']; RARE = ['volley', 'smash', 'drop', 'lob', 'slice']
def tech(s): return 'serve' if s['type'] in ('first serve', 'second serve') else s['technique']
# ---- 후보: 학습 경기, 풀에 있음, B 학습 클립 아님, 랠리 있음. 목표 타구 = 마지막 타구
C = []
for line in open(X / 'tennisvl-integration-20261127/meta/rallies_train.jsonl'):
    r = json.loads(line); k = Path(r['video']).stem
    if k not in MAN or mid(k) not in TR or k in BT or not r['meta']['rally'] or len(r['meta']['rally'][-1].get('hitter_pos_xy') or []) < 2: continue   # 타구자 좌표 없는 경우 제외(위/아래 판정 불가)
    m = MAN[k]; fps = m['source_fps']; t0 = int(k.rsplit('_', 2)[1]) / fps; T = m['source_frames'] / fps; R = r['meta']['rally']; s = R[-1]
    C.append({'clip': k, 'match': mid(k), 'fps': fps, 'T': round(T, 3), 'tech': tech(s), 'type': s['type'], 'wing': s['wing'], 'technique_raw': s['technique'],
              'hit': round(s['hit_timestamp_second'] - t0, 3), 'hits': [round(x['hit_timestamp_second'] - t0, 3) for x in R],
              'hitter_side': '아래쪽' if s['hitter_pos_xy'][1] > 0 else '위쪽', 'hitter_xy': s['hitter_pos_xy'], 'bounce_xy': s.get('bounce_pos_xy'),
              'approach_net': s['approach_net'], 'outcome': s['shot_outcome'], 'point_outcome': r['meta'].get('point_outcome'), 'n_shots': len(R)})
by_m = defaultdict(list)
for c in C: by_m[c['match']].append(c)
# ---- (1) 경기 분할: 섞은 뒤 40경기 = 평가 경기. 희소 기술(마지막 타구) 경기 수가 20 미만이면 45, 50 …으로 늘린다(결과 지표가 아닌 라벨 수로만 결정).
order = TR[:]; rng.shuffle(order)
for n_eval in range(40, 80, 5):
    ev = set(order[:n_eval]); cov = {t: len({c['match'] for c in C if c['match'] in ev and c['tech'] == t}) for t in RARE}
    if min(cov.values()) >= 20: break
EVAL_M, TRAIN_M = sorted(ev), sorted(set(TR) - ev)
# ---- (2) 검수 클립: 평가 경기에서 희소 5종 × 20(종류 안에서 경기 중복 없음, 경기당 전체 최대 3), 대조군 서브·그라운드 × 10
used = Counter(); audit = []
for t, n in [(t, 20) for t in ['smash', 'drop', 'lob', 'volley', 'slice']] + [('serve', 10), ('ground', 10)]:
    pool = [c for c in C if c['match'] in ev and c['tech'] == t]; rng.shuffle(pool); seen = set()
    for c in sorted(pool, key=lambda c: used[c['match']]):   # 덜 쓴 경기 우선(안정 정렬 → 섞인 순서 유지)
        if c['match'] in seen or used[c['match']] >= 3: continue
        audit.append(c); seen.add(c['match']); used[c['match']] += 1
        if len(seen) == n: break
# ---- (3) 비교 표본: 학습 경기(검수 경기와 겹치지 않음)에서 기술별 최대 85
cmp_s = []
for t in TECH:
    pool = [c for c in C if c['match'] in set(TRAIN_M) and c['tech'] == t]; rng.shuffle(pool); cmp_s += pool[:85]
# ---- 프레임 방식(모두 8장)
OFF = [-0.48, -0.24, -0.08, 0.0, 0.08, 0.24, 0.48, 0.96]   # 타구 중심 템플릿(B·C 공통)
def clampN(ts, T): return [min(max(t, 0.0), T - 1e-3) for t in ts]
def a8(c): return [c['T'] * (i + 0.5) / 8 for i in range(8)]
def b8(c): return clampN([c['hit'] + o for o in OFF], c['T'])
def c1(c): return clampN([c['T'] - 2.0 + o for o in OFF], c['T'])       # 클립 끝 2.0 s 전(데이터셋 절단 규칙 의존)
def motion(c):
    cap = cv2.VideoCapture(str(A / 'pool/data/clips' / (c['clip'] + '.mp4'))); prev = None; E = []
    while True:
        ok, f = cap.read()
        if not ok: break
        g = cv2.cvtColor(cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        E.append(0.0 if prev is None else float(np.abs(g - prev).mean())); prev = g
    cap.release(); return np.array(E)
def c2_center(c, E):   # 한 번 정의, 조정 금지: 0.4 s 이동평균, 임계 = 0.5×90백분위, 마지막 임계 이상 시각 − 0.5 s
    w = max(1, round(0.4 * c['fps'])); s = np.convolve(E, np.ones(w) / w, mode='same'); th = 0.5 * np.percentile(s, 90)
    idx = np.where(s >= th)[0]; t_stop = (idx[-1] if len(idx) else len(s) - 1) / c['fps']; return min(max(t_stop - 0.5, 0.5), c['T'])
def c2(c, E): return clampN([c2_center(c, E) + o for o in OFF], c['T'])
def exist(c): return [f['time_seconds'] for f in MAN[c['clip']]['frames']]
def snap(ts, c): return [round(round(t * c['fps']) / c['fps'], 3) for t in ts]   # 실제로 꺼낼 원본 프레임 시각
def cap_rate(ts, t, tol): return any(abs(x - t) <= tol + 1e-9 for x in ts)
def metrics(c, ts):
    return {'last_004': cap_rate(ts, c['hit'], 0.04), 'last_012': cap_rate(ts, c['hit'], 0.12), 'last_020': cap_rate(ts, c['hit'], 0.20),
            'serve_020': cap_rate(ts, c['hits'][0], 0.20), 'allshots_020': sum(cap_rate(ts, h, 0.20) for h in c['hits']) / len(c['hits']),
            'span_frac': (max(ts) - min(ts)) / c['T'], 'n': len(ts)}
OUT_C.mkdir(); OUT_A.mkdir(); rows = []
for i, c in enumerate(cmp_s):
    E = motion(c); M = {'A_exist': exist(c), 'A8': snap(a8(c), c), 'B8_oracle': snap(b8(c), c), 'C1_tail': snap(c1(c), c), 'C2_motion': snap(c2(c, E), c)}
    rows.append({'clip': c['clip'], 'tech': c['tech'], 'T': c['T'], 'hit': c['hit'], 'c2_center': round(c2_center(c, E), 3), 'c1_center': round(c['T'] - 2.0, 3),
                 **{f'{k}|{mk}': v for k, ts in M.items() for mk, v in metrics(c, ts).items()}})
    if i % 100 == 0: print('compare', i, len(cmp_s), flush=True)
agg = {}
for meth in ['A_exist', 'A8', 'B8_oracle', 'C1_tail', 'C2_motion']:
    agg[meth] = {}
    for mk in ['last_004', 'last_012', 'last_020', 'serve_020', 'allshots_020', 'span_frac', 'n']:
        v = [r[f'{meth}|{mk}'] for r in rows]; agg[meth][mk] = round(sum(v) / len(v), 3)
    agg[meth]['last_012_by_tech'] = {t: round(st.mean(r[f'{meth}|last_012'] for r in rows if r['tech'] == t), 3) for t in TECH}
for nm, key in (('C1_tail', 'c1_center'), ('C2_motion', 'c2_center')):
    err = sorted(abs(r[key] - r['hit']) for r in rows); agg[nm]['center_abs_err_s'] = {'median': round(st.median(err), 3), 'p75': round(err[3 * len(err) // 4], 3), 'p90': round(err[9 * len(err) // 10], 3)}
C_CHOICE = 'C1_tail' if agg['C1_tail']['last_012'] >= agg['C2_motion']['last_012'] else 'C2_motion'
(OUT_C / 'compare_rows.json').write_text(json.dumps(rows, ensure_ascii=False))
(OUT_C / 'compare_summary.json').write_text(json.dumps({'n_clips': len(rows), 'by_tech_n': Counter(r['tech'] for r in rows), 'offsets_template': OFF, 'summary': agg,
    'c_choice_for_audit': C_CHOICE, 'note': 'B8_oracle는 정답 타구 시각을 쓴 진단용 상한(실제 추론 불가). C1은 TennisVL 클립 절단 규칙(끝 약 2 s 전)에 의존 — 서비스 분할기의 절단 규칙과 다르면 성립하지 않음.'},
    ensure_ascii=False, indent=1))
# ---- (4) 검수용 프레임 묶음: A8·B8·C(선택) 각 8장 640×360, 2행×4열 JPEG. 묶음 이름은 항목마다 무작위 문자(X/Y/Z)로 가림
fr_dir = OUT_A / 'strips'; fr_dir.mkdir(); items = []; key = {}
def grab(c, ts):
    cap = cv2.VideoCapture(str(A / 'pool/data/clips' / (c['clip'] + '.mp4'))); out = []
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * c['fps'])); ok, f = cap.read()
        out.append(cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA) if ok else np.zeros((360, 640, 3), np.uint8))
    cap.release(); return np.vstack([np.hstack(out[:4]), np.hstack(out[4:])])
for j, c in enumerate(audit):
    iid = f'T{j + 1:03d}'; E = motion(c)
    M = {'A8': snap(a8(c), c), 'B8_oracle': snap(b8(c), c), C_CHOICE: snap(c1(c) if C_CHOICE == 'C1_tail' else c2(c, E), c)}
    letters = ['X', 'Y', 'Z']; rng.shuffle(letters); key[iid] = dict(zip(letters, M)); strips = {}
    for L, meth in key[iid].items():
        cv2.imwrite(str(fr_dir / f'{iid}_{L}.jpg'), grab(c, M[meth]), [cv2.IMWRITE_JPEG_QUALITY, 90]); strips[L] = f'{iid}_{L}.jpg'
    items.append({'item': iid, **{k: c[k] for k in ('clip', 'match', 'fps', 'T', 'hit', 'hitter_side', 'wing', 'type', 'technique_raw', 'tech', 'outcome', 'point_outcome',
                  'approach_net', 'hitter_xy', 'bounce_xy', 'n_shots')}, 'video': f"pool/data/clips/{c['clip']}.mp4", 'strips': strips,
                  'strip_metrics': {L: metrics(c, M[meth]) for L, meth in key[iid].items()}})
    if j % 20 == 0: print('audit', j, len(audit), flush=True)
rng.shuffle(items)   # 화면 순서는 기술별로 몰리지 않게 섞음
(OUT_A / 'audit_items.json').write_text(json.dumps({'status': '라벨 검수용(학습 경기 중 실험 평가 경기, B 학습 클립 제외). 화면에서 메타 라벨은 첫 판정 뒤 공개.',
                                                     'items': items}, ensure_ascii=False, indent=1))
(OUT_A / 'strip_key.json').write_text(json.dumps(key, indent=1))   # 묶음 문자 ↔ 방식(검수 뒤 집계에만 사용)
(H / 'experiment_split.json').write_text(json.dumps({'seed': SEED, 'source': 'B/data/split.json train_matches(165)만', 'n_eval_matches': len(EVAL_M), 'eval_matches': EVAL_M,
    'train_matches': TRAIN_M, 'rare_last_shot_match_coverage_in_eval': cov, 'excluded': 'B 학습 6,442클립, val·test·test-B 경기, 블라인드 8클립(val 소속)'}, ensure_ascii=False, indent=1))
print(json.dumps({'eval_matches': len(EVAL_M), 'cov': cov, 'audit': Counter(i['tech'] for i in items), 'audit_matches': len({i['match'] for i in items}), 'C_CHOICE': C_CHOICE, 'summary': agg}, ensure_ascii=False, indent=1))
