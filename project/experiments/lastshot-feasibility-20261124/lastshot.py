"""마지막 타구 시점 자동 탐지 가능성 검증 (OpenCV 만, GPU·학습 없음). 개발용 분석.

규칙은 사람 검수 전에 고정한다. 자동 추정은 원본 영상 픽셀만 사용(점수판 영역 마스크, 라벨·점수판·종료 방식 미사용).
종료 방식 라벨은 '검수 표본을 균형 있게 고르는 데'에만 쓴다(프레임 선택·자동 추정에는 쓰지 않음).

  --prepare  : 표본 24개(위너·아웃·네트 실수 각 8, seed 42) 선정 → 종료 직전 밀집 프레임·접촉 시트(자동 추정 표시 없음)
               → 선수 움직임 신호 → 자동 추정 A/B → results/auto_estimates.json (sha256 고정) + 검수 CSV 양식
  --evaluate --labels <csv> : 사람(또는 표시된 다른 출처) 검수 시점과 자동 추정 오차, 16프레임 재배치 검토

재사용: fullmatch-zverev-alcaraz-20261123/probe_motion.py 의 프레임 차이(MAD) 방식(회색조·축소·그래픽 영역 마스크),
        segment_points 결과(points_final.json 경기 구간 = 코트 전체 화면 방송 컷 구간), mm-retrain-prep view(라벨, 읽기만).
"""
from __future__ import annotations
import argparse, csv, hashlib, json, random
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
POINTS = PROJECT / 'experiments/fullmatch-zverev-alcaraz-20261123/results/points_final.json'
VIEW = PROJECT / 'experiments/mm-retrain-prep-20261124/data/mm_events_v3_view.jsonl'
SEED, PER_CLASS, CLASSES = 42, 8, ('위너', '아웃', '네트 실수')
DENSE_SECONDS, DENSE_STEP = 6.0, 3            # 경기 구간 끝 6초, 3프레임(0.1초) 간격
W, H = 1312, 738
NET_Y = 330                                    # 위/아래 코트 경계(방송 고정 카메라, 프레임 확인값)
RULES = {
    'sample': f'ZA 검수 확정 포인트 중 종료 방식 {CLASSES} 각 {PER_CLASS}개, clip_id 정렬 후 random.Random({SEED}).sample',
    'dense': f'경기 구간 [max(a, e-{DENSE_SECONDS}s), e) 를 {DENSE_STEP}프레임(0.1초) 간격. e = 코트 전체 화면이 끝나는 방송 컷',
    'motion': '원본 30fps 전 프레임, 회색조 1/2 축소, 인접 프레임 절대차 평균을 위 코트(y 90–330)·아래 코트(y 330–738)로 분리. '
              '점수판(왼쪽 아래)·방송 로고(오른쪽 위·아래)·심판석/볼보이 영역(x>1100) 제외, x 150–1100 만 사용',
    'normalize': '각 절반 신호를 그 포인트 경기 구간 중앙값으로 나눔',
    'A_last_swing_peak': '절반별 z = (신호 − 1초 이동 중앙값) / (1.4826·MAD); z ≥ 4 인 국소 최대(0.5초 내 최댓값)를 스윙 후보로, '
                         '활동 종료 시각 이전의 마지막 후보 시각과 그 절반(타구 선수 위치)',
    'B_activity_end': '두 절반 정규화 신호 최댓값을 0.5초 이동 평균한 값이 1.0(구간 중앙값) 이상인 마지막 시각',
    'fallback': 'A 후보가 없으면 null (임의 값으로 채우지 않음)',
}


def sha(b): return hashlib.sha256(b).hexdigest()


def select():
    pts = {p['point_id']: p for p in json.loads(POINTS.read_text())['points']}
    rows = [json.loads(l) for l in VIEW.read_text().splitlines() if l.strip()]
    za = sorted((r for r in rows if r['session_id'] == 'zverev_alcaraz_match_01'), key=lambda r: r['clip_id'])
    rng = random.Random(SEED); out = []
    for c in CLASSES:
        pool = [r for r in za if r['finish_type'] == c]
        out += [(r, pts[r['clip_id']]) for r in rng.sample(pool, PER_CLASS)]
    for r, p in out:
        assert r['window'] == p['window'] and r['video_path'] == p['video_path'], r['clip_id']
    return out


def masks():
    top = np.zeros((H // 2, W // 2), bool); bot = np.zeros_like(top)
    top[90 // 2:NET_Y // 2, 150 // 2:1100 // 2] = True
    bot[NET_Y // 2:, 150 // 2:1100 // 2] = True
    bot[620 // 2:, :280 // 2] = False            # 점수판
    bot[650 // 2:, 1040 // 2:] = False           # 오른쪽 아래 로고
    return top, bot


def read_range(path, a, e, keep_every=None):
    cap = cv2.VideoCapture(str(path)); cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    for i in range(a, e):
        ok, f = cap.read()
        if not ok: raise RuntimeError(f'read fail {path} {i}')
        yield i, f
    cap.release()


def motion(path, a, e):
    top, bot = masks(); prev = None; T, B = [0.0], [0.0]
    for i, f in read_range(path, a, e):
        g = cv2.cvtColor(cv2.resize(f, (W // 2, H // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            d = np.abs(g - prev); T.append(float(d[top].mean())); B.append(float(d[bot].mean()))
        prev = g
    return np.array(T), np.array(B)


def rolling(x, w, fn):
    h = w // 2; return np.array([fn(x[max(0, i - h):i + h + 1]) for i in range(len(x))])


def estimate(T, B, fps, a):
    sig = {'위쪽': T / max(np.median(T), 1e-6), '아래쪽': B / max(np.median(B), 1e-6)}
    both = rolling(np.maximum(sig['위쪽'], sig['아래쪽']), int(0.5 * fps), np.mean)
    act = np.nonzero(both >= 1.0)[0]; end_i = int(act[-1]) if len(act) else len(both) - 1
    cands = []
    for side, s in sig.items():
        base = rolling(s, int(fps), np.median); r = s - base
        mad = 1.4826 * np.median(np.abs(r - np.median(r))) or 1e-6; z = r / mad
        loc = rolling(z, int(0.5 * fps), np.max)
        cands += [(i, side, float(z[i])) for i in range(len(z)) if z[i] >= 4 and z[i] == loc[i] and i <= end_i]
    last = max(cands, key=lambda c: c[0]) if cands else None
    t = lambda i: (a + i) / fps
    return {'A_time_s': round(t(last[0]), 3) if last else None, 'A_side': last[1] if last else None, 'A_z': round(last[2], 2) if last else None,
            'A_candidates': len(cands), 'B_time_s': round(t(end_i), 3)}


def sheet(frames, labels, path, cols=6, tw=320):
    th = int(tw * H / W); pad = 20; rows_ = (len(frames) + cols - 1) // cols
    img = np.full((rows_ * (th + pad), cols * tw, 3), 255, np.uint8)
    for k, (f, lab) in enumerate(zip(frames, labels)):
        r, c = divmod(k, cols); y = r * (th + pad); x = c * tw
        img[y + pad:y + pad + th, x:x + tw] = cv2.resize(f, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.putText(img, lab, (x + 4, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def prepare():
    out = ROOT / 'results/auto_estimates.json'
    if out.exists(): raise SystemExit('이미 고정됨 — 덮어쓰지 않음')
    (ROOT / 'sheets').mkdir(exist_ok=True); (ROOT / 'results').mkdir(exist_ok=True)
    sel = select(); res = {'rules': RULES, 'points': []}
    for r, p in sel:
        a, e = p['window']; fps = p['source_fps']; d0 = max(a, e - int(DENSE_SECONDS * fps))
        fr = [(i, f) for i, f in read_range(p['video_path'], d0, e) if (i - d0) % DENSE_STEP == 0]
        sheet([f for _, f in fr], [f'#{i}  {i / fps:.1f}s  (e{(i - e) / fps:+.1f})' for i, _ in fr], ROOT / f"sheets/{p['point_id']}.jpg")
        T, B = motion(p['video_path'], a, e)
        np.savez_compressed(ROOT / f"results/motion_{p['point_id']}.npz", top=T, bottom=B)
        est = estimate(T, B, fps, a)
        res['points'].append({'point_id': p['point_id'], 'set_id': p['set_id'], 'window': [a, e], 'fps': fps, 'dense_from': d0,
                              'sheet': f"sheets/{p['point_id']}.jpg", 'duration_s': round((e - a) / fps, 2), **est})
        print(p['point_id'], r['finish_type'], est, flush=True)
    res['selection_finish'] = {p['point_id']: r['finish_type'] for r, p in sel}   # 표본 균형 확인용(자동 추정에 쓰지 않음)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    (ROOT / 'results/auto_estimates.sha256').write_text(sha(out.read_bytes()) + '\n')
    with open(ROOT / 'labels_template.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(['point_id', 'set_id', 'last_shot_frame', 'hitter_side(위쪽/아래쪽)', 'end_event_frame(착지·네트·위너 통과)', 'visible(yes/unclear/outside_window)', 'note'])
        for q in sorted(res['points'], key=lambda q: q['point_id']): w.writerow([q['point_id'], q['set_id'], '', '', '', '', ''])


def evaluate(labels_path):
    est = json.loads((ROOT / 'results/auto_estimates.json').read_text())
    assert sha((ROOT / 'results/auto_estimates.json').read_bytes()) == (ROOT / 'results/auto_estimates.sha256').read_text().strip(), '자동 추정 변경됨'
    E = {p['point_id']: p for p in est['points']}
    allrows = list(csv.DictReader(open(labels_path, encoding='utf-8-sig')))
    ck = 'certainty(확실/불확실/판단불가)'
    # v2 양식: '확실' 로 표시된 프레임만 오차 계산에 사용(불확실·판단불가는 확정하지 않고 개수만 보고)
    L = [r for r in allrows if r['last_shot_frame'].strip() and (ck not in r or r[ck].strip() == '확실')]
    certainty_counts = {k: sum((r.get(ck) or '').strip() == k for r in allrows) for k in ('확실', '불확실', '판단불가', '')} if allrows and ck in allrows[0] else None
    rows = []
    for l in L:
        p = E[l['point_id']]; t = int(l['last_shot_frame']) / p['fps']; a, e = p['window']; T = (e - a) / p['fps']
        N = 8 if T <= 5 else 12 if T <= 10 else 16; Hs = T if T <= 5 else min(2.5, T / 4)
        tail_start = e / p['fps'] - Hs
        rows.append({'point_id': l['point_id'], 'finish': est['selection_finish'][l['point_id']], 'label_t': round(t, 3),
                     'hitter': l['hitter_side(위쪽/아래쪽)'], 'cut_minus_last_s': round(e / p['fps'] - t, 2),
                     'A_err_s': None if p['A_time_s'] is None else round(p['A_time_s'] - t, 3), 'A_side_ok': p['A_side'] == l['hitter_side(위쪽/아래쪽)'] if p['A_side'] else None,
                     'B_err_s': round(p['B_time_s'] - t, 3), 'in_variable16_tail': t >= tail_start, 'variable16_frames': N})
    def stat(k):
        v = [abs(r[k]) for r in rows if r[k] is not None]
        return None if not v else {'n': len(v), 'median_abs_s': round(float(np.median(v)), 3), 'within_0.2s': sum(x <= 0.2 for x in v),
                                   'within_0.5s': sum(x <= 0.5 for x in v), 'within_1.0s': sum(x <= 1.0 for x in v)}
    res = {'labels': str(labels_path), 'n_labelled': len(rows), 'certainty_counts': certainty_counts, 'A': stat('A_err_s'), 'B': stat('B_err_s'),
           'A_signed_median': float(np.median([r['A_err_s'] for r in rows if r['A_err_s'] is not None])) if rows else None,
           'B_signed_median': float(np.median([r['B_err_s'] for r in rows])) if rows else None,
           'A_side_correct': sum(bool(r['A_side_ok']) for r in rows), 'cut_minus_last': {'median': float(np.median([r['cut_minus_last_s'] for r in rows])),
           'min': min(r['cut_minus_last_s'] for r in rows), 'max': max(r['cut_minus_last_s'] for r in rows)} if rows else None,
           'last_shot_inside_current_variable16_tail': sum(r['in_variable16_tail'] for r in rows), 'rows': rows}
    name = Path(labels_path).stem
    (ROOT / f'results/eval_{name}.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, ensure_ascii=False, indent=1))
    for r in rows: print(r)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--prepare', action='store_true'); ap.add_argument('--evaluate', action='store_true'); ap.add_argument('--labels')
    a = ap.parse_args()
    prepare() if a.prepare else evaluate(a.labels)
