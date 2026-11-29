"""연구용 오류 분석 검토 자료(CPU 전용, 모델 추론 없음).
대상: TennisVL 학습(train) 3,113 클립(r1 분할) — 공식 테스트 380·AF 122·검증 340 미사용.
선정: 랠리 길이(짧음 1–2구 / 중간 3–4구 / 긴 5구+) × 득점자(서버 / 리시버) 6칸 × 4 = 24포인트, seed 42,
      경기당 최대 1포인트(경기 편중 방지), 칸 안에서 대회가 겹치지 않게 우선.
오분류: 학습 세트에 대한 저장 추론 기록이 없음 → 예측 열은 '기록 없음'(새 GPU 추론 안 함).
출력: review/index.html, review/end_strips/*.jpg, review/points.json, error_review_form.csv"""
import csv, json, random, re, sys
from collections import defaultdict
from pathlib import Path
import cv2
cv2.setNumThreads(1)

HERE = Path(__file__).resolve().parent.parent; EXP = HERE.parent
R1 = EXP / 'tennisvl-qlora-20261128'; EF = EXP / 'tennisvl-endfocus-20261128'; INT = EXP / 'tennisvl-integration-20261127'
OUT = HERE / 'review'; STRIP = OUT / 'end_strips'; STRIP.mkdir(parents=True, exist_ok=True)

rows = [json.loads(l) for l in open(R1 / 'data/train.jsonl')]
raw = {}
for l in open(INT / 'meta/rallies_train.jsonl'):
    j = json.loads(l); raw[j['video'].split('/')[-1][:-4]] = j['meta']
r1m = json.loads((R1 / 'data/frame_manifest.json').read_text())['clips']
efm = json.loads((EF / 'data/frame_manifest.json').read_text())['clips']
pred_files = sorted(p.name for p in (R1 / 'results/eval').glob('*train*'))   # 학습 세트 추론 기록 탐색

def length_cls(n): return '짧음(1-2구)' if n <= 2 else '중간(3-4구)' if n <= 4 else '긴(5구+)'
def frame_times(m):
    out = []
    for f in m['frames']:
        if isinstance(f, dict) and 't' in f: out.append(round(float(f['t']), 2))
        else:
            s = f['file'] if isinstance(f, dict) else str(f); k = re.findall(r'_(\d{5})\.', s)
            if k: out.append(round(int(k[0]) / m['source_fps'], 2))
    return out

cells = defaultdict(list)
for r in rows:
    t = r['target']; who = '서버' if t['point_winner'] == t['server'] else '리시버'
    cells[(length_cls(t['shot_count']), who)].append(r)
rng = random.Random(42); used_match = set(); picked = []
for key in sorted(cells):
    pool = cells[key][:]; rng.shuffle(pool); tours = set(); got = []
    for strict in (True, False):
        for r in pool:
            if len(got) == 4: break
            tour = raw[r['clip_id']]['match_info']['tournament']
            if r['match_id'] in used_match or r in got or (strict and tour in tours): continue
            got.append(r); used_match.add(r['match_id']); tours.add(tour)
    picked += [(key, r) for r in got]

points = []
for i, (key, r) in enumerate(picked, 1):
    c = r['clip_id']; m = raw[c]; fps = r1m[c]['source_fps']; n = r1m[c]['source_frames']; T = n / fps
    t0 = int(re.findall(r'_(\d+)_(\d+)$', c)[0][0]) / fps
    hits = [round(h['hit_timestamp_second'] - t0, 2) for h in m['rally']]
    bnc = [round(float(h['bounce_timestamp_second']) - t0, 2) if re.fullmatch(r'[0-9.]+', str(h.get('bounce_timestamp_second'))) else None for h in m['rally']]
    last = m['rally'][-1]
    # 종료 확인 스트립: 마지막 타구 -1초 ~ 클립 끝, 0.5초 간격(최대 12장), 마지막 프레임 포함
    lh = hits[-1]; ts = []; t = max(0.0, lh - 1.0)
    while t < T - 1 / fps and len(ts) < 11: ts.append(t); t += 0.5
    ts.append((n - 1) / fps)
    cap = cv2.VideoCapture(str(R1 / 'data/clips' / f'{c}.mp4')); tiles = []
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(n - 1, int(round(t * fps)))); ok, f = cap.read()
        if not ok: continue
        f = cv2.resize(f, (320, int(320 * f.shape[0] / f.shape[1])))
        lab = f'{t:.1f}s ({t - lh:+.1f} vs last hit)' if t < T - 1 / fps else f'{t:.1f}s CLIP END'
        cv2.rectangle(f, (0, 0), (320, 22), (0, 0, 0), -1); cv2.putText(f, lab, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(f)
    rows_img = [cv2.hconcat(tiles[k:k + 6] + [tiles[0] * 0] * (6 - len(tiles[k:k + 6]))) for k in range(0, len(tiles), 6)]
    sp = STRIP / f'{i:02d}.jpg'; cv2.imwrite(str(sp), cv2.vconcat(rows_img), [cv2.IMWRITE_JPEG_QUALITY, 82])
    tg = r['target']
    points.append({'no': i, 'cell': f'{key[0]} / {key[1]} 득점', 'clip_id': c, 'match_id': r['match_id'],
        'tournament': m['match_info']['tournament'], 'video': str(R1 / 'data/clips' / f'{c}.mp4'),
        'gold': tg, 'server_name': r['server_name'], 'returner_name': r['returner_name'], 'winner_name': r['winner_name'],
        'score_before': m['score_state'], 'point_outcome_raw': m['point_outcome'],
        'last_shot_raw': {k: last.get(k) for k in ('type', 'wing', 'technique', 'hitter', 'shot_outcome', 'direction_rough')},
        'clip_len_s': round(T, 2), 'hit_times_s': hits, 'bounce_times_s': bnc, 'last_hit_s': lh,
        'end_minus_last_hit_s': round(T - lh, 2), 'r1_frame_times_s': frame_times(r1m[c]), 'ef_frame_times_s': frame_times(efm[c]),
        'strip': f'end_strips/{i:02d}.jpg', 'commentary_en': r.get('commentary_en'),
        'pred': '기록 없음(학습 세트 저장 추론 없음 — 새 GPU 추론 미실행)'})
(OUT / 'points.json').write_text(json.dumps({'pred_files_found_for_train': pred_files, 'points': points}, ensure_ascii=False, indent=1))

# CSV 양식(Excel 호환 utf-8-sig): 앞쪽은 자동 기입, 뒤쪽 '입력_' 열은 비워 둠
cols = ['no', 'cell', 'clip_id', 'tournament', 'server_name', 'returner_name', 'gold_server', 'gold_point_winner', 'winner_name',
        'gold_shot_count', 'gold_last_shot', 'gold_end_phase', 'raw_last_shot', 'raw_point_outcome', 'clip_len_s', 'last_hit_s', 'end_minus_last_hit_s',
        'model_pred', 'video_path',
        '입력_종료장면포함(Y/N/부분)', '입력_리플레이·클로즈업혼입(Y/N)', '입력_정답라벨의심(Y/N)', '입력_의심필드',
        '입력_오류원인분류', '입력_서버득점편향관련(Y/N/?)', '입력_메모']
with open(HERE / 'error_review_form.csv', 'w', encoding='utf-8-sig', newline='') as fo:
    w = csv.writer(fo); w.writerow(cols)
    for p in points:
        g = p['gold']; ls = p['last_shot_raw']
        w.writerow([p['no'], p['cell'], p['clip_id'], p['tournament'], p['server_name'], p['returner_name'], g['server'], g['point_winner'], p['winner_name'],
                    g['shot_count'], g['last_shot'], g['end_phase'], f"{ls['type']}/{ls['wing']}/{ls['shot_outcome']}", p['point_outcome_raw'],
                    p['clip_len_s'], p['last_hit_s'], p['end_minus_last_hit_s'], '기록 없음', p['video']] + [''] * 7)
print(len(points), 'points; train pred files:', pred_files)
from collections import Counter
print(Counter(p['cell'] for p in points)); print(Counter(p['tournament'] for p in points)); print('matches', len({p['match_id'] for p in points}))
print('end-lasthit min/med/max', sorted(p['end_minus_last_hit_s'] for p in points)[::5])
