"""/label-af v2 기준 구간 적용 시험 — 임시 라벨 CSV·상태 폴더·구간 메타데이터로 띄운 서버에만 쓴다.
사용법:
  python -I -B tests/test_af_v2.py run   http://127.0.0.1:<임시포트> <임시 labels_af.csv> <임시 label_state> <임시 segments_af.json> <시트 출력.jpg>
  python -I -B tests/test_af_v2.py after http://127.0.0.1:<임시포트> <임시 labels_af.csv> <임시 label_state> <임시 segments_af.json>"""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import csv, io, json, sys, urllib.error, urllib.request
from pathlib import Path

PHASE, BASE, LABELS, STATE, SEG = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
SHEET = Path(sys.argv[6]) if len(sys.argv) > 6 else None
EXP = Path((_WS + '/tennis-commentary/experiments/af-independent-eval-20261125'))
assert not BASE.endswith(':8765'), '실제 서버에는 시험 저장을 하지 않습니다.'
for real, tmp in ((EXP / 'labels/labels_af.csv', LABELS), (EXP / 'segments/segments_af.json', SEG), (EXP / 'label_state', STATE)):
    assert tmp.resolve() != real.resolve(), f'실제 파일 경로입니다: {tmp}'
sys.path.insert(0, str(EXP / 'scripts'))
V2 = json.loads((EXP / 'results/points_af_v2.json').read_text(encoding='utf-8'))['points']
CMP = json.loads((EXP / 'results/segmentation_v1_v2.json').read_text(encoding='utf-8'))['v1_to_v2']
REVIEW14 = ['AF2_S1_P001', 'AF2_S1_P012', 'AF2_S1_P026', 'AF2_S1_P027', 'AF2_S1_P034', 'AF2_S2_P003', 'AF2_S2_P010', 'AF2_S2_P023',
            'AF2_S2_P026', 'AF2_S2_P043', 'AF2_S3_P020', 'AF2_S3_P021', 'AF2_S3_P022', 'AF2_S3_P023']

results = []
def ok(name, cond, info=''):
    results.append((name, bool(cond))); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info and not cond else ''))

def req(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    r = urllib.request.Request(BASE + path, data=data, headers={'Content-Type': 'application/json'} if body is not None else {}, method='POST' if body is not None else 'GET')
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()

def jget(path): s, b = req(path); return s, json.loads(b)
def jpost(path, body): s, b = req(path, body); return s, json.loads(b)
def detail(pid): return jget(f'/api/af/points/{pid}')[1]
def seg(op, pid, **kw): return jpost(f'/api/af/segments/{pid}/{op}', {'point_id': pid, 'segment_revision': detail(pid)['segment_revision'], **kw})
def label(pid, **kw):
    d = detail(pid)
    return jpost(f'/api/af/points/{pid}/save', {'point_id': pid, 'base_revision': d['revision'], 'server': '아래쪽', 'point_winner': '위쪽', 'finish_type': '위너',
                                                 'certainty': '확실', 'out_display': '', 'return_type': '', 'last_hitter': '', 'segment_issue': '', 'reviewer': '시험', 'note': '', **kw})

def decode(pid, t0, t1):
    """서버 영상 주소(HTTP Range)로 [t0, t1] 구간을 순차 디코딩 → (프레임 수, 와이드 코트 비율, 움직임 평균, 대표 프레임)"""
    import cv2, numpy as np
    from segment_af import court_af
    from segment_af_v2 import bands, is_wide
    d = detail(pid); cap = cv2.VideoCapture(BASE + d['video_url']); cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t0 - 3.0) * 1000)
    n = wide = 0; prev = None; mot = []; tiles = []
    while True:
        okf, f = cap.read()
        if not okf:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t < t0:
            continue
        if t > t1:
            break
        g = cv2.cvtColor(cv2.resize(f, (64, 36)), cv2.COLOR_BGR2GRAY).astype(float)
        if prev is not None: mot.append(float(abs(g - prev).mean()))
        prev = g; n += 1; wide += is_wide(court_af(f), *bands(f))
        if len(tiles) < 4 and (not tiles or t - tiles[-1][0] >= (t1 - t0) / 4):
            tiles.append((t, cv2.resize(f, (240, 135))))
    cap.release()
    return n, (wide / n if n else 0), (sum(mot) / len(mot) if mot else 0), tiles


if PHASE == 'run':
    # 1. v2 ID·시간 반영
    s, d = jget('/api/af/points'); live = {p['point_id']: p for p in d['points']}; pr = d['progress']
    ok('목록 125 = points_af_v2.json, ID 순서 동일', [p['point_id'] for p in d['points']] == [q['point_id'] for q in V2], str(len(d['points'])))
    ok('모든 포인트 시작·종료 시간 = v2 파일', all(live[q['point_id']]['start_seconds'] == q['start_seconds'] and live[q['point_id']]['end_seconds'] == q['end_seconds'] for q in V2))
    bad = [q['point_id'] for q in V2 if (lambda x: (x['start_seconds'], x['end_seconds'], x['post_end_seconds'], x['confidence']))(detail(q['point_id']))
           != (q['start_seconds'], q['end_seconds'], q['post_end_seconds'], q['confidence'])]
    ok('상세 API 125개 시작·종료·종료 후·신뢰도 = v2 파일', not bad, str(bad[:5]))
    ok('진행률 분모 119(제외 6), 현재 포인트 125, 기준 구간 v2', pr['total'] == 119 and pr['active_points'] == 125 and pr['auto_excluded'] == 6, str(pr)[:300])
    rv = [p['point_id'] for p in d['points'] if p['segment_status'] == 'review']
    ok('구간 검토 14개 = v2 검토 목록', rv == REVIEW14 and pr['segment_review'] == 14, str(rv))
    ok('v1 ID(AF_S1_P001) 는 없음(404) — v1 파일은 보존만', req('/api/af/points/AF_S1_P001')[0] == 404)
    # 2. 제외 6개: 삭제 안 됨, 열람·라벨 가능
    exc = [p['point_id'] for p in d['points'] if p['confidence'] == 'excluded']
    ok('제외 6개 목록에 남음', len(exc) == 6 and all(detail(x)['segment_state'] == 'active' for x in exc), str(exc))
    # 3. S1_P001 분리 의심 유지(자동 분리 없음)
    p1 = detail('AF2_S1_P001')
    ok('AF2_S1_P001: 분리 의심(strong) 표시, 구간 하나 그대로(2.0–25.2), 자식 없음',
       any(f['code'] == 'SPLIT' and f['level'] == 'strong' for f in p1['segment_flags']) and p1['segment_status'] == 'review'
       and (p1['start_seconds'], p1['end_seconds']) == (2.0, 25.2) and not p1['children'], str(p1['segment_flags'])[:300])
    # 4. 1세트 시작 복원: v2 시작 < v1 시작 − 0.4
    rest = [(r['v1'], r['v2'][0], r['v2_range'][0][0], r['v1_range'][0], r['v2_confidence'][0]) for r in CMP
            if r['v1'].startswith('AF_S1') and r['v2'] and r['v2_range'][0][0] < r['v1_range'][0] - 0.4]
    ok('1세트 시작 복원 16개(실제 경기 15 + 리플레이 제외 1)', len(rest) == 16 and sum(c == 'excluded' for *_, c in rest) == 1, str([(a, c) for a, *_, c in rest]))
    import cv2, numpy as np
    rows = []; fails = []
    for v1, v2id, a2, a1, conf in rest:
        dd = detail(v2id)
        n, wfrac, mot, tiles = decode(v2id, a2, a1)
        good = dd['start_seconds'] == a2 and n >= 10 and (conf == 'excluded' or (wfrac >= 0.9 and mot > 0.1))
        if not good: fails.append((v2id, n, round(wfrac, 2), round(mot, 2)))
        lab = np.full((135, 150, 3), 255, np.uint8)
        cv2.putText(lab, v2id[4:], (3, 30), 0, 0.5, (0, 0, 0), 1); cv2.putText(lab, f'{a2:.1f}->{a1:.1f}', (3, 60), 0, 0.42, (0, 0, 0), 1)
        cv2.putText(lab, f'wide {wfrac:.2f}', (3, 90), 0, 0.42, (0, 120, 0) if wfrac >= 0.9 else (0, 0, 200), 1); cv2.putText(lab, conf, (3, 120), 0, 0.42, (0, 0, 200), 1)
        ims = []
        for t, im in tiles[:4]:
            im = im.copy(); cv2.putText(im, f'{t:.2f}', (3, 14), 0, 0.45, (0, 255, 255), 1); ims.append(im)
        ims += [np.zeros((135, 240, 3), np.uint8)] * (4 - len(ims))
        rows.append(np.hstack([lab] + ims))
    if SHEET: cv2.imwrite(str(SHEET), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 75])
    ok('복원된 앞부분(v2 시작~v1 시작)을 서버 영상 주소로 디코딩: 실제 경기 15개 모두 와이드 코트 ≥ 90%·움직임 있음, API 시작 = v2', not fails, str(fails))
    # 5. 구간 기능(v2 ID)
    s, r = label('AF2_S2_P010'); ok('v2 ID 라벨 저장', s == 200 and r['saved_point_id'] == 'AF2_S2_P010', str(r)[:200])
    d10 = detail('AF2_S2_P010')
    s, r = seg('adjust', 'AF2_S2_P010', start_seconds=round(d10['start_seconds'] - 0.3, 3), end_seconds=d10['end_seconds'])
    ok('시간 조정(v2) → 재검수 필요', s == 200 and detail('AF2_S2_P010')['state'] == 'stale', str(r)[:200])
    s, r = label('AF2_S2_P010'); ok('재검수 저장 → done', s == 200 and r['state'] == 'done')
    p34 = detail('AF2_S1_P034'); at = next(f['at'] for f in p34['segment_flags'] if f['code'] == 'SPLIT')
    s, r = seg('split', 'AF2_S1_P034', at_seconds=round(at, 3), reason='시험')
    ok('분리(v2): AF2_S1_P034 → P034A·P034B', s == 200 and r['created'] == ['AF2_S1_P034A', 'AF2_S1_P034B'], str(r)[:200])
    s, r = seg('merge', 'AF2_S3_P020', with_point_id='AF2_S3_P021')
    ok('병합(v2): AF2_S3_P020 + P021 → P020A', s == 200 and r['created'] == ['AF2_S3_P020A'], str(r)[:200])
    s, r = seg('status', 'AF2_S1_P007', action='include'); ok('제외 구간 포함(include) 가능', s == 200 and jget('/api/af/points')[1]['progress']['total'] == 120)
    s, r = seg('status', 'AF2_S1_P007', action='exclude'); ok('다시 제외 → 분모 119', s == 200 and jget('/api/af/points')[1]['progress']['total'] == 119)
    p = jget('/api/af/points')[1]
    ids = [x['point_id'] for x in p['points']]
    ok('분리·병합 후 분모 119 유지(+1 −1), ID 중복 없음', p['progress']['total'] == 119 and len(ids) == len(set(ids)))
    good, *_ = decode('AF2_S1_P034B', detail('AF2_S1_P034B')['start_seconds'], detail('AF2_S1_P034B')['end_seconds'])
    ok('분리된 포인트(P034B) 서버 영상 디코딩', good > 10)
    # 6. 포인트 아님(제외): 라벨·메모 보존, 진행률·평가 제외, 포함으로 복구
    import subprocess
    s, r = label('AF2_S2_P012', note='메모 보존 확인'); ok('제외 전 라벨+메모 저장', s == 200)
    row_before = [x for x in csv.DictReader(io.StringIO(LABELS.read_text(encoding='utf-8-sig'))) if x['point_id'] == 'AF2_S2_P012'][0]
    pb = jget('/api/af/points')[1]['progress']
    s, r = seg('status', 'AF2_S2_P012', action='exclude', reason='시험: 포인트 아님')
    pa = jget('/api/af/points')[1]['progress']; dx = detail('AF2_S2_P012')
    ok('제외 → 진행률 분모 −1·검수 완료 −1', s == 200 and pa['total'] == pb['total'] - 1 and pa['reviewed'] == pb['reviewed'] - 1, f'{pb["total"]}/{pb["reviewed"]} → {pa["total"]}/{pa["reviewed"]}')
    row_after = [x for x in csv.DictReader(io.StringIO(LABELS.read_text(encoding='utf-8-sig'))) if x['point_id'] == 'AF2_S2_P012'][0]
    ok('제외해도 라벨·메모 CSV 행 그대로', row_after == row_before and dx['labels']['note'] == '메모 보존 확인' and dx['confidence'] == 'manual_excluded')
    chk = lambda: json.loads(subprocess.run([sys.executable, '-B', str(EXP / 'scripts/check_labels_af.py'), str(LABELS), str(SEG), str(EXP / 'results/points_af_v2.json')], capture_output=True, text=True).stdout)
    rep = chk(); ok('평가 대상(eval_point_ids)에서 제외, 제외 라벨로만 집계', 'AF2_S2_P012' not in rep['eval_point_ids'] and 'AF2_S2_P012' in rep['counts']['labeled_excluded'], str(rep['eval_point_ids']))
    s, r = seg('status', 'AF2_S2_P012', action='include'); rep = chk()
    ok('포인트로 포함 → 분모·평가 대상 복구', s == 200 and jget('/api/af/points')[1]['progress']['total'] == pb['total'] and 'AF2_S2_P012' in rep['eval_point_ids'])
    s, r = seg('status', 'AF2_S2_P013', action='exclude'); ok('AF2_S2_P013 제외(재시작 후 유지 확인용)', s == 200)
    p = jget('/api/af/points')[1]; ids = [x['point_id'] for x in p['points']]
    json.dump({'ids': ids, 'progress': p['progress'], 'p10': detail('AF2_S2_P010'), 'csv': LABELS.read_text(encoding='utf-8-sig')},
              open(STATE / 'v2_snapshot.json', 'w'), ensure_ascii=False)
else:
    snap = json.load(open(STATE / 'v2_snapshot.json')); p = jget('/api/af/points')[1]
    ok('재시작 후 목록(분리·병합 결과) 그대로', [x['point_id'] for x in p['points']] == snap['ids'])
    ok('재시작 후 진행률·구간 revision 그대로', p['progress']['total'] == snap['progress']['total'] and p['progress']['segment_revision'] == snap['progress']['segment_revision'] == 8)
    d = detail('AF2_S2_P010'); ok('재시작 후 조정 구간·라벨 그대로', (d['start_seconds'], d['end_seconds'], d['labels'], d['state']) == (snap['p10']['start_seconds'], snap['p10']['end_seconds'], snap['p10']['labels'], 'done'))
    ok('재시작 후 라벨 CSV 그대로', LABELS.read_text(encoding='utf-8-sig') == snap['csv'])
    ok('재시작 후에도 AF2_S1_P001 분리 의심 유지', detail('AF2_S1_P001')['segment_status'] == 'review')
    d13 = detail('AF2_S2_P013'); ok('재시작 후 제외 유지(AF2_S2_P013, 제외 목록에 있음)', d13['confidence'] == 'manual_excluded' and any(x['point_id'] == 'AF2_S2_P013' and x['confidence'] == 'manual_excluded' for x in p['points']))
    d12 = detail('AF2_S2_P012'); ok('재시작 후 포함 복구 유지·메모 그대로(AF2_S2_P012)', d12['confidence'] == 'manual' and d12['labels']['note'] == '메모 보존 확인' and d12['state'] == 'done')
    for path in ('/label-af', '/lastshot', '/match', '/additional', '/', '/api/lastshot/points', '/api/match/points'):
        s, _ = req(path); ok(f'기존 경로 {path} 200', s == 200)
print(json.dumps({'passed': sum(r for _, r in results), 'total': len(results)}))
sys.exit(0 if all(r for _, r in results) else 1)
