"""/label-af 구간 수정(시간 조정·분리·병합·확인/제외) 시험 — 임시 라벨 CSV·상태 폴더·구간 메타데이터로 띄운 서버에만 쓴다.
사용법:
  python -I -B tests/test_af_segments.py run   http://127.0.0.1:<임시포트> <임시 labels_af.csv> <임시 label_state> <임시 segments_af.json>
  python -I -B tests/test_af_segments.py after http://127.0.0.1:<임시포트> <임시 labels_af.csv> <임시 label_state> <임시 segments_af.json>
  (after = 서버를 다시 시작한 뒤 수정한 구간·라벨이 유지되는지 확인)"""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import csv, io, json, subprocess, sys, urllib.error, urllib.request
from pathlib import Path

PHASE, BASE, LABELS, STATE, SEG = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
EXP = Path((_WS + '/tennis-commentary/experiments/af-independent-eval-20261125'))
assert not BASE.endswith(':8765'), '실제 서버에는 시험 저장을 하지 않습니다.'
for real, tmp in ((EXP / 'labels/labels_af.csv', LABELS), (EXP / 'segments/segments_af.json', SEG), (EXP / 'label_state', STATE)):
    assert tmp.resolve() != real.resolve(), f'실제 파일 경로입니다: {tmp}'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from af_label_store import AFLabelStore  # noqa: E402

results = []
def ok(name, cond, info=''):
    results.append((name, bool(cond))); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info and not cond else ''))

def req(path, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    h = {'Content-Type': 'application/json'} if body is not None else {}; h.update(headers or {})
    r = urllib.request.Request(BASE + path, data=data, headers=h, method='POST' if body is not None else 'GET')
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()

def jget(path): s, b = req(path); return s, json.loads(b)
def jpost(path, body): s, b = req(path, body); return s, json.loads(b)
def rows(): return {r['point_id']: r for r in csv.DictReader(io.StringIO(LABELS.read_text(encoding='utf-8-sig')))} if LABELS.exists() else {}
def detail(pid): return jget(f'/api/af/points/{pid}')[1]
def seg(op, pid, **kw):
    d = detail(pid)
    return jpost(f'/api/af/segments/{pid}/{op}', {'point_id': pid, 'segment_revision': d['segment_revision'], **kw})
def label(pid, **kw):
    d = detail(pid)
    body = {'point_id': pid, 'base_revision': d['revision'], 'server': '아래쪽', 'point_winner': '아래쪽', 'finish_type': '서브 에이스',
            'certainty': '확실', 'out_display': '', 'return_type': '', 'last_hitter': '', 'segment_issue': '', 'reviewer': '시험', 'note': '시험 라벨', **kw}
    return jpost(f'/api/af/points/{pid}/save', body)


def play_check(pid):
    """포인트 1개를 서버 영상 주소(HTTP Range)로 실제 디코딩: 시작 위치로 이동해 구간 끝까지 프레임을 읽는다."""
    import cv2
    d = detail(pid)
    cap = cv2.VideoCapture(BASE + d['video_url'])
    if not cap.isOpened():
        return False, 'open 실패'
    cap.set(cv2.CAP_PROP_POS_MSEC, d['start_seconds'] * 1000)
    n, first, last, shape = 0, None, None, None
    while True:
        okf, f = cap.read()
        if not okf:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        first = t if first is None else first; last = t; shape = f.shape; n += 1
        if t >= d['end_seconds']:
            break
    cap.release()
    good = n > 0 and abs(first - d['start_seconds']) < 0.6 and last >= d['end_seconds'] - 0.1 and shape[0] > 1000
    return good, f'frames {n}, {first}–{last}, shape {shape}, 구간 {d["start_seconds"]}–{d["end_seconds"]}'


if PHASE == 'run':
    # 0. 초기 상태
    s, d = jget('/api/af/points'); pr = d['progress']
    ok('초기: 현재 포인트 124(진행률 분모 119), 구간 revision 0, 구간 파일 없음', len(d['points']) == 124 and pr['total'] == 119 and pr['segment_revision'] == 0 and not SEG.exists(), str(pr)[:300])
    ok('분리 의심 4(점수 변경 3 + 점수판 등장 S1_P014) · 병합 의심 3쌍(6개) 표시, 자동 변경 없음', pr['split_suspect'] == 4 and pr['merge_suspect'] == 6, f'{pr["split_suspect"]}/{pr["merge_suspect"]}')
    d33 = detail('AF_S1_P033')
    ok('S1_P033: 점수 변경 뒤 계속 → 분리 의심(strong), 구간 검토', any(f['code'] == 'SPLIT' and f['level'] == 'strong' for f in d33['segment_flags']) and d33['segment_status'] == 'review')
    d12 = detail('AF_S1_P012')
    ok('S1_P012(29초, 점수 변화 없음 — 폴트·두 번째 서브 포함 가능): 분리 의심 아님', not any(f['code'] == 'SPLIT' for f in d12['segment_flags']))
    d21 = detail('AF_S1_P021')
    ok('끝 무렵 점수 변경(S1_P021)은 정상(info)으로만 표시', any(f['code'] == 'SCORE' and f['level'] == 'info' for f in d21['segment_flags']) and not any(f['level'] == 'strong' for f in d21['segment_flags']))
    # 1. 포인트 1개 실제 재생(HTTP Range 경유 디코딩)
    good, info = play_check('AF_S2_P010'); ok('포인트 1개(S2_P010) 서버 영상 주소로 시작~끝 프레임 디코딩', good, info)
    # 2. 라벨 먼저 저장(영향 확인용)
    for pid in ('AF_S2_P010', 'AF_S1_P033', 'AF_S1_P007'):
        s, r = label(pid); ok(f'라벨 저장 {pid}', s == 200 and r['saved_point_id'] == pid, str(r)[:200])
    before_rows = rows(); before_bytes = LABELS.read_bytes()
    # 3. 시간 조정: 잘못된 요청 거부
    d = detail('AF_S2_P010'); nxt = d['neighbors']['next']; prv = d['neighbors']['prev']
    s, r = seg('adjust', 'AF_S2_P010', start_seconds=d['start_seconds'], end_seconds=nxt['start_seconds'] + 1.0)
    ok('시간 조정: 다음 구간과 겹치면 거부(400)', s == 400 and nxt['point_id'] in r['error'], str(r))
    s, r = seg('adjust', 'AF_S2_P010', start_seconds=d['start_seconds'], end_seconds=d['start_seconds'] + 0.5)
    ok('시간 조정: 1초 미만 거부(400)', s == 400)
    s, r = jpost('/api/af/segments/AF_S2_P010/adjust', {'point_id': 'AF_S2_P011', 'segment_revision': 0, 'start_seconds': 1, 'end_seconds': 5})
    ok('시간 조정: 본문 ID ≠ 주소 ID 거부(400)', s == 400)
    s, r = jpost('/api/af/segments/AF_S2_P010/adjust', {'point_id': 'AF_S2_P010', 'segment_revision': 7, 'start_seconds': 1, 'end_seconds': 5})
    ok('시간 조정: 오래된 segment_revision 거부(409)', s == 409)
    s, r = seg('adjust', 'AF_S2_P010', start_seconds=d['start_seconds'], end_seconds=99999.0)
    ok('시간 조정: 영상 길이 초과 거부(400)', s == 400)
    ok('거부된 요청은 구간 파일을 만들지 않음', not SEG.exists())
    # 4. 시간 조정 성공 → 라벨 그대로 + 재검수 필요
    ns, ne = round(d['start_seconds'] - 0.8, 3), round(d['end_seconds'] + 0.6, 3)
    if prv: ns = max(ns, round(prv['end_seconds'] + 0.01, 3))
    s, r = seg('adjust', 'AF_S2_P010', start_seconds=ns, end_seconds=ne)
    ok('시간 조정 저장 200, revision 1, 재검수 라벨 표시', s == 200 and r['segment_revision'] == 1 and r['stale_labels'] == ['AF_S2_P010'], str(r)[:300])
    d2 = detail('AF_S2_P010')
    ok('조정 후 구간 반영·ID 유지·origin adjusted·자동 분할 원래 값 보존', d2['start_seconds'] == ns and d2['end_seconds'] == ne and d2['origin'] == 'adjusted' and d2['auto_start_seconds'] == d['start_seconds'])
    ok('조정 후 라벨 상태 stale(재검수 필요), 라벨 값 그대로', d2['state'] == 'stale' and d2['labels']['finish_type'] == '서브 에이스')
    ok('라벨 CSV 는 구간 수정으로 바뀌지 않음(바이트 동일)', LABELS.read_bytes() == before_bytes)
    s, p = jget('/api/af/points'); ok('진행률: 재검수 라벨은 완료로 세지 않음(3→2, stale 1)', p['progress']['reviewed'] == 2 and p['progress']['stale'] == 1, str(p['progress'])[:200])
    s, r = label('AF_S2_P010'); ok('재검수 저장 → 상태 done, CSV 행 구간이 새 구간으로', s == 200 and r['state'] == 'done' and rows()['AF_S2_P010']['start_seconds'] == f'{ns:.3f}')
    good, info = play_check('AF_S2_P010'); ok('조정한 구간도 시작~끝 디코딩', good, info)
    # 5. 분리
    d33 = detail('AF_S1_P033'); at = next(f['at'] for f in d33['segment_flags'] if f['code'] == 'SPLIT')
    s, r = seg('split', 'AF_S1_P033', at_seconds=round(d33['start_seconds'] + 0.4, 3)); ok('분리: 시작 1초 이내 위치 거부(400)', s == 400)
    total0 = jget('/api/af/points')[1]['progress']['total']
    s, r = seg('split', 'AF_S1_P033', at_seconds=round(at - 0.5, 3), reason='듀스·애드 코트 서브가 이어짐(시험)')
    ok('분리 200: 새 ID P033A·P033B, 원래 ID 대체됨', s == 200 and r['created'] == ['AF_S1_P033A', 'AF_S1_P033B'] and r['retired'] == ['AF_S1_P033'] and r['retired_labels'] == ['AF_S1_P033'], str(r)[:300])
    a, b = detail('AF_S1_P033A'), detail('AF_S1_P033B')
    ok('분리 구간 경계: 앞 끝 = 뒤 시작 = 분리 시각, 원래 범위 유지', a['start_seconds'] == d33['start_seconds'] and a['end_seconds'] == b['start_seconds'] == round(at - 0.5, 3) and b['end_seconds'] == d33['end_seconds'])
    ok('새 포인트는 재라벨 필요(이전 라벨 자동 복사 안 함)', a['state'] == 'relabel' and a['labels']['finish_type'] == '' and a['relabel_from'] == ['AF_S1_P033'])
    old = detail('AF_S1_P033'); ok('원래 ID 조회 가능(대체됨), 라벨 보존', old['segment_state'] == 'retired' and old['labels']['finish_type'] == '서브 에이스' and old['children'] == ['AF_S1_P033A', 'AF_S1_P033B'])
    s, r = label('AF_S1_P033'); ok('대체된 ID 에 라벨 저장 거부(409)', s == 409)
    s, r = seg('split', 'AF_S1_P033', at_seconds=at); ok('대체된 ID 재분리 거부(409)', s == 409)
    p = jget('/api/af/points')[1]
    ok('분리 후 진행률 분모 +1, 대체 1(라벨 보존 1)', p['progress']['total'] == total0 + 1 and p['progress']['retired'] == 1 and p['progress']['retired_labeled'] == 1, str(p['progress'])[:200])
    ok('CSV 에 원래 ID 라벨 행 그대로', rows()['AF_S1_P033'] == before_rows['AF_S1_P033'])
    good, info = play_check('AF_S1_P033B'); ok('분리된 뒤 포인트(P033B) 시작~끝 디코딩', good, info)
    # 6. 병합
    s, r = seg('merge', 'AF_S1_P007', with_point_id='AF_S1_P009'); ok('병합: 이웃이 아닌 구간 거부(400)', s == 400)
    s, r = seg('merge', 'AF_S1_P007', with_point_id='AF_S2_P001'); ok('병합: 다른 세트 거부(400)', s == 400)
    d7, d8 = detail('AF_S1_P007'), detail('AF_S1_P008')
    s, r = seg('merge', 'AF_S1_P008', with_point_id='AF_S1_P007')
    ok('병합 200: 새 ID P007A, 두 ID 대체됨', s == 200 and r['created'] == ['AF_S1_P007A'] and sorted(r['retired']) == ['AF_S1_P007', 'AF_S1_P008'] and r['retired_labels'] == ['AF_S1_P007'], str(r)[:300])
    m = detail('AF_S1_P007A')
    ok('병합 구간 = 앞 시작 ~ 뒤 끝, origin merge, parents 2', m['start_seconds'] == d7['start_seconds'] and m['end_seconds'] == d8['end_seconds'] and m['parents'] == ['AF_S1_P007', 'AF_S1_P008'] and m['state'] == 'relabel')
    p2 = jget('/api/af/points')[1]
    ok('병합 후 분모 −1', p2['progress']['total'] == p['progress']['total'] - 1)
    # 7. 같은 기준 ID 다시 분리해도 ID 재사용 안 함
    s, r = seg('split', 'AF_S1_P033A', at_seconds=round((a['start_seconds'] + a['end_seconds']) / 2, 3))
    ok('재분리 시 새 ID(P033C·P033D) — 기존 ID 재사용 없음', s == 200 and r['created'] == ['AF_S1_P033C', 'AF_S1_P033D'], str(r)[:200])
    ids = [x['point_id'] for x in jget('/api/af/points')[1]['points']]; ok('전체 ID 중복 없음(현재+대체)', len(ids) == len(set(ids)))
    # 8. 확인·제외·포함
    s, r = seg('status', 'AF_S1_P006', action='confirm'); ok('구간 정상 확인 → manual, 검토 목록에서 빠짐', s == 200 and detail('AF_S1_P006')['segment_status'] == 'confirmed')
    t0 = jget('/api/af/points')[1]['progress']['total']
    s, r = seg('status', 'AF_S1_P024', action='exclude'); t1 = jget('/api/af/points')[1]['progress']['total']
    ok('포인트 아님(제외) → 분모 −1', s == 200 and t1 == t0 - 1)
    s, r = seg('status', 'AF_S1_P024', action='include'); ok('다시 포함 → 분모 원복', s == 200 and jget('/api/af/points')[1]['progress']['total'] == t0)
    s, r = seg('status', 'AF_S1_P006', action='confirm'); ok('같은 상태 반복 거부(400)', s == 400)
    # 9. 이력·백업·원본 불변
    hist = (SEG.parent / 'segment_history.jsonl').read_text().splitlines()
    ok('구간 이력 7줄(조정·분리·병합·재분리·확인·제외·포함), 전후 기록', len(hist) == 7 and all('before' in json.loads(h) and 'after' in json.loads(h) for h in hist))
    ok('구간 파일 백업(쓰기 전 이전 판) 6개', len(list((SEG.parent / 'backups').glob('segments_af-r*.json'))) == 6)
    sha = (EXP / 'results/points_af.sha256').read_text().split()[0]
    import hashlib; ok('자동 분할 결과 points_af.json 불변(고정 해시)', hashlib.sha256((EXP / 'results/points_af.json').read_bytes()).hexdigest() == sha)
    # 10. 새로고침(재조회) 유지 + 파일에서 새로 읽기(재시작과 같음)
    st = AFLabelStore(EXP, LABELS, STATE, segments_path=SEG, points_file=EXP / 'results/points_af.json')   # 이 시험은 v1 기준(서버 --af-points 와 같게)
    live = jget('/api/af/points')[1]
    ok('새로고침 후 목록·진행률 유지', [x['point_id'] for x in live['points']] == [x['point_id'] for x in st.list_points()] and live['progress']['total'] == st.progress()['total'])
    # 11. 라벨 검사 스크립트: 대체 라벨은 평가 제외
    out = subprocess.run([sys.executable, '-B', str(EXP / 'scripts/check_labels_af.py'), str(LABELS), str(SEG), str(EXP / 'results/points_af.json')], capture_output=True, text=True)
    rep = json.loads(out.stdout)
    ok('라벨 검사: 오류 없음, 평가 대상 = S2_P010 만, 보존 라벨 2개는 평가 제외', rep['ok'] and rep['eval_point_ids'] == ['AF_S2_P010'] and sorted(rep['counts']['retired_labeled(보존·평가 제외)']) == ['AF_S1_P007', 'AF_S1_P033'], out.stdout[-600:])
    json.dump({'ids': [x['point_id'] for x in live['points']], 'progress': live['progress'], 'S2_P010': detail('AF_S2_P010'),
               'csv': LABELS.read_text(encoding='utf-8-sig')}, open(STATE / 'test_snapshot.json', 'w'), ensure_ascii=False)
else:
    snap = json.load(open(STATE / 'test_snapshot.json'))
    live = jget('/api/af/points')[1]
    ok('서버 재시작 후 포인트 목록(분리·병합 결과) 그대로', [x['point_id'] for x in live['points']] == snap['ids'])
    ok('서버 재시작 후 진행률·구간 revision 그대로', live['progress']['total'] == snap['progress']['total'] and live['progress']['segment_revision'] == snap['progress']['segment_revision'] == 7)
    d = detail('AF_S2_P010'); ok('서버 재시작 후 조정 구간·라벨 그대로', (d['start_seconds'], d['end_seconds'], d['labels']) == (snap['S2_P010']['start_seconds'], snap['S2_P010']['end_seconds'], snap['S2_P010']['labels']) and d['state'] == 'done')
    ok('서버 재시작 후 라벨 CSV 그대로', LABELS.read_text(encoding='utf-8-sig') == snap['csv'])
    good, info = play_check('AF_S1_P007A'); ok('재시작 후 병합 포인트(P007A) 시작~끝 디코딩', good, info)
    for path in ('/label-af', '/lastshot', '/match', '/additional', '/', '/api/lastshot/points'):
        s, _ = req(path); ok(f'기존 경로 {path} 200', s == 200)
print(json.dumps({'passed': sum(r for _, r in results), 'total': len(results)}))
sys.exit(0 if all(r for _, r in results) else 1)
