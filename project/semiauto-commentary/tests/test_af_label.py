"""/label-af 기능 시험 — 임시 라벨 CSV·상태 폴더로 띄운 서버에만 쓴다(실제 8765 서버·실제 labels_af.csv 사용 금지).
사용법: python -I -B tests/test_af_label.py http://127.0.0.1:<임시포트> <임시 labels_af.csv 경로> <임시 label_state 폴더>"""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import csv, io, json, sys, urllib.error, urllib.request
from pathlib import Path

BASE, LABELS, STATE = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
assert not BASE.endswith(':8765'), '실제 서버에는 시험 저장을 하지 않습니다.'
REAL = Path((_WS + '/tennis-commentary/experiments/af-independent-eval-20261125/labels/labels_af.csv'))
assert LABELS.resolve() != REAL.resolve(), '실제 라벨 파일 경로입니다.'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from af_label_store import AFLabelStore, consistency_warnings  # noqa: E402

results = []
def ok(name, cond, info=''):
    results.append((name, bool(cond))); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info and not cond else ''))

def req(path, body=None, headers=None, method=None):
    data = None if body is None else json.dumps(body).encode()
    h = {'Content-Type': 'application/json'} if body is not None else {}
    h.update(headers or {})
    r = urllib.request.Request(BASE + path, data=data, headers=h, method=method or ('POST' if body is not None else 'GET'))
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            raw = resp.read(); return resp.status, resp.headers, raw
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()

def jget(path): s, _, b = req(path); return s, json.loads(b)
def jpost(path, body): s, _, b = req(path, body); return s, json.loads(b)
def csv_rows(): return {r['point_id']: r for r in csv.DictReader(io.StringIO(LABELS.read_text(encoding='utf-8-sig')))} if LABELS.exists() else {}

# 1. 페이지·자산
s, h, b = req('/label-af'); ok('페이지 /label-af 200', s == 200 and 'label_af.js' in b.decode())
s, h, b = req('/assets/label_af.js'); ok('자산 label_af.js 200', s == 200 and b'/api/af/points' in b)
ok('화면 코드에 예측·추론 경로 없음', all(w not in b.decode() for w in ('predict', 'inference', '/api/match/', 'video_predictions')))
# 2. 영상 Range 재생
for k in ('S1', 'S2', 'S3'):
    s, h, b = req(f'/af-video/{k}', headers={'Range': 'bytes=0-1023'})
    ok(f'영상 {k} Range 206 video/mp4', s == 206 and h.get('Content-Type') == 'video/mp4' and len(b) == 1024 and b[4:8] == b'ftyp')
s, h, b = req('/af-video/S1', headers={'Range': 'bytes=200000000-200000999'}); ok('영상 중간 위치 Range(탐색) 206', s == 206 and len(b) == 1000)
s, _, _ = req('/af-video/S4'); ok('없는 세트 영상 404', s == 404)
# 3. 목록·진행률
s, d = jget('/api/af/points'); pts = d['points']; pr = d['progress']
ok('목록 124 후보, 진행률 분모 119(자동 제외 5)', len(pts) == 124 and pr['total'] == 119 and pr['auto_excluded'] == 5 and pr['reviewed'] == 0, str(pr))
ok('포인트 ID 형식 AF_S{n}_P{nnn}', all(__import__('re').fullmatch(r'AF_S[1-3]_P\d{3}', p['point_id']) for p in pts))
ok('세트별 분모 합 = 119', sum(b['total'] for b in pr['by_set'].values()) == 119)
target = next(p['point_id'] for p in pts if p['confidence'] == 'high' and p['set_key'] == 'S2')
s, det = jget(f'/api/af/points/{target}'); ok('상세 200, 라벨 비어 있음, 예측 키 없음', s == 200 and det['state'] == 'not_started' and not any('pred' in k for k in det))
# 4. 저장
body = {'point_id': target, 'base_revision': det['revision'], 'server': '아래쪽', 'point_winner': '위쪽', 'finish_type': '위너', 'certainty': '확실',
        'out_display': 'no', 'return_type': '', 'last_hitter': '위쪽', 'segment_issue': '정상', 'reviewer': '시험', 'note': '시험 저장'}
s, r = jpost(f'/api/af/points/{target}/save', body)
ok('저장 200 + 저장 ID 일치', s == 200 and r.get('saved_point_id') == target and r['point_id'] == target, str(r)[:200])
ok('상위 그룹 자동 계산(위너→랠리 종료)', r.get('end_phase') == '랠리 종료')
row = csv_rows().get(target, {})
ok('CSV 행 = 화면 값', all(row.get(k) == body[k] for k in ('server', 'point_winner', 'finish_type', 'certainty', 'out_display', 'last_hitter', 'segment_issue', 'note')) and row.get('end_phase') == '랠리 종료', str(row))
ok('다른 행은 비어 있음', all(not v['certainty'] for k, v in csv_rows().items() if k != target))
# 5. 새로고침(재조회)·서버 재시작(새 저장소 인스턴스) 후 값 유지
s, again = jget(f'/api/af/points/{target}'); ok('재조회 값 유지·검수 완료 상태', again['labels']['finish_type'] == '위너' and again['state'] == 'done' and again['revision'] == 1)
EXPD = Path((_WS + '/tennis-commentary/experiments/af-independent-eval-20261125'))
PTS = EXPD / ('results/points_af_v2.json' if pts[0]['point_id'].startswith('AF2_') else 'results/points_af.json')   # 서버와 같은 기준 구간
st2 = AFLabelStore(EXPD, LABELS, STATE, points_file=PTS, segments_path=STATE / 'no_segment_edits.json')   # 실제 segments_af.json 은 읽지 않음(이 시험은 구간 수정 없음)
ok('재시작(파일에서 다시 읽기) 후 값 유지', st2.detail(target)['labels'] == again['labels'])
# 6. 잘못된 ID 저장 방지
before = LABELS.read_bytes()
other = next(p['point_id'] for p in pts if p['point_id'] != target and p['point_id'][:-1] == target[:-1]) if any(p['point_id'] != target and p['point_id'][:-1] == target[:-1] for p in pts) else pts[0]['point_id']
s, r = jpost(f'/api/af/points/{other}/save', {**body, 'base_revision': 0})   # 본문 ID(target) ≠ 주소 ID(other)
ok('본문 ID ≠ 주소 ID → 400, 파일 불변', s == 400 and LABELS.read_bytes() == before, str(r))
s, r = jpost('/api/af/points/AF_S2_P999/save', {**body, 'point_id': 'AF_S2_P999', 'base_revision': 0}); ok('없는 ID → 404', s == 404 and LABELS.read_bytes() == before)
s, r = jpost('/api/af/points/ZA_S2_P14/save', {**body, 'point_id': 'ZA_S2_P14', 'base_revision': 0}); ok('ZA 형식 ID → 거부(405)', s == 405 and LABELS.read_bytes() == before)
s, r = jpost(f'/api/af/points/{target}/save', {k: v for k, v in body.items() if k != 'point_id'} | {'base_revision': 1}); ok('본문 ID 누락 → 400', s == 400 and LABELS.read_bytes() == before)
# 7. 충돌·검증
s, r = jpost(f'/api/af/points/{target}/save', {**body, 'base_revision': 0}); ok('오래된 revision → 409', s == 409 and LABELS.read_bytes() == before)
s, r = jpost(f'/api/af/points/{target}/save', {**body, 'base_revision': 1, 'finish_type': '판단불가'}); ok('확실 + 판단불가 → 400', s == 400 and LABELS.read_bytes() == before)
s, r = jpost(f'/api/af/points/{target}/save', {**body, 'base_revision': 1, 'server': ''}); ok('필수 누락 → 400', s == 400 and LABELS.read_bytes() == before)
s, r = jpost(f'/api/af/points/{target}/save', {**body, 'base_revision': 1, 'finish_type': '득점'}); ok('허용 외 값 → 400', s == 400)
s, r = jpost(f'/api/af/points/{target}/save', {**body, 'base_revision': 1, 'model_pred': 'x'}); ok('허용 외 키 → 400', s == 400)
s, h, b = req(f'/api/af/points/{target}/save', body, headers={'Origin': 'http://evil.example'}); ok('다른 출처 저장 거부 403', s == 403)
# 8. 수정 저장 + 판단불가 허용 + 경고(저장은 됨, 값은 그대로)
s, r = jpost(f'/api/af/points/{target}/save', {**body, 'base_revision': 1, 'finish_type': '서브 에이스', 'point_winner': '위쪽', 'last_hitter': '', 'certainty': '불확실'})
ok('수정 저장 200 + 모순 경고(에이스인데 득점≠서버)', s == 200 and r['revision'] == 2 and any('서브 선수' in w for w in r['warnings']) and r['labels']['point_winner'] == '위쪽', str(r.get('warnings')))
ok('불확실 상태 반영', r['state'] == 'uncertain')
s, r = jpost(f'/api/af/points/{target}/save', {**body, 'base_revision': 2, 'server': '판단불가', 'point_winner': '판단불가', 'finish_type': '판단불가', 'certainty': '판단불가', 'out_display': '', 'last_hitter': '', 'segment_issue': ''})
ok('모두 판단불가 저장 허용', s == 200 and r['state'] == 'undecidable' and r['end_phase'] == '')
s, d = jget('/api/af/points'); ok('진행률 1/119, 판단불가 1', d['progress']['reviewed'] == 1 and d['progress']['undecidable'] == 1)
# 9. 백업·이력
ok('백업 파일 생성', len(list((STATE / 'backups').glob('labels_af-*.csv'))) >= 2)
ok('이력 3줄', len((STATE / 'history.jsonl').read_text().splitlines()) == 3)
# 10. 메모 경고: 명시적 지정만, 애매한 표현은 경고 안 함
base = {'server': '아래쪽', 'point_winner': '아래쪽', 'finish_type': '위너', 'last_hitter': '', 'return_type': '', 'out_display': '', 'segment_issue': '', 'certainty': '확실'}
ok('메모 "종료 방식: 아웃" ↔ 위너 → 경고', any('메모' in w for w in consistency_warnings({**base, 'note': '종료 방식: 아웃'})))
ok('메모 "아웃 같음" → 경고 없음', not any('메모' in w for w in consistency_warnings({**base, 'note': '아웃 같음, 다시 볼 것'})))
ok('메모 "아웃 아님" → 경고 없음', not any('메모' in w for w in consistency_warnings({**base, 'note': '종료 방식: 아웃 아님'})))
ok('메모 "상대 아웃 판정에 챌린지" → 경고 없음', not any('메모' in w for w in consistency_warnings({**base, 'note': '상대 아웃 판정에 챌린지 후 위너 인정'})))
ok('메모 "네트 실수로 수정" ↔ 위너 → 경고', any('메모' in w for w in consistency_warnings({**base, 'note': '네트 실수로 수정함'})))
ok('DF 득점=서버 → 경고', any('더블폴트' in w for w in consistency_warnings({**base, 'finish_type': '더블폴트', 'note': ''})))
ok('아웃인데 마지막 타구자 득점 → 경고', any('마지막 타구' in w for w in consistency_warnings({**base, 'finish_type': '아웃', 'last_hitter': '아래쪽', 'note': ''})))
ok('판단불가 항목은 검사 안 함', consistency_warnings({**base, 'point_winner': '판단불가', 'finish_type': '서브 에이스', 'note': ''}) == [])
# 11. 기존 화면 유지
for path, code in (('/lastshot', 200), ('/api/lastshot/points', 200), ('/match', 200), ('/api/match/points', 200), ('/additional', 200), ('/', 200), ('/api/health', 200)):
    s, _, _ = req(path); ok(f'기존 경로 {path} {code}', s == code)
s, h, b = req('/match-video/set_01', headers={'Range': 'bytes=0-1023'}); ok('기존 /match-video Range 206', s == 206)
s, h, b = req('/lastshot-video/ZA_S2_P08', headers={'Range': 'bytes=0-1023'}); ok('기존 /lastshot-video Range 206', s == 206)
s, d = jget('/api/lastshot/points'); ok('기존 lastshot 진행 24/24 그대로', d['progress']['reviewed'] == 24)
print(json.dumps({'passed': sum(r for _, r in results), 'total': len(results)}))
sys.exit(0 if all(r for _, r in results) else 1)
