"""v3 의 위쪽/아래쪽 → 실제 선수 이름 매핑 (점수판 서브 표시등 + v3 서브 위치). 득점 판별·숫자 OCR 없음.

재사용: scoreboard-winner-za-20261126/sbz3.py 의 scan()(점수판 위치 검출 + 서브 표시 dot_row).
        scan 결과 중 t·present·dot_row 만 쓴다(같은 함수가 계산하는 숫자 글자 배열은 읽지 않음).
규칙(실행 전 고정)
 1. 이름: 경기 설정 파일 row_names {1: 위 줄 선수, 2: 아래 줄 선수}
 2. 서브 표시 줄: 포인트 시작 [start−1, start+2]초, 점수판이 보이는 0.25초 표본의 dot_row
    - 두 줄이 모두 나오면(직전 게임 표시가 남아 있을 수 있음) start 이후 표본만 다시 봄
    - 한 줄만 3표본 이상이면 그 줄, 아니면 판단불가(점수판 없음 / 표시등 없음 / 표시등 충돌)
 3. v3 서브 위치: 저장된 예측 + v3_server_conf.py 확률. p_max < 0.90 이거나 재현 실패면 판단불가
 4. 둘 다 있으면 {서브 위치: 서브 선수, 반대 위치: 상대}. 하나라도 없으면 이름을 확정하지 않음(mapping = None, 사유 기록)
 5. 이웃 포인트 다수결·코트 교대 추정으로 덮어쓰지 않는다
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; EXP = HERE.parent
SBZ = EXP / 'scoreboard-winner-za-20261126'
WIN, MIN_N, P_MIN = (-1.0, 2.0), 3, 0.90
OPP = {'위쪽': '아래쪽', '아래쪽': '위쪽'}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dot_timeline(video_path):
    """영상 → (t, present, dot_row). sbz3.scan 재사용(고정 v3 코드)."""
    sys.path.insert(0, str(SBZ)); import sbz3
    z = sbz3.scan(video_path)
    return {'t': z['t'], 'present': z['present'], 'dot_row': z['dot_row']}


def serve_row(tl, start):
    t, pres, dr = tl['t'], tl['present'], tl['dot_row']
    m = (t >= start + WIN[0]) & (t <= start + WIN[1])
    if not pres[m].any():
        return None, '점수판 없음', {}
    rows = dr[m & pres]; n = {1: int((rows == 1).sum()), 2: int((rows == 2).sum())}
    if n[1] and n[2]:
        rows = dr[m & pres & (t >= start)]; n = {1: int((rows == 1).sum()), 2: int((rows == 2).sum())}
        if n[1] and n[2]:
            return None, '표시등 충돌', n
    r = 1 if n[1] else (2 if n[2] else None)
    if r is None or n[r] < MIN_N:
        return None, '표시등 없음' if r is None else '표시등 표본 부족', n
    return r, None, n


def map_names(row, row_names, v3_side, p_max, reproduced):
    why = []
    if row is None: why.append('서브 표시등 판독 불가')
    if v3_side not in OPP: why.append('v3 서브 위치 없음')
    elif not reproduced: why.append('v3 확률 재현 실패')
    elif p_max < P_MIN: why.append(f'v3 서브 위치 신뢰도 낮음({p_max:.3f})')
    if why:
        return None, why
    server = row_names[str(row)]; other = row_names['2' if row == 1 else '1']
    return {v3_side: server, OPP[v3_side]: other}, []


def predict_za():
    out = HERE / 'results/e1_za_predictions.json'
    if out.exists(): raise FileExistsError(out)
    cfg = json.loads((HERE / 'config/za_match.json').read_text())
    fz = json.loads((SBZ / 'freeze_za_final_v3.json').read_text())
    TL = {}
    for s, v in (('set_01', '1SET'), ('set_02', '2SET')):   # 고정된 sbz3.scan 결과 재사용(해시 확인) — 영상 재판독과 동일 함수 출력
        f = SBZ / f'scan_v3/ZA_{v}.npz'; assert sha(f) == fz['data'][f'scan_v3/ZA_{v}.npz']
        z = np.load(f); TL[s] = {'t': z['t'], 'present': z['present'], 'dot_row': z['dot_row']}
    conf = {json.loads(l)['clip_id']: json.loads(l) for l in (HERE / 'results/v3_server_conf_za.jsonl').read_text().splitlines()}
    pts = json.loads((EXP / 'fullmatch-zverev-alcaraz-20261123/results/points_final.json').read_text())['points']
    pts = sorted([p for p in pts if p['status'] == 'confirmed'], key=lambda p: (p['set_id'], p['window'][0]))
    recs = []
    for p in pts:
        start = p['window'][0] / p['source_fps']; c = conf.get(p['point_id'], {})
        row, rwhy, n = serve_row(TL[p['set_id']], start)
        mp, why = map_names(row, cfg['row_names'], c.get('saved_pred'), c.get('p_max', 0.0), c.get('reproduced', False))
        recs.append({'point_id': p['point_id'], 'set': p['set_id'], 'start': round(start, 3), 'dot_counts': n, 'serve_row': row, 'serve_row_issue': rwhy,
                     'server_name': None if row is None else cfg['row_names'][str(row)], 'v3_server': c.get('saved_pred'), 'v3_p_max': c.get('p_max'),
                     'mapping': mp, 'undecided_reasons': why})
    out.parent.mkdir(exist_ok=True)
    meta = {'rules': __doc__, 'code_sha256': {f: sha(HERE / f) for f in ('serve_name.py', 'v3_server_conf.py', 'config/za_match.json')},
            'inputs_sha256': {'v3_server_conf_za.jsonl': sha(HERE / 'results/v3_server_conf_za.jsonl'), 'sbz3.py': sha(SBZ / 'sbz3.py')}}
    out.write_text(json.dumps({**meta, 'points': recs}, ensure_ascii=False, indent=1) + '\n')
    (HERE / 'results/e1_za_predictions.sha256').write_text(sha(out) + '\n')
    print('saved', len(recs), sum(r['mapping'] is not None for r in recs), sha(out))


if __name__ == '__main__':
    predict_za()
