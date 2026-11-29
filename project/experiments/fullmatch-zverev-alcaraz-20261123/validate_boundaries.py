"""포인트 후보 경계 검증 → confirmed / review / excluded 분류 (규칙은 실행 전 고정, 득점 정보는 쓰지 않음).

신호
 A. 코트 화면 점수: 구간 앞쪽 court_score < 0.9 프레임(세트 소개 그래픽 등)은 경기 구간에서 잘라낸다(trim)
 B. 점수판 시간축(results/sb_timeline.json, v1 판독): 경기 구간 안 점수 변화
    - '안정 변화' = 서로 다른 값이 연속 2회 이상 읽힘(1회 단독 값은 오판독으로 간주)
    - 변화 시각 이후 경기 화면이 3.0초 넘게 이어지면 → 한 구간에 여러 포인트 의심(review)
    - 마지막 3.0초 안의 변화 → 포인트 종료 직후 갱신(정상)
    - v1 은 2세트 3칸 점수판에서 게임 수를 잘못 읽으므로 '포인트 칸 + 게임 칸 문자열' 전체 변화로만 판단(값 해석 안 함)
 C. 연속성: 직전 후보의 마지막 판독 값과 이번 시작 값이 같고, 직전 후보 안에서 갱신이 없었으면 → 리플레이·중복 의심(review)
 D. 프레임 차이(motion MAD)는 점프 컷 위치 후보 제시용(단독으로 경계 확정에 쓰지 않음: S1_P02 점프 컷 배율 3.9 < 정상 구간 최대 8.2)
분류
 confirmed : 시작 점수판 판독 가능 + 구간 안 여러 포인트 신호 없음 + 리플레이 신호 없음
 review    : 위 조건 중 하나라도 불충족 (사유 기록). 임의 분할·확정하지 않음
출력: results/points_final.json, results/boundary_validation.json
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
COURT, TAIL_OK, TRIM_MIN = 0.90, 3.0, 0.0


def stable_runs(reads):
    vals = [(r['t'], tuple(r['state']) if r['state'] else None) for r in reads]
    runs = []
    for t, v in vals:
        if runs and runs[-1]['v'] == v:
            runs[-1]['t1'] = t; runs[-1]['n'] += 1
        else:
            runs.append({'v': v, 't0': t, 't1': t, 'n': 1})
    kept = []
    for r in runs:
        if r['v'] is None or r['n'] < 2:
            continue
        if kept and kept[-1]['v'] == r['v']:      # 판독 실패·단독 오판독으로 끊긴 같은 값은 하나로 합침
            kept[-1]['t1'] = r['t1']; kept[-1]['n'] += r['n']
        else:
            kept.append(dict(r))
    return kept


def main():
    pts = json.loads((ROOT / 'results/points.json').read_text())
    tl = json.loads((ROOT / 'results/sb_timeline.json').read_text())['points']
    # 2세트: v1 이 3칸 점수판을 잘못 읽으므로 같은 프레임의 v2 형식 판독으로 대체 (sb_timeline_v2.py)
    tl.update(json.loads((ROOT / 'results/sb_timeline_v2_set02.json').read_text())['points'])
    probe = {s: np.load(ROOT / f'results/probe_{s}.npz') for s in ('set_01', 'set_02')}
    motion = {s: np.load(ROOT / f'results/motion_{s}.npz')['mad'] for s in ('set_01', 'set_02')}
    out, prev = [], None
    for p in pts['points']:
        pid = p['point_id']; sid = p['set_id']; fps = p['source_fps']; a, e = p['window']
        court = probe[sid]['court']; reasons = []
        a2 = a
        while a2 < e and court[a2] < COURT:
            a2 += 1
        trimmed = round((a2 - a) / fps, 2)
        reads = tl[pid]; play = [r for r in reads if r['phase'] == 'play' and r['frame'] >= a2]; post = [r for r in reads if r['phase'] == 'post']
        runs = stable_runs(play)
        start = runs[0]['v'] if runs else None
        if start is None:
            reasons.append('경기 구간 점수판 판독 불가(경계·연속성 검증 불가)')
        changes = [(runs[k]['t0'], runs[k - 1]['v'], runs[k]['v']) for k in range(1, len(runs))]
        multi = [c for c in changes if (e / fps - c[0]) > TAIL_OK]
        if multi:
            m = motion[sid]; lo = int((multi[0][0] - 3) * fps); hi = int(multi[0][0] * fps)
            seg = m[max(a2 + 1, lo):hi]
            jc = (max(a2 + 1, lo) + int(np.argmax(seg))) / fps if len(seg) else None
            reasons.append(f'경기 구간 안 점수 변화 후 {e / fps - multi[0][0]:.1f}초 경기 지속 → 여러 포인트 의심'
                           f' (변화 {multi[0][1]}→{multi[0][2]} @ {multi[0][0]}s, 프레임 차이 최대 지점 {jc and round(jc, 2)}s)')
        allv = stable_runs(play + post)
        last = allv[-1]['v'] if allv else None
        if prev and start is not None and prev['last'] == start and not prev['updated']:
            reasons.append(f'직전 후보 {prev["pid"]} 와 시작 점수 같고 직전 후보 안 갱신 없음 → 리플레이·중복 의심')
        updated = bool(allv and len({r['v'] for r in allv}) > 1)
        status = 'confirmed' if not reasons else 'review'
        out.append({**p, 'window_original': p['window'], 'window': [a2, e], 'trimmed_leading_seconds': trimmed,
                    'play_seconds': round((e - a2) / fps, 2), 'status': status, 'reasons': reasons,
                    'scoreboard_changes_in_play': changes, 'start_state_v1': start})
        prev = {'pid': pid, 'last': last, 'updated': updated}
    summ = {'candidates': len(out), 'confirmed': sum(o['status'] == 'confirmed' for o in out),
            'review': [(o['point_id'], o['reasons']) for o in out if o['status'] == 'review'],
            'trimmed': [(o['point_id'], o['trimmed_leading_seconds']) for o in out if o['trimmed_leading_seconds'] > 0]}
    (ROOT / 'results/points_final.json').write_text(json.dumps({'settings': __doc__, 'source': 'results/points.json', 'points': out},
                                                                ensure_ascii=False, indent=1, default=list) + '\n')
    (ROOT / 'results/boundary_validation.json').write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=list) + '\n')
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=list))


if __name__ == '__main__':
    main()
