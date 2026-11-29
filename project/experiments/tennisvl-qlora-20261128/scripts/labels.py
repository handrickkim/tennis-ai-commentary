"""TennisVL 원시 메타데이터 → 신규 학습 목표 5항목(신뢰 가능한 필드만). 임의 라벨 생성 없음.

목표(JSON 순서 고정):
  server      : '위쪽'/'아래쪽'  ← rally[0].hitter_pos_xy y<0 → 위쪽 (court_coordinate: axis_y positive is near). 육안 24/24 확인
  shot_count  : 정수(1–12, 12 이상은 12)  ← len(rally)
  last_shot   : '서브'/'포핸드'/'백핸드'  ← 마지막 타구 type(serve) 또는 wing
  end_phase   : '서브 종료'/'랠리 종료'  ← 1구 종료(에이스·더블폴트) 또는 2구째 리턴 실수 = 서브 종료, 나머지 = 랠리 종료
                (기존 6종의 서브 에이스·서비스 위너·더블폴트 = 서브 종료와 같은 정의)
  point_winner: '위쪽'/'아래쪽'  ← 마지막 타구 winner → 친 선수, error → 상대
제외(일관성 검사 실패 = 라벨 충돌/불확실): 아래 reasons 참고."""
from __future__ import annotations

KEYS = ('server', 'shot_count', 'last_shot', 'end_phase', 'point_winner')
SHOT_CAP = 12


def target(m):
    """m: 원시 metadata dict → (target dict 또는 None, 제외 사유 또는 None)."""
    r = m.get('rally') or []; ss = m.get('score_state') or {}; po = m.get('point_outcome')
    S, Rt = ss.get('server'), ss.get('returner')
    if not r or not po: return None, 'no_rally_or_outcome'
    first, last = r[0], r[-1]
    if len(r) == 1 and first['type'] == 'first serve' and first['shot_outcome'] != 'winner':
        return None, 'first_serve_fault_clip'
    if first['type'] not in ('first serve', 'second serve'): return None, 'first_shot_not_serve'
    if first['hitter'] != S: return None, 'serve_hitter_not_server'
    if {S, Rt} != {first['hitter'], (r[1]['hitter'] if len(r) > 1 else Rt)}: return None, 'players_mismatch'
    if any(sh['hitter'] == r[i - 1]['hitter'] for i, sh in enumerate(r) if i): return None, 'hitters_not_alternating'
    if any(sh['type'] in ('first serve', 'second serve') for sh in r[1:]): return None, 'serve_inside_rally'
    if any(sh['shot_outcome'] != 'in' for sh in r[:-1]): return None, 'non_final_shot_not_in'
    if last['shot_outcome'] not in ('winner', 'forced-error', 'unforced-error'): return None, 'last_outcome_unknown'
    xy = first.get('hitter_pos_xy')
    if not xy or abs(xy[1]) < 9.0: return None, 'serve_position_not_near_baseline'
    srv = '위쪽' if xy[1] < 0 else '아래쪽'; opp = '아래쪽' if srv == '위쪽' else '위쪽'
    win_name = last['hitter'] if last['shot_outcome'] == 'winner' else (Rt if last['hitter'] == S else S)
    if po.split(' ')[0:len(win_name.split(' '))] != win_name.split(' ') and po.rsplit(' ', 1)[0] != (last['hitter']):
        return None, 'point_outcome_text_mismatch'
    if last['type'] in ('first serve', 'second serve'): ls = '서브'
    elif last['wing'] in ('forehand', 'backhand'): ls = '포핸드' if last['wing'] == 'forehand' else '백핸드'
    else: return None, 'last_wing_missing'
    n = len(r)
    serve_end = n == 1 or (n == 2 and last['shot_outcome'] != 'winner')
    return {'server': srv, 'shot_count': min(n, SHOT_CAP), 'last_shot': ls, 'end_phase': '서브 종료' if serve_end else '랠리 종료',
            'point_winner': srv if win_name == S else opp}, None


def desc_truth(d, raw_m):
    """테스트 20경기의 기술형 주석(독립 출처) → 같은 5항목 중 판단 가능한 것만. 위치는 원시 서브 좌표로 변환."""
    o = d['outcome']
    if 'next_shot' in o: return None
    xy = raw_m['rally'][0]['hitter_pos_xy']; srv = '위쪽' if xy[1] < 0 else '아래쪽'; opp = '아래쪽' if srv == '위쪽' else '위쪽'
    S = d['score_state (initial)']['server']; n = len(d['rally']); reason = o.get('reason', '').lower()
    last = d['rally'][-1]['shot_description'].lower()
    ls = '서브' if n == 1 else ('포핸드' if 'forehand' in last else '백핸드' if 'backhand' in last else None)
    serve_end = n == 1 or (n == 2 and 'error' in reason)
    return {'server': srv, 'shot_count': min(n, SHOT_CAP), 'last_shot': ls, 'end_phase': '서브 종료' if serve_end else '랠리 종료',
            'point_winner': srv if o.get('point_winner') == S else opp}
