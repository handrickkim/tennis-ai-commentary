"""최종 집계 (채점용 사람 참조값은 여기서만 사용). 출력: results/final_summary.json, results/per_point.csv

사람 참조값(manual_sb_reference.REF + 코트 교대 규칙)
 - 서브 선수 화면 위치: 시작 시 서브 표시 줄(1=즈베레프, 2=알카라스) + 즈베레프 위치
   즈베레프 위치: 1세트 첫 게임 아래쪽(화면 확인), 누적 홀수 게임 뒤마다 교대(2세트는 1세트 8게임 누적), 타이브레이크는 6포인트마다 교대
   → 1·2세트·타이브레이크 약 20개 포인트에서 화면(옷 색: 즈베레프 검정, 알카라스 노란 반바지)으로 확인
 - 득점 줄: scoreboard.decide(시작, 시작과 처음 달라진 값)
     strong = 같은 후보의 경기 끝·종료 후 화면에서 갱신
     weak   = 다음 후보들의 점수판에서 처음 달라진 값(한 포인트 변화로 설명될 때만; 하이라이트 생략·듀스 반복이면 틀릴 수 있음)
 - 종료 방식·타구 순서: 사람 라벨 없음 → 채점하지 않음
"""
from __future__ import annotations
import csv, json, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROJECT / 'experiments/multimodal-varframes-scoreboard-20261122'))
import scoreboard as sb  # noqa: E402
from manual_sb_reference import REF  # noqa: E402
N = lambda s: None if s is None else (s[0], sb._norm(s[1]), s[2], sb._norm(s[3]))
SIDE = {True: '아래쪽', False: '위쪽'}
OPP = {'위쪽': '아래쪽', '아래쪽': '위쪽'}


def zverev_bottom(sid, st):
    g1, p1, g2, p2 = st
    if sid == 'set_02' and g1 == 6 and g2 == 6:
        tb = int(p1 or 0) + int(p2 or 0); sw = (8 + 12 + 1) // 2 + tb // 6
    else:
        sw = ((8 if sid == 'set_02' else 0) + g1 + g2 + 1) // 2
    return sw % 2 == 0


def reference(order):
    ref = {}
    for k, pid in enumerate(order):
        start, end, post, marker, _ = REF[pid[3:]]
        if start is None or marker is None:
            ref[pid] = None; continue
        sid = 'set_01' if pid.startswith('ZA_S1') else 'set_02'
        zb = zverev_bottom(sid, start); zside = SIDE[zb]
        server_side = zside if marker == 1 else OPP[zside]
        after, strength = None, None
        for s in (end, post):
            if s is not None and N(s) != N(start):
                after, strength = s, 'strong'; break
        if after is None:
            for q in order[k + 1:]:
                for s in REF[q[3:]][:3]:
                    if s is not None and N(s) != N(start):
                        after, strength = s, 'weak'; break
                if after:
                    break
        dec = sb.decide(start, after) if after else {'status': 'not_updated', 'winner_row': None}
        win = None
        if dec['status'] == 'decided':
            win = zside if dec['winner_row'] == 0 else OPP[zside]
        ref[pid] = {'server': server_side, 'winner': win, 'winner_evidence': strength if win else None, 'zverev_side': zside,
                    'start': start, 'after': after, 'decision': dec['status']}
    return ref


def main():
    pts = json.loads((ROOT / 'results/points_final.json').read_text())['points']
    order = [p['point_id'] for p in pts]
    conf = [p['point_id'] for p in pts if p['status'] == 'confirmed']
    ref = reference(order)
    vp = {(r['point_id'], r['frames_kind']): r for r in map(json.loads, (ROOT / 'results/video_predictions.jsonl').read_text().splitlines())}
    cc_path = ROOT / 'results/scoreboard_crosscheck.jsonl'
    cc = {(r['point_id'], r['frames_kind']): r for r in map(json.loads, cc_path.read_text().splitlines())} if cc_path.exists() else {}
    S = {'segmentation': {'candidates': len(pts), 'auto_confirmed': len(conf),
                          'auto_review': [(p['point_id'], p['reasons']) for p in pts if p['status'] != 'confirmed']}}
    ev = {}
    for kind in ('variable', 'uniform8'):
        r = {'n': len(conf), 'undecided': {}, 'server': {}, 'point_winner': {}, 'finish_type_pred': {}, 'fold_unanimous': {}}
        for k in ('server', 'point_winner', 'finish_type'):
            preds = [vp[(c, kind)]['video_prediction'][k] for c in conf]
            r['undecided'][k] = preds.count('미확정')
            r['fold_unanimous'][k] = sum(vp[(c, kind)]['vote_counts'][k] == 4 for c in conf)
        r['finish_type_pred'] = dict(Counter(vp[(c, kind)]['video_prediction']['finish_type'] for c in conf))
        for k, rk in (('server', 'server'), ('point_winner', 'winner')):
            have = [c for c in conf if ref[c] and ref[c][rk]]
            dec = [c for c in have if vp[(c, kind)]['video_prediction'][k] in OPP]
            r[k] = {'with_reference': len(have), 'video_decided': len(dec),
                    'correct': sum(vp[(c, kind)]['video_prediction'][k] == ref[c][rk] for c in dec),
                    'correct_strong_ref_only': sum(vp[(c, kind)]['video_prediction'][k] == ref[c][rk] for c in dec
                                                   if k == 'server' or ref[c]['winner_evidence'] == 'strong')}
        # 서브 선수 = 득점 선수 비율(모델이 한쪽으로 쏠리는지)
        r['winner_equals_server_pred'] = sum(vp[(c, kind)]['video_prediction']['point_winner'] == vp[(c, kind)]['video_prediction']['server']
                                             for c in conf)
        r['events_v2_last_shot'] = dict(Counter(str((vp[(c, kind)]['events_v2']['last_shot'] or {}).get('shot')) for c in conf))
        r['frames'] = dict(Counter(vp[(c, kind)]['frame_count'] for c in conf))
        ev[kind] = r
    S['video_only'] = ev
    S['reference'] = {'server_ref': sum(1 for c in conf if ref[c]), 'winner_ref_strong': sum(1 for c in conf if ref[c] and ref[c]['winner_evidence'] == 'strong'),
                      'winner_ref_weak': sum(1 for c in conf if ref[c] and ref[c]['winner_evidence'] == 'weak'),
                      'winner_ref_none': sum(1 for c in conf if not ref[c] or not ref[c]['winner'])}
    if cc:
        cs = {}
        for kind in ('variable', 'uniform8'):
            rows = [cc[(c, kind)] for c in conf]
            sbv = lambda r: r['scoreboard']
            st = Counter(r['winner_agreement'] for r in rows)
            sb_dec = [r for r in rows if sbv(r)['decision']['status'] == 'decided']
            # 점수판 자동 판독 정확도(사람 판독과 비교)
            start_ok = sum(N(tuple(sbv(r)['before']) if sbv(r)['before'] else None) == N(REF[r['point_id'][3:]][0]) for r in rows)
            marker_ok = sum(sbv(r)['serving_row'] == REF[r['point_id'][3:]][3] for r in rows)
            row_ok = [r for r in sb_dec if ref[r['point_id']] and ref[r['point_id']]['winner']]
            zrow = lambda r: 0 if ref[r['point_id']]['zverev_side'] == ref[r['point_id']]['winner'] else 1
            fin = [r for r in rows if r['final_candidate']['point_winner'] in OPP]
            cs[kind] = {'agreement': dict(st), 'scoreboard_decision': dict(Counter(sbv(r)['decision']['status'] for r in rows)),
                        'auto_start_state_matches_manual': start_ok, 'auto_serve_marker_matches_manual': marker_ok,
                        'scoreboard_winner_row_correct': f"{sum(sbv(r)['decision']['winner_row'] == zrow(r) for r in row_ok)}/{len(row_ok)}",
                        'scoreboard_winner_side_correct': f"{sum(sbv(r)['winner_side'] == ref[r['point_id']]['winner'] for r in row_ok if sbv(r)['winner_side'])}/"
                                                          f"{sum(1 for r in row_ok if sbv(r)['winner_side'])}",
                        'agree_correct': f"{sum(r['final_candidate']['point_winner'] == (ref[r['point_id']] or {}).get('winner') for r in fin)}/"
                                         f"{sum(1 for r in fin if ref[r['point_id']] and ref[r['point_id']]['winner'])}",
                        'disagree_video_correct': sum(r['video_prediction']['point_winner'] == (ref[r['point_id']] or {}).get('winner')
                                                      for r in rows if r['winner_agreement'] == 'disagree'),
                        'disagree_scoreboard_correct': sum(sbv(r)['winner_side'] == (ref[r['point_id']] or {}).get('winner')
                                                           for r in rows if r['winner_agreement'] == 'disagree'),
                        'final_decided': len(fin)}
        S['crosscheck'] = cs
    req = ('server_position', 'receiver_position', 'shot_count', 'shot_sequence', 'finish_type', 'point_winner')
    S['text_qlora_inputs'] = {'required': req, 'from_video_core3': ['server_position(→receiver_position)', 'point_winner', 'finish_type'],
                              'shot_count/shot_sequence': 'events_v2 어댑터 출력만 있음(이전 평가 타구 수 정확 2/18) → 확정 입력으로 쓸 수 없음, 사람 입력 필요',
                              'points_with_all_inputs_confirmed': 0}
    (ROOT / 'results/final_summary.json').write_text(json.dumps(S, ensure_ascii=False, indent=1, default=list) + '\n')
    with open(ROOT / 'results/per_point.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['point_id', 'status', 'play_seconds', 'var_frames', 'ref_server', 'ref_winner', 'ref_evidence',
                    'var_server', 'var_winner', 'var_finish', 'u8_server', 'u8_winner', 'u8_finish', 'last_shot_events_v2',
                    'sb_before', 'sb_after', 'sb_status', 'sb_winner_side', 'agreement', 'final_winner', 'review'])
        for p in pts:
            c = p['point_id']; v = vp.get((c, 'variable')); u = vp.get((c, 'uniform8')); x = cc.get((c, 'variable')); rf = ref.get(c) or {}
            w.writerow([c, p['status'], p['play_seconds'], v and v['frame_count'], rf.get('server'), rf.get('winner'), rf.get('winner_evidence'),
                        *(v and [v['video_prediction'][k] for k in ('server', 'point_winner', 'finish_type')] or ['', '', '']),
                        *(u and [u['video_prediction'][k] for k in ('server', 'point_winner', 'finish_type')] or ['', '', '']),
                        v and json.dumps(v['events_v2']['last_shot'], ensure_ascii=False),
                        x and x['scoreboard']['before'], x and x['scoreboard']['after'], x and x['scoreboard']['decision']['status'],
                        x and x['scoreboard']['winner_side'], x and x['winner_agreement'], x and x['final_candidate']['point_winner'],
                        '; '.join(p['reasons']) if p['status'] != 'confirmed' else (x and ','.join(x['needs_human_review']))])
    print(json.dumps(S, ensure_ascii=False, indent=1, default=list))


if __name__ == '__main__':
    main()
