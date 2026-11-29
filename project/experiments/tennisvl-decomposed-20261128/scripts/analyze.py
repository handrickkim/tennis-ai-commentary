"""intermediate_train.jsonl → 가용성·일치율·불일치 원인 분류. 정답은 수정하지 않고 '의심 근거'만 기록.
출력: results/summary.json, results/mismatch_cases.csv, results/unknown_cases.csv"""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE)); import decompose as D  # noqa: E402

sp = json.loads((D.R1 / 'data/split.json').read_text()); TR = set(sp['train_matches'])
raw = {}; bym = defaultdict(dict)
for l in open(D.INT / 'meta/rallies_train.jsonl'):
    r = json.loads(l)
    if r['match_id'] in TR: raw[Path(r['video']).stem] = r; bym[r['match_id']][r['turn']] = r
O = [json.loads(l) for l in open(ROOT / 'results/intermediate_train.jsonl')]; OI = {o['clip_id']: o for o in O}
clip_meta = json.loads((D.R1 / 'data/frame_manifest.json').read_text())['clips']


def reach(a, b, kmax=4):
    """a 에서 k(2..kmax) 포인트 뒤 b 에 도달하는 경로들의 '첫 포인트 승자' 집합(이름 기준 S/R 은 a 의 역할)."""
    norm = lambda t: (t[0], t[1], '0' if t[2] in ('', '0') else t[2])
    na = dict(zip('SR', a['names']))
    target = {na[k]: None for k in 'SR'}
    for k in 'SR':
        nm = na[k]; kk = 'S' if b['names'][0] == nm else 'R'; target[nm] = norm(b[kk])
    frontier = [({'S': a['S'], 'R': a['R'], 'names': a['names']}, None)]
    for depth in range(1, kmax + 1):
        nxt = []; firsts = set()
        for st, first in frontier:
            for w in 'SR':
                for c in D.after_candidates(st, w)[0]:
                    s2 = {'S': c['S'], 'R': c['R'], 'names': st['names']}; f = first or w
                    if depth >= 2 and all(norm(s2[k]) == target[na[k]] for k in 'SR'): firsts.add(f)
                    nxt.append((s2, f))
        if firsts: return depth, firsts
        frontier = nxt[:20000]
    return None, set()


def side_of(xy): return None if not xy or not isinstance(xy, list) else ('위쪽' if xy[1] < 0 else '아래쪽')


def evidence(o):
    """A≠C 사례의 의심 근거(복수 가능). 정답 수정 없음."""
    r = raw[o['clip_id']]; m = r['meta']; rl = m['rally']; last = rl[-1]; ev = []
    srv_side = side_of(rl[0].get('hitter_pos_xy')); last_side = side_of(last.get('hitter_pos_xy'))
    exp_side = srv_side if o['it_last_hitter_role'] == 'server' else ({'위쪽': '아래쪽', '아래쪽': '위쪽'}.get(srv_side))
    if last_side and exp_side and last_side != exp_side: ev.append('last_hitter_position_conflict')
    b = last.get('bounce_pos_xy'); hy = (last.get('hitter_pos_xy') or [None, None])[1]
    if o['it_last_outcome'] == 'winner' and isinstance(b, list) and len(b) == 2 and hy is not None:
        if b[1] * hy > 0: ev.append('winner_but_bounce_own_side')
        elif abs(b[0]) > D.HALF_W + 0.3 or abs(b[1]) > D.HALF_L + 0.3: ev.append('winner_but_bounce_out')
    if o['it_outcome_subtype'] == 'rally_error_bounce_in': ev.append('error_but_bounce_in_court')
    # 주변 점수 전이 이상(점수 주석 잡음 가능성)
    for dt in (-1, 1):
        nb = bym[o['match_id']].get(o['turn'] + dt)
        if nb:
            no = OI[Path(nb['video']).stem]
            if no['C_status'].startswith('not_one_point'): ev.append(f'neighbor_score_jump({dt:+d})')
    cm = clip_meta.get(o['clip_id'])
    if cm:
        fps = cm['source_fps']; T = cm['source_frames'] / fps; t0 = int(o['clip_id'].rsplit('_', 2)[1]) / fps
        if T - (last['hit_timestamp_second'] - t0) < 0.6: ev.append('clip_ends_<0.6s_after_last_hit')
    return ev or ['no_annotation_evidence(점수 또는 랠리 주석 중 어느 쪽 오류인지 불명)']


def summarize(S):
    pts = [o for o in S if o['A_rule'] != 'not_point']
    avail = {'last_hitter_role': sum(o['it_last_hitter_role'] is not None for o in pts), 'last_outcome': sum(o['it_last_outcome'] is not None for o in pts),
             'A_rule_decided': sum(o['A_rule'] in ('server', 'returner') for o in pts), 'C_score_decided': sum(o['C_score'] is not None for o in pts),
             'A_and_C': sum(o['A_rule'] in ('server', 'returner') and o['C_score'] is not None for o in pts),
             'A_and_C_agree': sum(o['A_rule'] in ('server', 'returner') and o['C_score'] is not None and o['A_rule'] == o['C_score'] for o in pts),
             'flag_clean(구조 플래그 없음)': sum(not o['it_flags'] for o in pts)}
    dec = [o for o in pts if o['C_score'] and o['A_rule'] in ('server', 'returner')]
    by = {}
    for k in sorted({o['it_outcome_subtype'] for o in dec}):
        d = [o for o in dec if o['it_outcome_subtype'] == k]; a = sum(o['A_rule'] == o['C_score'] for o in d)
        by[k] = {'n': len(d), 'agree': a, 'rate': round(a / len(d), 4)}
    role = {}
    for k in ('server', 'returner'):
        d = [o for o in dec if o['C_score'] == k]; role[f'C={k}'] = {'n': len(d), 'A_agree': round(sum(o['A_rule'] == k for o in d) / max(1, len(d)), 4)}
    clean = [o for o in dec if not o['it_flags']]
    return {'n_entries': len(S), 'n_points(첫서브폴트 제외)': len(pts), 'availability': avail,
            'A_vs_C_rate': round(avail['A_and_C_agree'] / max(1, avail['A_and_C']), 4),
            'A_vs_C_rate_flag_clean': round(sum(o['A_rule'] == o['C_score'] for o in clean) / max(1, len(clean)), 4),
            'by_subtype': by, 'by_score_winner_role': role, 'C_status': dict(Counter(o['C_status'] for o in pts).most_common()),
            'A_unknown_reasons': dict(Counter(o['it_outcome_subtype'] for o in pts if o['A_rule'] == 'unknown')),
            'structure_flags': dict(Counter(f for o in pts for f in o['it_flags']).most_common())}


res = {'note': '독립 검증 기준 = C(다음 turn 점수 전이). B(point_outcome)는 마지막 타구 hitter+shot_outcome 와 동일 문자열(파생)이라 독립 출처 아님. gold(r1 정답)는 A 와 같은 규칙.',
       'point_outcome_is_derived': None}
_po = [r['meta'] for r in raw.values() if r['meta'].get('point_outcome')]
res['point_outcome_is_derived'] = '%d/%d' % (sum(m['point_outcome'] == m['rally'][-1]['hitter'] + ' ' + m['rally'][-1]['shot_outcome'] for m in _po), len(_po))
res['all_train_matches'] = summarize(O); res['r1_train_3113'] = summarize([o for o in O if o['in_r1_train']])

# 첫 서브 폴트로 판정했지만 점수가 바뀐 사례(= 실제로는 포인트였거나 다음 turn 누락)
fs = [o for o in O if o['A_rule'] == 'not_point']
res['first_serve_fault_check'] = dict(Counter(o['C_status'] for o in fs).most_common())

# 점수 전이 불가 사례: 누락 포인트(2~4포인트 도달 가능) vs 점수 비일관
gapc = Counter(); gap_first = Counter(); unk_rows = []
for o in O:
    if o['A_rule'] == 'not_point' or o['C_score'] is not None: continue
    st = o['C_status']; cause = st
    if st.startswith('not_one_point'):
        r = raw[o['clip_id']]; nb = bym[o['match_id']][o['turn'] + 1]; a, b = D.state(r['meta']), D.state(nb['meta'])
        k, firsts = reach(a, b)
        if k: cause = f'missing_points_between_clips(+{k - 1})'; gap_first['first_winner_unique' if len(firsts) == 1 else 'first_winner_ambiguous'] += 1
        else: cause = 'score_inconsistent(4포인트 안에 도달 불가: 세트·순서·주석 오류)'
    elif st == 'score_unchanged': cause = 'score_unchanged_after_point(다음 turn 이 같은 포인트 재촬영·리플레이 또는 점수 주석 누락)'
    gapc[cause] += 1
    if o['in_r1_train']: unk_rows.append({'clip_id': o['clip_id'], 'match_id': o['match_id'], 'turn': o['turn'], 'A_rule': o['A_rule'], 'cause': cause})
res['C_unknown_causes_all'] = dict(gapc.most_common()); res['C_unknown_gap_first_winner'] = dict(gap_first)
res['C_unknown_causes_r1'] = dict(Counter(u['cause'].split('(')[0] for u in unk_rows))

# A≠C 불일치 원인
mm = []
for o in O:
    if o['A_rule'] in ('server', 'returner') and o['C_score'] and o['A_rule'] != o['C_score']:
        mm.append({'clip_id': o['clip_id'], 'match_id': o['match_id'], 'turn': o['turn'], 'in_r1_train': o['in_r1_train'], 'subtype': o['it_outcome_subtype'],
                   'shot_count': o['it_n'], 'last_hitter_role': o['it_last_hitter_role'], 'last_outcome': o['it_last_outcome'], 'A_rule': o['A_rule'], 'C_score': o['C_score'],
                   'flags': '|'.join(o['it_flags']), 'evidence': '|'.join(evidence(o))})
ev = lambda S: dict(Counter(e.split('(')[0] for x in S for e in x['evidence'].split('|')).most_common())
res['mismatch_n'] = {'all': len(mm), 'r1': sum(x['in_r1_train'] for x in mm)}
res['mismatch_evidence_all'] = ev(mm); res['mismatch_evidence_r1'] = ev([x for x in mm if x['in_r1_train']])
res['mismatch_subtype_r1'] = dict(Counter(x['subtype'] for x in mm if x['in_r1_train']).most_common())
res['mismatch_direction_r1'] = dict(Counter(f"A={x['A_rule']}→C={x['C_score']}" for x in mm if x['in_r1_train']))
(ROOT / 'results/summary.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
for name, rows in (('mismatch_cases.csv', mm), ('unknown_cases_r1.csv', unk_rows)):
    with open(ROOT / 'results' / name, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(json.dumps(res, ensure_ascii=False, indent=1))
