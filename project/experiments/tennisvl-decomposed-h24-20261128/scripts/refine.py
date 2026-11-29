"""r1 학습 3,113 클립에 대한 라벨 정제 후보(원본·기존 train.jsonl 수정 없음). point_winner 만 다룸 — last_shot·end_phase 는 자동 수정하지 않음.
등급:
  H_confirmed_relabel    : 수동 판정 H ≠ 기존 라벨 → 제안 = H (확정)
  H_confirmed_keep       : H = 기존 라벨 (확정 유지)
  H_excluded             : H unknown / possible_first_serve_fault → 라벨 생성 제외
  pattern_relabel_pending: AD→듀스 전이인데 기존 라벨(A)이 'AD 보유자 득점'(규칙상 불가능) → 제안 = C, 추가 검증 필요
  mismatch_exclude_pending: 그 밖의 A≠C (어느 쪽이 맞는지 근거 부족) → 학습 제외 후보, 추가 검증 필요
나머지(A=C 또는 C 판정 불가)는 후보 아님(기존 라벨 유지)."""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; DEC = ROOT.parent / 'tennisvl-decomposed-20261128'
sys.path.insert(0, str(DEC / 'scripts')); import decompose as D  # noqa: E402
H = {r['clip_id']: r for r in json.loads((ROOT / 'results/human24_linked.json').read_text())}
O = [json.loads(l) for l in open(DEC / 'results/intermediate_train.jsonl')]
sp = json.loads((D.R1 / 'data/split.json').read_text()); TR = set(sp['train_matches']); bym = defaultdict(dict)
for l in open(D.INT / 'meta/rallies_train.jsonl'):
    r = json.loads(l)
    if r['match_id'] in TR: bym[r['match_id']][r['turn']] = r
gold = {json.loads(l)['clip_id']: json.loads(l) for l in open(D.R1 / 'data/train.jsonl')}
OPP = {'위쪽': '아래쪽', '아래쪽': '위쪽'}
def side(row, role): s = row['target']['server']; return s if role == 'server' else OPP[s]
def ad_to_deuce_owner_claim(o):
    a = D.state(bym[o['match_id']][o['turn']]['meta']); b = D.state(bym[o['match_id']][o['turn'] + 1]['meta'])
    if 'AD' not in (a['S'][2], a['R'][2]) or (b['S'][2], b['R'][2]) != ('40', '40') or (a['S'][1] + a['R'][1]) != (b['S'][1] + b['R'][1]): return False
    owner = 'server' if a['S'][2] == 'AD' else 'returner'; return o['A_rule'] == owner
rows = []
for o in O:
    if not o['in_r1_train']: continue
    g = gold[o['clip_id']]; orig_role = o['gold_role']; assert orig_role == o['A_rule']
    base = {'clip_id': o['clip_id'], 'match_id': o['match_id'], 'turn': o['turn'], 'orig_point_winner': g['target']['point_winner'], 'orig_role': orig_role,
            'A_rule': o['A_rule'], 'C_score': o['C_score'] or 'undecided', 'C_status': o['C_status'], 'subtype': o['it_outcome_subtype'],
            'last_shot_end_phase_note': '마지막 타구·종료 유형은 자동 수정하지 않음(득점자만 다룸)'}
    h = H.get(o['clip_id'])
    if h:
        if h['H_role'] in ('server', 'returner'):
            if h['H_role'] != orig_role:
                rows.append({**base, 'action': 'H_confirmed_relabel', 'proposed_point_winner': side(g, h['H_role']), 'proposed_role': h['H_role'], 'source': f"수동 영상 판정 #{h['no']}", 'decidable': '확정',
                             'reason': f"H={h['H_role']} ≠ 기존 {orig_role}; C={o['C_score']}", 'other_fields_consistency': '득점자 변경으로 last_shot/end_phase 와의 정합성 미확인 → 이 필드는 학습 손실에서 제외 권장'})
            else:
                rows.append({**base, 'action': 'H_confirmed_keep', 'proposed_point_winner': g['target']['point_winner'], 'proposed_role': orig_role, 'source': f"수동 영상 판정 #{h['no']}", 'decidable': '확정', 'reason': 'H = 기존 라벨', 'other_fields_consistency': '-'})
        else:
            rows.append({**base, 'action': 'H_excluded', 'proposed_point_winner': None, 'proposed_role': h['H_role'], 'source': f"수동 영상 판정 #{h['no']}", 'decidable': '판단 불가',
                         'reason': h['H_raw'], 'other_fields_consistency': '-'})
        continue
    if o['C_score'] and o['A_rule'] != o['C_score']:
        if ad_to_deuce_owner_claim(o):
            rows.append({**base, 'action': 'pattern_relabel_pending', 'proposed_point_winner': side(g, o['C_score']), 'proposed_role': o['C_score'], 'source': 'score_state 전이(AD→듀스) + 규칙 모순',
                         'decidable': '추가 검증 필요', 'reason': '다음 점수가 듀스인데 기존 라벨은 AD 보유자 득점(규칙상 불가). 같은 유형 수동 5/5 에서 C 가 맞음', 'other_fields_consistency': '미확인'})
        else:
            rows.append({**base, 'action': 'mismatch_exclude_pending', 'proposed_point_winner': None, 'proposed_role': None, 'source': 'A≠C', 'decidable': '추가 검증 필요',
                         'reason': '랠리 규칙과 점수 전이가 다르고 어느 쪽이 맞는지 근거 부족 (수동 표본 12건: A 오류 9, C 오류 3)', 'other_fields_consistency': '-'})
cols = ['clip_id', 'match_id', 'turn', 'action', 'decidable', 'orig_point_winner', 'orig_role', 'proposed_point_winner', 'proposed_role', 'source', 'reason', 'A_rule', 'C_score', 'C_status', 'subtype', 'other_fields_consistency', 'last_shot_end_phase_note']
with open(ROOT / 'results/refine_candidates_r1train.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
cnt = Counter(r['action'] for r in rows); N = 3113
scen = {'S0_원본': N,
        'S1_수동확정만(제외 2, 득점자 변경 9)': N - cnt['H_excluded'],
        'S2_S1+미해결 불일치 전부 제외': N - cnt['H_excluded'] - cnt['pattern_relabel_pending'] - cnt['mismatch_exclude_pending'],
        'S3_S2 중 AD→듀스 패턴은 C 로 변경(검증 후에만)': N - cnt['H_excluded'] - cnt['mismatch_exclude_pending']}
sw = lambda rr: sum(r['target']['point_winner'] == r['target']['server'] for r in rr)
out = {'counts': dict(cnt), 'scenarios_train_size': scen, 'orig_server_win_rate': round(sw(gold.values()) / N, 4)}
# 시나리오별 서버 득점 비율
act = {r['clip_id']: r for r in rows}
def rate(excl_pending, relabel_pattern):
    s = n = 0
    for c, g in gold.items():
        a = act.get(c); role = 'server' if g['target']['point_winner'] == g['target']['server'] else 'returner'
        if a:
            if a['action'] == 'H_excluded': continue
            if a['action'] == 'H_confirmed_relabel': role = a['proposed_role']
            if a['action'] == 'pattern_relabel_pending':
                if relabel_pattern: role = a['proposed_role']
                elif excl_pending: continue
            if a['action'] == 'mismatch_exclude_pending' and excl_pending: continue
        n += 1; s += role == 'server'
    return {'n': n, 'server_win_rate': round(s / n, 4)}
out['scenario_detail'] = {'S1': rate(False, False), 'S2': rate(True, False), 'S3': rate(True, True)}
(ROOT / 'results/refine_summary.json').write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False, indent=1))
