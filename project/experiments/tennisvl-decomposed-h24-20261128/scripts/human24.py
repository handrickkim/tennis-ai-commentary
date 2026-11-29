"""사용자 수동 판정 24건(H) ↔ 검토 사례 ID 연결, A(랠리 규칙)·C(점수 전이) 비교. 원본·이전 결과 읽기 전용.
H 는 '득점한 선수'만 확정(마지막 타구 결과·종료 유형은 확정 아님)."""
import csv, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; DEC = ROOT.parent / 'tennisvl-decomposed-20261128'
H_RAW = {1: '리시버', 2: '리시버', 3: '서버', 4: '리시버', 5: '리시버', 6: '리시버', 7: '서버', 8: '서버', 9: '리시버', 10: '리시버', 11: '리시버', 12: '서버',
         13: '서버', 14: '리시버', 15: '서버', 16: '서버', 17: '서버', 18: '서버', 19: '서버', 20: '리시버', 21: 'unknown', 22: 'possible_first_serve_fault', 23: '리시버', 24: '리시버'}
cases = json.loads((DEC / 'review/cases.json').read_text())
form = {int(r['no']): r for r in csv.DictReader(open(DEC / 'decomposed_review_form.csv', encoding='utf-8-sig'))}
ROLE = {'서버': 'server', '리시버': 'returner'}
rows = []
for x in cases:
    n = x['no']; f = form[n]; assert f['clip_id'] == x['clip_id']
    h = H_RAW[n]; hr = ROLE.get(h); opp = {'위쪽': '아래쪽', '아래쪽': '위쪽'}[x['server_side']]
    hs = None if hr is None else (x['server_side'] if hr == 'server' else opp)
    A = x['A_rule']; C = x['C_score']
    rows.append({'no': n, 'group': x['group'], 'clip_id': x['clip_id'], 'match_id': x['match_id'], 'turn': x['turn'], 'server': x['server'], 'server_side': x['server_side'],
                 'H_raw': h, 'H_role': hr or h, 'H_side': hs or h, 'A_role': A, 'A_side': x['A_side'], 'C_role': C or 'undecided', 'C_side': x['C_side'], 'C_status': x['C_status'],
                 'H_eq_A': None if hr is None else hr == A, 'H_eq_C': None if (hr is None or C is None) else hr == C, 'subtype': x['subtype'], 'evidence': x['evidence'],
                 'score_before': x['score_before'], 'score_next_turn': x['score_next_turn'], 'used_for_label': hr is not None})
(ROOT / 'results/human24_linked.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1))
with open(ROOT / 'results/human24_linked.csv', 'w', newline='', encoding='utf-8-sig') as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r['no'], r['group'][:14], '| H', r['H_role'], '| A', r['A_role'], '| C', r['C_role'], '|', 'A✓' if r['H_eq_A'] else 'A✗' if r['H_eq_A'] is False else '-', 'C✓' if r['H_eq_C'] else 'C✗' if r['H_eq_C'] is False else '-', '|', r['subtype'], '|', r['score_before'].split('포인트 ')[1], '→', r['score_next_turn'].split('포인트 ')[-1])
