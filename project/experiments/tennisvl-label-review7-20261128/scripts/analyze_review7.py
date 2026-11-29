"""8775 검수 결과 분석(CPU, 읽기 전용). 최초 블라인드 판정 = 각 사례 첫 저장(이번에는 모두 1회 저장·공개 0건). 라벨·데이터 수정 없음.
출력: analysis/case_classification.csv, analysis/sensitivity.json"""
import csv, json
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent
A = {int(k): v for k, v in json.loads((ROOT / 'private/annotations.json').read_text()).items()}
log = [json.loads(l) for l in open(ROOT / 'results/judgments_log.jsonl')]
rev = [json.loads(l) for l in open(ROOT / 'results/reveal_log.jsonl')] if (ROOT / 'results/reveal_log.jsonl').exists() else []
by = defaultdict(list)
for r in log: by[r['no']].append(r)
first = {n: v[0] for n, v in by.items()}; final = {n: v[-1] for n, v in by.items()}
integ = {'cases': len(by), 'saves': len(log), 'reveals': len(rev), 'saved_after_reveal': sum(r['saved_after_reveal'] for r in log),
         'first_equals_final': all(first[n] == final[n] for n in by)}
RO = {'서버': 'server', '리시버': 'returner'}
# 해설이 지지하는 쪽(원본 영어 해설을 읽은 Claude 판독 — 사람 판정·점수와 별개 근거, 해설 자체도 오류 가능)
COMM = {1: ('returner', "Pegula ... overcooks it ... error drags us back to deuce"), 2: ('server', "Zverev ... backhand sails long ... unforced error"),
        3: ('server', "Kenin ... backhand crosscourt winner to save the break point"), 4: ('server', "Ruud ... dumps the finisher into the net"),
        5: ('server', "Pegula ... rips the forehand winner to stay alive"), 6: ('server', "Sakkari ... swinging forehand volley winner"),
        7: ('returner', "Pegula ... drop shot ... dumps it into the net ... back to deuce"), 8: ('server', "second serve ... finds the ace (단, 사람은 폴트로 관찰)")}
rows = []
for n in sorted(A):
    a = A[n]; h = first[n]; hr = RO.get(h['winner']); lab = a['label_winner_role']; r1 = a['r1_pred_role']; C = a['C_score'] if a['C_score'] in ('server', 'returner') else None
    cm = COMM[n][0]; last = a['rally'][-1]
    if hr is None:
        cls = '판단 보류(영상 정보 부족·주석 상호 모순)'
        basis = '사람: 폴트는 보이나 첫/두 번째 서브 구분 불가. 점수 변화 판정 불가(다음 클립까지 포인트 누락). 해설(에이스)은 사람이 본 폴트와 모순, 이전 클립 랠리 주석(first serve winner)은 해설(네트)·같은 점수 유지와 모순.'
    elif hr != lab and (C is None or C == hr):
        cls = '라벨 오류 가능성 높음'
        basis = f"사람 블라인드={hr}, 점수 변화={C}, r1={r1}, 해설={cm} 가 모두 일치하고 기존 라벨={lab} 만 다름. 사람 근거와 랠리 주석 마지막 타구 결과({last['outcome']})가 반대 → 마지막 타구 결과(winner/error) 주석 뒤바뀜 의심. AD→듀스 모순={a['AD_to_deuce_contradiction']}"
    elif hr == lab and r1 != lab:
        cls = '모델 오류 가능성'; basis = '사람 판정이 기존 라벨과 일치하고 모델만 다름'
    else:
        cls = '판단 보류'; basis = '근거 불일치'
    rows.append({'no': n, 'clip_id': a['clip_id'], 'group': a['group'], 'human_blind': h['winner'], 'human_decidable': h['decidable_from_video'], 'human_evidence': h['visual_evidence'] or h['uncertainty'],
                 'serve_order_visible': h['serve_order_visible'], 'label_role': lab, 'label_last_shot_annotation': f"{last['hitter']}/{last['type']}/{last['outcome']}",
                 'r1_role': r1, 'score_change_role': C or 'undecided', 'commentary_supports(Claude 판독)': cm, 'commentary_quote': COMM[n][1],
                 'score_situation': a['score_situation'], 'AD_to_deuce_contradiction': a['AD_to_deuce_contradiction'], 'classification': cls, 'basis': basis,
                 'label_modified': False})
with open(ROOT / 'analysis/case_classification.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# 민감도: 검증 340 에서 '라벨 오류 가능성 높음' 사례만 사람 판정으로 바꿨다고 가정한 r1 지표(라벨 파일은 바꾸지 않음)
PT = list(csv.DictReader(open(EXP / 'tennisvl-r1-error-analysis-20261128/point_table.csv', encoding='utf-8-sig')))
fix = {r['clip_id']: RO[r['human_blind']] for r in rows if r['classification'] == '라벨 오류 가능성 높음'}
def m(gold_fn):
    g = [gold_fn(r) for r in PT]; p = [r['pred_role'] for r in PT]; out = {'acc': round(sum(a == b for a, b in zip(g, p)) / len(g), 4)}; f1 = []
    for l in ('server', 'returner'):
        tp = sum(a == l and b == l for a, b in zip(g, p)); fp = sum(a != l and b == l for a, b in zip(g, p)); fn = sum(a == l and b != l for a, b in zip(g, p))
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0; f1.append(2 * pr * rc / (pr + rc) if pr + rc else 0); out[f'{l}_recall'] = round(rc, 4)
    out['macro_f1'] = round(sum(f1) / 2, 4); out['gold_server_rate'] = round(sum(x == 'server' for x in g) / len(g), 4); return out
sens = {'integrity': integ, 'fixed_cases(가정)': len(fix), 'r1_original_labels': m(lambda r: r['gold_role']), 'r1_if_7_corrected(가정·라벨 미수정)': m(lambda r: fix.get(r['clip_id'], r['gold_role'])),
        'AD_to_deuce_in_val340': sum(r['AD_to_deuce_contradiction'] == 'True' for r in PT), 'AD_to_deuce_reviewed_here': sum(r['AD_to_deuce_contradiction'] == 'True' for r in rows),
        'AD_to_deuce_label_error_cumulative(학습 h24 수동 5 + 이번 7)': '12/12 에서 사람 판정이 점수 변화 쪽'}
(ROOT / 'analysis/sensitivity.json').write_text(json.dumps(sens, ensure_ascii=False, indent=1)); print(json.dumps(sens, ensure_ascii=False, indent=1))
for r in rows: print(r['no'], r['human_blind'], r['label_role'], r['r1_role'], r['score_change_role'], r['commentary_supports(Claude 판독)'], '→', r['classification'])
