"""gen_eval.py 산출물 후속 분석(CPU): 오류 유형 분해, 득점자 차이 64건 분류, 대표 쌍 선정(결정적 규칙), 사람 평가 목록(블라인드).
출력: results/error_types.json, results/representative_pairs.csv, review/human_review_points.csv, review/human_review_templates.csv, private/blind_key.json"""
import csv, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent
sys.path.insert(0, str(ROOT / 'scripts')); import gen_eval as G  # noqa: E402
rd = lambda s, v: [json.loads(l) for l in open(ROOT / f'results/commentary_{s}_{v}.jsonl')]
R1, S2 = rd('r1-epoch2', 'pos'), rd('s2-epoch2', 'pos'); R1n, S2n = rd('r1-epoch2', 'name'), rd('s2-epoch2', 'name')
PT, A7 = G.PT, G.A7
role = lambda x, w: 'server' if w == x['gold']['server'] else 'receiver'


def J(x, assumed=False): return G.judge(x['text'], {'id': x['id'], 'gold': x['gold']}, x['players'], assumed)


out = {}
for lab, assumed in (('original', False), ('assumed7', True)):
    T = {}
    for name, D in (('r1/epoch2', R1), ('s2/epoch2', S2)):
        c = Counter()
        for x in D:
            j = J(x, assumed); f = G.parse(x['text']); g = x['gold']
            if j['winner_ok'] is False: c['E1 득점자 반대로 서술(치명)'] += 1; c[f"E1a 방향: 실제 {role(x, A7.get(x['id'], g['point_winner']) if assumed else g['point_winner'])} 득점"] += 1
            if j['server_ok'] is False: c['E2 서버 반대로 서술(치명)'] += 1
            if j['count_absdiff'] == 1: c['E3 타구 수 ±1'] += 1
            if j['count_absdiff'] is not None and j['count_absdiff'] >= 2: c['E4 타구 수 ±2 이상'] += 1
            if j['phase_ok'] is False:
                c['E5 종료 국면 불일치'] += 1
                if f['phase'] == '랠리 종료' and g['end_phase'] == '서브 종료' and g['shot_count'] == 2: c['E5a 2구(리턴 단계 종료)를 "2구 랠리"로 표현'] += 1
                elif f['phase'] == '랠리 종료' and g['end_phase'] == '서브 종료': c['E5b 서브 종료를 랠리로'] += 1
                else: c['E5c 랠리 종료를 서브 단계로'] += 1
            if not j['count_stated']: c['I1 충돌로 타구 수·국면 생략(정보 손실, 오류 아님)'] += 1
            if j['fh_bh_restored']: c['H1 억제된 포/백 복원'] += 1
            if (x['bridge_check'] or {}).get('verdict') == 'error': c['H2 입력에 없는 내용(연결기 점검 실패)'] += 1
            if x['pred'].get('last_shot') in ('포핸드', '백핸드'): c['S1 포/백 예측 억제됨(문장에 미포함)'] += 1
        T[name] = dict(sorted(c.items()))
    out[lab] = T
# 2구 랠리 표현: 모델 입력상 국면이 '서브 종료'였는데 연결기가 '랠리'로 쓴 경우(후처리 규칙 유래)
for name, D in (('r1/epoch2', R1), ('s2/epoch2', S2)):
    out.setdefault('bridge_rule_effect', {})[name] = {
        'pred_n2_and_pred_phase_serve_but_text_says_rally': sum(x['pred'].get('shot_count') == 2 and x['pred'].get('end_phase') == '서브 종료' and '랠리' in x['text'] for x in D),
        'pred_n2_total': sum(x['pred'].get('shot_count') == 2 for x in D)}

# 득점자 예측이 다른 64건
diff = [k for k in range(340) if R1[k]['pred'].get('point_winner') != S2[k]['pred'].get('point_winner')]
cat = Counter(); bylen = defaultdict(Counter)
for k in diff:
    x = R1[k]; s2ok = S2[k]['pred']['point_winner'] == x['gold']['point_winner']; gr = role(x, x['gold']['point_winner'])
    key = ('S2 개선' if s2ok else 'S2 악화') + f' (실제 {gr} 득점)'; cat[key] += 1
    L = x['gold']['shot_count']; bylen[key]['1-2' if L <= 2 else '3-4' if L <= 4 else '5+'] += 1
    if PT[x['id']]['end_type'] == '더블폴트': cat['  └ 더블폴트 ' + ('개선' if s2ok else '악화')] += 1
out['winner_diff_64'] = {'n': len(diff), 'categories': dict(cat), 'by_len': {k: dict(v) for k, v in bylen.items()},
                         'assumed7_in_diff': sum(R1[k]['id'] in A7 for k in diff)}
(ROOT / 'results/error_types.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))

# ---------- 대표 쌍(결정적 선택: 범주별 정렬 후 고정 시드) ----------
rng = random.Random(20261128)
def pick(pool, n): pool = sorted(pool); rng.shuffle(pool); return pool[:n]
j1 = {k: J(R1[k]) for k in range(340)}; j2 = {k: J(S2[k]) for k in range(340)}
C = {
 'A S2가 득점자 바로잡음(리시버 득점)': [k for k in diff if j2[k]['winner_ok'] and role(R1[k], R1[k]['gold']['point_winner']) == 'receiver' and PT[R1[k]['id']]['end_type'] != '더블폴트'],
 'B S2가 더블폴트 득점자 바로잡음': [k for k in diff if j2[k]['winner_ok'] and PT[R1[k]['id']]['end_type'] == '더블폴트'],
 'C S2가 득점자 틀림(서버 득점을 리시버로)': [k for k in diff if not j2[k]['winner_ok']],
 'D 득점자 같고 타구 수·국면 서술만 다름': [k for k in range(340) if k not in diff and R1[k]['text'] != S2[k]['text'] and j1[k]['severity'] != j2[k]['severity']],
 'E S2 충돌 처리로 타구 수 생략': [k for k in range(340) if not j2[k]['count_stated']],
 'F 7건 보정 가정 대상': [k for k in range(340) if R1[k]['id'] in A7],
 'G 둘 다 득점자 틀림(같은 오류 전달)': [k for k in range(340) if j1[k]['winner_ok'] is False and j2[k]['winner_ok'] is False],
 'H "2구 랠리" 표현(리턴 단계 종료)': [k for k in range(340) if R1[k]['gold']['shot_count'] == 2 and R1[k]['gold']['end_phase'] == '서브 종료' and '2구 랠리' in R1[k]['text'] and j1[k]['winner_ok']],
}
QUOTA = {'A': 4, 'B': 2, 'C': 4, 'D': 2, 'E': 2, 'F': 2, 'G': 2, 'H': 2}
chosen, seen = [], set()
for c, pool in C.items():
    for k in pick([k for k in pool if k not in seen], QUOTA[c[0]]): chosen.append((c, k)); seen.add(k)
with open(ROOT / 'results/representative_pairs.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['no', 'category', 'clip_id', 'gold(서버/득점/타구수/국면)', 'assumed7_winner', 'r1_text', 'r1_severity', 's2_text', 's2_severity', 'r1_text_name', 's2_text_name'])
    for n, (c, k) in enumerate(chosen, 1):
        g = R1[k]['gold']
        w.writerow([n, c, R1[k]['id'], f"{g['server']}/{g['point_winner']}/{g['shot_count']}/{g['end_phase']}", A7.get(R1[k]['id'], ''),
                    R1[k]['text'], j1[k]['severity'], S2[k]['text'], j2[k]['severity'], R1n[k]['text'], S2n[k]['text']])
out['representative'] = [(c, R1[k]['id']) for c, k in chosen]

# ---------- 사람 평가 목록(블라인드: A/B 순서 무작위, 시스템 이름·정답 숨김) ----------
prio = [(1, '득점자 예측 다름', k) for k in diff] + [(2, '7건 보정 가정 대상(득점자 같음)', k) for k in C['F 7건 보정 가정 대상'] if k not in diff] \
     + [(3, 'S2 타구 수 생략', k) for k in C['E S2 충돌 처리로 타구 수 생략'] if k not in diff] \
     + [(4, '득점자 같고 문장 다름', k) for k in pick([k for k in range(340) if k not in diff and R1[k]['text'] != S2[k]['text']], 16)]
seenk, rows, key = set(), [], {}
br = random.Random(7)
for p, why, k in prio:
    if k in seenk: continue
    seenk.add(k); flip = br.random() < 0.5; a, b = (S2[k], R1[k]) if flip else (R1[k], S2[k]); rid = f'H{len(rows) + 1:03d}'
    key[rid] = {'clip_id': R1[k]['id'], 'A': a['system'], 'B': b['system'], 'priority': p, 'why': why}
    rows.append([rid, p, R1[k]['id'], a['text'], b['text'], '', '', '', '', '', '', '', '', ''])
with open(ROOT / 'review/human_review_points.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['review_id', 'priority', 'clip_id(영상 확인용)', '해설_A', '해설_B', 'A_득점자_맞음(Y/N/?)', 'B_득점자_맞음', 'A_서버_맞음', 'B_서버_맞음',
                                   'A_타구수·국면_맞음', 'B_타구수·국면_맞음', 'A_자연스러움(1-5)', 'B_자연스러움(1-5)', '메모'])
    w.writerows(rows)
(ROOT / 'private/blind_key.json').write_text(json.dumps(key, ensure_ascii=False, indent=1))
# 문형(템플릿) 단위 자연스러움 평가 — 규칙 연결기라 문형이 7종뿐이므로 문형별 1–5점이 효율적
tm = Counter()
for D in (R1, S2):
    for x in D: tm[G.placeholder(x['text'], x['players'], x['pred'])] += 1
ex = {}
for D in (R1n,):
    for x in D: ex.setdefault(G.placeholder(x['text'], x['players'], x['pred']), x['text'])
for D in (S2n,):
    for x in D: ex.setdefault(G.placeholder(x['text'], x['players'], x['pred']), x['text'])
with open(ROOT / 'review/human_review_templates.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['template_id', '문형(자리표시)', '예문(이름 변형)', '사용 횟수(r1+s2, 680 중)', '자연스러움(1-5)', '어색한 부분', '방송 해설로 쓸 수 있나(Y/N)'])
    for n, (t, c) in enumerate(tm.most_common(), 1): w.writerow([f'T{n}', t, ex.get(t, ''), c, '', '', ''])
out['human_review'] = {'points': len(rows), 'by_priority': dict(Counter(key[r]['priority'] for r in key)), 'templates': len(tm)}
print(json.dumps(out, ensure_ascii=False, indent=1))
