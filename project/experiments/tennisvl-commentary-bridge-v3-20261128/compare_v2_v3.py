"""r1/epoch2 저장 예측(검증 340) → 연결기 v2 vs v3 비교(CPU, 모델 추론 없음). **검증 340·사람 평가는 v3 개발에 쓰였으므로 이 비교는 개발용 점검이며 독립 성능 검증이 아니다.**
입력 구성은 compare_v1_v2.py·서비스 데모와 동일(포/백 불확실 억제). 변형: pos(배포 — 위치 표기) / name(가정: 위치→선수 이름 매핑이 주어짐).
경기 내 순서: clip_id 끝의 시작 프레임 순. v3 는 같은 경기의 직전 문형을 회피(generate_match), 비교용으로 회피 없는 v3(no-avoid)도 계산.
출력: results/compare_v2_v3.json, results/v2_v3_outputs.jsonl, results/representative_20.csv, results/pattern_changes.csv, results/unsupported_expressions.csv"""
import csv, difflib, json, math, re, sys
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent; EXP = HERE.parent
sys.path.insert(0, str(HERE)); import bridge_v3 as V3  # noqa: E402
V2, BR = V3.V2, V3.BR
PRED = EXP / 'tennisvl-qlora-20261128/results/eval/tvl_val__r1-epoch2.jsonl'
META = {json.loads(l)['clip_id']: json.loads(l) for l in open(EXP / 'tennisvl-qlora-20261128/data/val.jsonl')}
A7 = {i['clip_id']: i['assumed_point_winner'] for i in json.loads((EXP / 'tennisvl-val-sensitivity-20261128/assumed_labels_7.json').read_text())['items']}
SAVED = {(r['id'], r['variant']): r for r in map(json.loads, open(EXP / 'tennisvl-commentary-bridge-v2-20261128/results/commentary_v1_v2.jsonl'))}
TREV = {r['문형'] + '|' + r['situation/side']: r for r in csv.DictReader(open(EXP / 'tennisvl-commentary-final-review-20261128/template_review.csv', encoding='utf-8-sig'))}
OTHER = V3.OTHER; (HERE / 'results').mkdir(exist_ok=True)


def players_map(cid, gs):   # compare_v1_v2.players_map 와 동일
    m = META[cid]; sn = lambda f: (' '.join(f.split()[-2:]) if len(f.split()) > 2 and f.split()[-2].lower() in ('de', 'van', 'von', 'del', 'da', 'di', 'le') else f.split()[-1]) + ' 선수'
    return {gs: sn(m['server_name']), OTHER[gs]: sn(m['returner_name'])}


def make_input(p, players):   # compare_v1_v2.make_input / build_demo_tvl 와 동일
    inp = {'server': p.get('server'), 'point_winner': p.get('point_winner'), 'rally_count': p.get('shot_count'), 'last_shot': p.get('last_shot'),
           'serve_or_rally': p.get('end_phase'), 'players': players}
    if p.get('last_shot') in ('포핸드', '백핸드'): inp['uncertain'] = ['last_shot']
    return inp


R = [json.loads(l) for l in open(PRED)]; assert len(R) == 340
start = lambda cid: int(cid.rsplit('_', 2)[-2])
bym = defaultdict(list)
for r in R: bym[r['match_id']].append(r)
for k in bym: bym[k].sort(key=lambda r: start(r['id']))
ORDER = [r for k in sorted(bym) for r in bym[k]]

rows = []
for var in ('pos', 'name'):
    for mid in sorted(bym):
        pts = bym[mid]; prev = None
        for i, r in enumerate(pts):
            p = r.get('pred') or {}; pl = {} if var == 'pos' else players_map(r['id'], r['gold']['server']); inp = make_input(p, pl)
            b2 = V2.bridge_v2(inp, seed_key=r['id'])
            assert b2['text'] == SAVED[(r['id'], var)]['v2']['text'], 'v2 재현 실패'
            b3 = V3.bridge_v3(inp, seed_key=r['id'], prev_template=prev); prev = b3.get('template') if b3['route'] == 'rule_5field_v3' else prev
            b3n = V3.bridge_v3(inp, seed_key=r['id'])
            b3f = V3.bridge_v3(inp, seed_key=r['id'], prev_template=rows[-1]['_v3f_t'] if (rows and rows[-1]['match_id'] == mid and rows[-1]['variant'] == var) else None, honorific='first')
            names3 = V3.display_names(pl, p.get('server') or '위쪽'); forms = V3.name_forms(names3)
            names2 = {BR.name_of(x, pl): x for x in BR.POS}
            c2 = V2.read_claims(b2['text'], list(names2)); c2 = {**c2, 'server': names2.get(c2['server']), 'winner': names2.get(c2['winner'])}
            c3 = V3.read_claims_v3(b3['text'], forms)
            rows.append({'id': r['id'], 'match_id': mid, 'idx': i, 'variant': var, 'pred': p, 'gold': r['gold'], 'a7': A7.get(r['id']), 'clean': b2['clean'],
                         'v2': {'text': b2['text'], 'tmpl': b2.get('template'), 'sit': b2.get('situation'), 'side': b2.get('side'), 'claims': c2, 'fallback': 'replaced_after' in (b2.get('check') or {})},
                         'v3': {'text': b3['text'], 'tmpl': b3.get('template'), 'sit': b3.get('situation'), 'side': b3.get('side'), 'claims': c3, 'fallback': 'replaced_after' in (b3.get('check') or {}),
                                'verdict': b3['check']['verdict'], 'route': b3['route']},
                         'v3_noavoid': {'text': b3n['text'], 'tmpl': b3n.get('template')}, 'v3_first': {'text': b3f['text'], 'verdict': b3f['check']['verdict']}, '_v3f_t': b3f.get('template'),
                         'names3': {k: v['base'] for k, v in names3.items()}})


def judge(cl, r, assumed=False):
    g = r['gold']; gw = (r['a7'] or g['point_winner']) if assumed else g['point_winner']; J = {}
    J['server_ok'] = cl['server'] == g['server'] if cl['server'] else None; J['winner_ok'] = cl['winner'] == gw if cl['winner'] else None
    if cl['count']: n, plus = cl['count']; J['count_ok'] = (g['shot_count'] >= 12) if plus else n == g['shot_count']
    else: J['count_ok'] = None
    J['phase_ok'] = (cl['phase'] == g['end_phase']) if cl['phase'] else None
    J['all_ok'] = all(v is not False for v in J.values()); return J


def faithful(cl, c):
    ok = cl['server'] == c.get('server') and cl['winner'] == c.get('point_winner')
    n = c.get('rally_count'); ok &= (cl['count'] == (n, n == 12)) if n is not None else cl['count'] is None
    ph = c.get('serve_or_rally'); ok &= (cl['phase'] is None or ph is None or cl['phase'] == ph)
    return ok


PROB = {'랠리를 마무리하며': '마무리하며', '리턴 단계': '리턴 단계', "'짧은'": '짧은', "'마지막에'": '마지막에', "'1구로 끝난/끝나고'": r'1구로 끝', "설명문형 '…가 끝나고'": r'끝나고',
        '종료 방식 용어(에이스·폴트·아웃·네트·위너 등)': '|'.join(BR.FINISH_WORDS), '실수·범실·결정타': '실수|범실|결정타|결정구',
        "'1구 만에 자신의 서브 포인트를 가져갑니다'": '1구 만에 자신의 서브 포인트를 가져갑니다', "'12구 이상 이어진 긴'": '12구 이상 이어진 긴'}
S = {}
for var in ('pos', 'name'):
    rs = [x for x in rows if x['variant'] == var]; N = len(rs); d = {}
    for v in ('v2', 'v3'):
        T = [x[v]['text'] for x in rs]
        e = {'fallback': sum(x[v]['fallback'] for x in rs), 'faithful_to_pred': sum(faithful(x[v]['claims'], x['clean']) for x in rs),
             'states': {f: sum(x[v]['claims'][f] is not None for x in rs) for f in ('server', 'winner', 'count', 'phase')}}
        for lab, asm in (('original', False), ('assumed7', True)):
            J = [judge(x[v]['claims'], x, asm) for x in rs]
            e[lab] = {k: round(sum(j[k] is True for j in J) / N, 3) for k in ('server_ok', 'winner_ok', 'count_ok', 'phase_ok', 'all_ok')}
        e['problem_expressions'] = {k: sum(bool(re.search(p, t)) for t in T) for k, p in PROB.items()}
        e['seonsu_per_sentence'] = round(sum(t.count('선수') for t in T) / N, 2)
        e['same_name_twice'] = sum(any(len(re.findall(re.escape(nm) + r'(?![A-Za-z])', t)) > 1 for nm in set(x['names3'].values())) for x, t in zip(rs, T))
        e['mean_chars'] = round(sum(len(t) for t in T) / N, 1)
        e['distinct_texts'] = len(set(T)); tm = Counter(x[v]['tmpl'] for x in rs); e['distinct_templates'] = len(tm)
        e['top_template_share'] = round(tm.most_common(1)[0][1] / N, 3); e['template_entropy_bits'] = round(-sum(c / N * math.log2(c / N) for c in tm.values()), 2)
        consec = lambda key: sum(1 for a, b in zip(rs, rs[1:]) if a['match_id'] == b['match_id'] and key(a) == key(b))
        npairs = sum(1 for a, b in zip(rs, rs[1:]) if a['match_id'] == b['match_id'])
        skel = lambda x, vv=v: re.sub(r'\d+', '#', x[vv]['text'].replace(x['names3']['위쪽'], 'X').replace(x['names3']['아래쪽'], 'X').replace('위쪽 선수', 'X').replace('아래쪽 선수', 'X')) if vv == 'v3' else re.sub(r'\d+', '#', x[vv]['tmpl'] or '')
        e['consecutive_same_template'] = f"{consec(lambda x, vv=v: x[vv]['tmpl'])}/{npairs}"; e['consecutive_same_text'] = f"{consec(lambda x, vv=v: x[vv]['text'])}/{npairs}"
        e['consecutive_same_skeleton'] = f"{consec(skel)}/{npairs}"
        if v == 'v2':
            e['outputs_from_v2_N_patterns'] = sum(1 for x in rs if TREV.get(f"{x['v2']['tmpl']}|{x['v2']['sit']}/{x['v2']['side']}", {}).get('방송사용가능(Y/N)') == 'N')
            e['outputs_from_v2_score_le2'] = sum(1 for x in rs if int(TREV.get(f"{x['v2']['tmpl']}|{x['v2']['sit']}/{x['v2']['side']}", {}).get('자연스러움(1-5)', 9)) <= 2)
        d[v] = e
    na = [x['v3_noavoid'] for x in rs]
    d['v3_noavoid_consecutive_same_template'] = f"{sum(1 for a, b, x, y in zip(na, na[1:], rs, rs[1:]) if x['match_id'] == y['match_id'] and a['tmpl'] == b['tmpl'])}/{sum(1 for a, b in zip(rs, rs[1:]) if a['match_id'] == b['match_id'])}"
    d['v3_first_honorific_all_pass'] = sum(x['v3_first']['verdict'] == 'pass' for x in rs)
    d['v3_check_pass'] = sum(x['v3']['verdict'] == 'pass' for x in rs)
    d['facts_identical_v2_v3'] = sum((x['v2']['claims']['server'], x['v2']['claims']['winner'], x['v2']['claims']['count']) == (x['v3']['claims']['server'], x['v3']['claims']['winner'], x['v3']['claims']['count']) for x in rs)
    d['phase_stated_v2_vs_v3'] = {'v2만': sum(x['v2']['claims']['phase'] is not None and x['v3']['claims']['phase'] is None for x in rs), 'v3만': sum(x['v3']['claims']['phase'] is not None and x['v2']['claims']['phase'] is None for x in rs)}
    d['situation_counts'] = dict(Counter(f"{x['v3']['sit']}/{x['v3']['side']}" for x in rs))
    S[var] = d
S['note'] = '검증 340·사람 평가(40쌍+36문형)는 v3 설계에 쓰인 개발 데이터 — 독립 성능 검증 아님. 사실 정확도(정답 대조)는 VLM 예측에 좌우되며 v2·v3 동일해야 정상.'
(HERE / 'results/compare_v2_v3.json').write_text(json.dumps(S, ensure_ascii=False, indent=1))
with open(HERE / 'results/v2_v3_outputs.jsonl', 'w') as f:
    for x in rows: f.write(json.dumps({k: v for k, v in x.items() if not k.startswith('_')}, ensure_ascii=False) + '\n')

# 근거 없는 표현 점검표(출력 단위)
with open(HERE / 'results/unsupported_expressions.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['variant', 'expression', 'v2_outputs', 'v3_outputs'])
    for var in ('pos', 'name'):
        for k in PROB: w.writerow([var, k, S[var]['v2']['problem_expressions'][k], S[var]['v3']['problem_expressions'][k]])

# 대표 20쌍(name 변형): 사람 평가에서 지적된 클립 5개 + 상황·득점 쪽별 1개씩(결정적 선택: 경기·순서 정렬 후 첫 항목)
KEY = json.loads((EXP / 'tennisvl-commentary-bridge-v2-20261128/private/blind_key.json').read_text())
flag = {'P18': '랠리를 마무리하며(결정타 암시)', 'P24': '랠리를 마무리하며', 'P37': '리턴 단계(타구 수 오류 구체화)', 'P38': "리턴 단계·'포인트' 반복", 'P26': '1구 만에(에이스 누락)'}
nm = [x for x in rows if x['variant'] == 'name']; byid = {x['id']: x for x in nm}; chosen = []
for pid, why in flag.items(): chosen.append((byid[KEY[pid]['clip_id']], f'사람 평가 {pid}: {why}'))
seen = {c[0]['id'] for c in chosen}; groups = defaultdict(list)
for x in nm: groups[(x['v3']['sit'], x['v3']['side'])].append(x)
for g in sorted(groups, key=lambda g: -len(groups[g])):
    for x in groups[g]:
        if x['id'] not in seen and x['v2']['text'] != x['v3']['text']: chosen.append((x, f'상황 {g[0]}/{g[1]}')); seen.add(x['id']); break
for x in nm:   # 20개 채우기: v2 가 N 문형이었던 출력 우선
    if len(chosen) >= 20: break
    if x['id'] not in seen and TREV.get(f"{x['v2']['tmpl']}|{x['v2']['sit']}/{x['v2']['side']}", {}).get('방송사용가능(Y/N)') == 'N': chosen.append((x, 'v2 방송 불가 문형')); seen.add(x['id'])
chosen = chosen[:20]
with open(HERE / 'results/representative_20.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['no', '선정 이유', 'clip_id', 'VLM예측(서버/득점/타구/국면)', '원본정답(서버/득점/타구/국면)', 'v2', 'v3', 'v3(첫 언급 선수 호칭)', 'v2 문형 평가(점수/YN)', '사실(v2=v3)', '원본정답 대비 득점자'])
    for i, (x, why) in enumerate(chosen, 1):
        p, g = x['pred'], x['gold']; tr = TREV.get(f"{x['v2']['tmpl']}|{x['v2']['sit']}/{x['v2']['side']}", {})
        w.writerow([i, why, x['id'], f"{p.get('server')}/{p.get('point_winner')}/{p.get('shot_count')}/{p.get('end_phase')}", f"{g['server']}/{g['point_winner']}/{g['shot_count']}/{g['end_phase']}",
                    x['v2']['text'], x['v3']['text'], x['v3_first']['text'], f"{tr.get('자연스러움(1-5)', '')}/{tr.get('방송사용가능(Y/N)', '')}",
                    (x['v2']['claims']['server'], x['v2']['claims']['winner'], x['v2']['claims']['count']) == (x['v3']['claims']['server'], x['v3']['claims']['winner'], x['v3']['claims']['count']),
                    '일치' if x['v3']['claims']['winner'] == g['point_winner'] else '불일치(VLM 예측 오류 또는 라벨)'])

# 기존 v2 문형별 수정 내역
REASON = {'V01': '설명문형 · 2/N → 서브 한 방(에이스 단정 안 함)', 'V02': "'1구로 끝난 포인트' 설명문 → 제거", 'V03': "'…1구로 끝나고' 설명문 → 득점자 앞 중계체", 'V04': '설명문·목적어 생략 → 제거',
          'V05': "'포인트가 끝나고' → '승부가 납니다' 두 문장 분리", 'V06': "'리턴 단계' 분석 용어·'포인트' 반복 → 제거", 'V07': "'끝난 포인트에서' 장황 → 득점자 앞", 'V08': "'리턴 단계' → 제거",
          'V09': '기계적 → 득점자 앞 + 지켜냅니다', 'V10': '설명문 → 득점자 앞', 'V12': "'짧은' 제거 → '{n}구 만에'", 'V13': "'랠리를 마무리하며'(결정타 암시) 제거", 'V15': "'짧은'·목적어 생략 → 제거",
          'V16': "'짧은' 제거", 'V19': "'랠리를 마무리하며' 제거", 'V21': "'마지막에' 제거", 'V31': "'단계' 분석 용어 → '서브와 리턴에서 승부'", 'V32': "'단계'·목적어 생략 → 제거",
          'V33': "'랠리로 이어진 포인트에서' 설명문 → '랠리 끝에'", 'V34': '설명문 → 득점자 앞'}
TPL = list(csv.DictReader(open(EXP / 'tennisvl-commentary-final-review-20261128/template_review.csv', encoding='utf-8-sig')))
with open(HERE / 'results/pattern_changes.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['v2_id', 'situation/side', 'v2_문형', 'v2_자연스러움', 'v2_방송가능', 'v2_검증340사용', 'v2_권고', 'v3_조치', 'v3_가장_가까운_문형', 'v3_같은상황_문형수', '변경 이유'])
    for t in TPL:
        sit, side = t['situation/side'].split('/'); opts = V3.BANK[(sit, side)]; v2t = re.sub(r'\{([SR])(이|은|을|와|의)\}', r'{\1}', t['문형'])
        best = max(opts, key=lambda o: difflib.SequenceMatcher(None, v2t, o).ratio()); ratio = difflib.SequenceMatcher(None, v2t, best).ratio()
        act = '제거·재작성' if t['방송사용가능(Y/N)'] == 'N' else ('수정' if t['template_id'] in REASON else '유지(호칭 제거·조사 없는 중계체로 변환)')
        w.writerow([t['template_id'], t['situation/side'], t['문형'], t['자연스러움(1-5)'], t['방송사용가능(Y/N)'], t['검증340_사용횟수(pos, 상황별)'], t['권고'], act, best, len(opts),
                    REASON.get(t['template_id'], "이름 뒤 조사 제거('{S이}'→'{S}, '), 표현 유지·간결화") + f' (유사도 {ratio:.2f})'])
print(json.dumps(S, ensure_ascii=False, indent=1))
