"""r1/epoch2 저장 예측(검증 340) → 연결기 v1(기존, 데모와 동일) vs v2(개선) 해설 비교(CPU, 모델 추론 없음).
입력 구성은 서비스 데모와 같음(포/백 불확실 억제). 변형: pos(배포, 위치 표현) / name(가정: 위치→선수 매핑이 메타데이터로 주어짐).
판정: 두 버전 모두 같은 read_claims(문장 재해석)로 서버·득점자·타구 수·국면을 읽어 (a) 입력(예측)과 (b) 정답(원본 / 7건 보정 가정)에 대조.
출력: results/commentary_v1_v2.jsonl, results/compare.json, results/side_by_side.csv, results/representative.csv,
      review/human_review_pairs.csv(블라인드), review/human_review_templates_v2.csv, private/blind_key.json"""
import csv, json, math, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent; EXP = HERE.parent; PROJ = EXP.parent
sys.path.insert(0, str(HERE)); import bridge_v2 as V2  # noqa: E402
BR = V2.BR
PRED = EXP / 'tennisvl-qlora-20261128/results/eval/tvl_val__r1-epoch2.jsonl'
META = {json.loads(l)['clip_id']: json.loads(l) for l in open(EXP / 'tennisvl-qlora-20261128/data/val.jsonl')}
A7 = {i['clip_id']: i['assumed_point_winner'] for i in json.loads((EXP / 'tennisvl-val-sensitivity-20261128/assumed_labels_7.json').read_text())['items']}
DEMO = {x['id']: x['commentary'] for x in json.loads((PROJ / 'service-demo-tvl-20261128/demo_tvl_data.json').read_text())['items'] if x['dataset'].startswith('TennisVL')}
OTHER = {'위쪽': '아래쪽', '아래쪽': '위쪽'}
for d in ('results', 'review', 'private'): (HERE / d).mkdir(exist_ok=True)


def demo_key(s):
    import hashlib
    k = re.sub(r'[^A-Za-z0-9_\-]', '_', s); return k if len(k) <= 120 else k[:100] + '_' + hashlib.sha1(s.encode()).hexdigest()[:10]


def players_map(cid, gs):
    m = META[cid]; sn = lambda f: (' '.join(f.split()[-2:]) if len(f.split()) > 2 and f.split()[-2].lower() in ('de', 'van', 'von', 'del', 'da', 'di', 'le') else f.split()[-1]) + ' 선수'
    return {gs: sn(m['server_name']), OTHER[gs]: sn(m['returner_name'])}


def make_input(p, players):   # build_demo_tvl.val_items 와 동일
    inp = {'server': p.get('server'), 'point_winner': p.get('point_winner'), 'rally_count': p.get('shot_count'), 'last_shot': p.get('last_shot'),
           'serve_or_rally': p.get('end_phase'), 'players': players}
    if p.get('last_shot') in ('포핸드', '백핸드'): inp['uncertain'] = ['last_shot']
    return inp


def input_violations(text, clean, players):
    """입력(검증된 필드) 기준으로 문장에 근거 없는 내용이 있는가 — v2 점검 규칙을 v1·v2 양쪽에 같은 잣대로 적용(문장-입력 대조 부분 포함)."""
    c = {k: v for k, v in clean.items()}
    chk = V2.check_v2(text, c, players); return chk['errors']


def judge(cl, r, players, assumed):
    g = r['gold']; gw = A7.get(r['id'], g['point_winner']) if assumed else g['point_winner']
    pos = lambda nm: next((p for p in ('위쪽', '아래쪽') if BR.name_of(p, players) == nm), None)
    J = {'server_ok': (pos(cl['server']) == g['server']) if cl['server'] else None, 'winner_ok': (pos(cl['winner']) == gw) if cl['winner'] else None}
    if cl['count']:
        n, plus = cl['count']; gs = g['shot_count']; J['count_ok'] = (gs >= 12) if plus else n == gs; J['count_diff'] = 0 if (plus and gs >= 12) else abs(n - gs)
    else: J['count_ok'] = None; J['count_diff'] = None
    J['phase_ok'] = (cl['phase'] == g['end_phase']) if cl['phase'] else None
    crit = J['server_ok'] is False or J['winner_ok'] is False; major = J['count_diff'] is not None and J['count_diff'] >= 2
    minor = J['count_diff'] == 1 or J['phase_ok'] is False
    J['severity'] = 'critical' if crit else 'major' if major else 'minor' if minor else 'none'
    return J


def placeholder_v1(text, players, p):
    t = text
    for pos in ('위쪽', '아래쪽'): t = t.replace(BR.name_of(pos, players), '{S}' if pos == p.get('server') else '{R}')
    return re.sub(r'\d+', '#', t)


R = [json.loads(l) for l in open(PRED)]; assert len(R) == 340
rows = []
for r in R:
    p = r.get('pred') or {}
    for var in ('pos', 'name'):
        pl = {} if var == 'pos' else players_map(r['id'], r['gold']['server'])
        inp = make_input(p, pl); b1 = BR.bridge(inp); b2 = V2.bridge_v2(inp, seed_key=r['id'])
        t1 = b1.get('text') or b1.get('fallback_text') or ''; t2 = b2['text']
        names = [BR.name_of(x, pl) for x in ('위쪽', '아래쪽')]
        rows.append({'id': r['id'], 'match_id': r['match_id'], 'variant': var, 'pred': p, 'gold': r['gold'], 'players': pl, 'clean': b1['clean'],
                     'v1': {'text': t1, 'route': b1['route'], 'claims': V2.read_claims(t1, names), 'tmpl': placeholder_v1(t1, pl, p)},
                     'v2': {'text': t2, 'route': b2['route'], 'claims': V2.read_claims(t2, names), 'tmpl': b2.get('template'), 'sit': b2.get('situation'), 'side': b2.get('side'),
                            'fallback': 'replaced_after' in (b2.get('check') or {})}})
assert sum(DEMO[demo_key(x['id'])] == x['v1']['text'] for x in rows if x['variant'] == 'pos') == 340, 'v1 재현 실패'
with open(HERE / 'results/commentary_v1_v2.jsonl', 'w') as f:
    for x in rows: f.write(json.dumps(x, ensure_ascii=False) + '\n')


def order_key(cid):
    m = re.search(r'_(\d+)_(\d+)$', cid); return int(m.group(1)) if m else 0


def evaluate(var, ver, assumed):
    X = [x for x in rows if x['variant'] == var]; n = len(X)
    J = [judge(x[ver]['claims'], x, x['players'], assumed) for x in X]
    stated = lambda k: sum(j[k] is not None for j in J)
    acc = lambda k: (round(sum(j[k] is True for j in J) / max(1, stated(k)), 4), stated(k))
    S = BR.name_of
    rep = sum((x[ver]['text'].count(S(x['pred']['server'], x['players'])) > 1) or
              (x['pred']['point_winner'] != x['pred']['server'] and x[ver]['text'].count(S(x['pred']['point_winner'], x['players'])) > 1) for x in X)
    texts = [x[ver]['text'] for x in X]; tm = [x[ver]['tmpl'] for x in X]; ct, cm = Counter(texts), Counter(tm)
    ent = -sum(v / n * math.log2(v / n) for v in cm.values())
    bym = defaultdict(list)
    for x in X: bym[x['match_id']].append(x)
    adj_t = adj_x = pairs = 0
    for v in bym.values():
        v.sort(key=lambda x: order_key(x['id']))
        for a, b in zip(v, v[1:]): pairs += 1; adj_t += a[ver]['tmpl'] == b[ver]['tmpl']; adj_x += a[ver]['text'] == b[ver]['text']
    viol = [input_violations(x[ver]['text'], x['clean'], x['players']) for x in X]
    vc = Counter(re.sub(r'\(.*|\{.*|\[.*', '', e).strip() for v in viol for e in v)
    phase_bad_2 = sum(x['gold']['shot_count'] == 2 and x['gold']['end_phase'] == '서브 종료' and x[ver]['claims']['phase'] == '랠리 종료' for x in X)
    return {'fact_server': acc('server_ok'), 'fact_winner': acc('winner_ok'), 'fact_count_exact': acc('count_ok'),
            'fact_count_within1': round(sum(j['count_diff'] is not None and j['count_diff'] <= 1 for j in J) / max(1, stated('count_ok')), 4),
            'fact_phase': acc('phase_ok'), 'all_stated_facts_ok': round(sum(j['severity'] == 'none' for j in J) / n, 4),
            'severity': dict(Counter(j['severity'] for j in J)), 'gold2_serve_end_called_rally': phase_bad_2,
            'info_stated': {'server': stated('server_ok'), 'winner': stated('winner_ok'), 'count': stated('count_ok'), 'phase': stated('phase_ok')},
            'unsupported_vs_input(점검 규칙 위반 문장 수)': sum(bool(v) for v in viol), 'unsupported_types': dict(vc),
            'fh_bh_in_text': sum(('포핸드' in t or '백핸드' in t) for t in texts), 'hangul_count_words': sum(bool(re.search(V2.HANGUL_COUNT, t)) for t in texts),
            'fallback_safe_sentence': sum(x[ver].get('fallback', False) for x in X),
            'name_repeated_in_commentary': rep, 'distinct_text_ratio': round(len(ct) / n, 4), 'cross_point_duplicate_rate': round(sum(v for v in ct.values() if v > 1) / n, 4),
            'n_templates_used': len(cm), 'top_template_share': round(cm.most_common(1)[0][1] / n, 4), 'template_entropy_bits': round(ent, 3),
            'adjacent_same_template_in_match': round(adj_t / pairs, 4), 'adjacent_same_text_in_match': round(adj_x / pairs, 4),
            'mean_chars': round(sum(map(len, texts)) / n, 1), 'mean_words': round(sum(len(t.split()) for t in texts) / n, 1)}, J


res = {'note': 'r1/epoch2 저장 예측만 사용(새 추론 없음). 7건 보정은 민감도(가상 라벨). 자연스러움은 자동 지표로 확정하지 않음. 검증 340 반복 사용 → 낙관 편향 가능. 공식 테스트·AF 미사용.',
       'v1_reproduces_demo': '340/340'}
JS = {}
for var in ('pos', 'name'):
    for lab, a in (('original', False), ('assumed7', True)):
        for ver in ('v1', 'v2'):
            m, J = evaluate(var, ver, a); res.setdefault(var, {}).setdefault(lab, {})[ver] = m; JS[(var, lab, ver)] = J
        J1, J2 = JS[(var, lab, 'v1')], JS[(var, lab, 'v2')]
        b = sum(x['severity'] == 'none' and y['severity'] != 'none' for x, y in zip(J1, J2)); c = sum(y['severity'] == 'none' and x['severity'] != 'none' for x, y in zip(J1, J2)); mm = b + c
        res[var][lab]['paired_all_facts_ok'] = {'v1_only': b, 'v2_only': c, 'mcnemar_p': round(min(1.0, 2 * sum(math.comb(mm, k) for k in range(min(b, c) + 1)) / 2 ** mm), 6) if mm else 1.0}
        res[var][lab]['winner_claim_changed_v1_v2'] = sum(x['v1']['claims']['winner'] != x['v2']['claims']['winner'] for x in rows if x['variant'] == var)
        res[var][lab]['server_claim_changed_v1_v2'] = sum(x['v1']['claims']['server'] != x['v2']['claims']['server'] for x in rows if x['variant'] == var)
(HERE / 'results/compare.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))

# 나란히 표
P = [x for x in rows if x['variant'] == 'pos']; N = {x['id']: x for x in rows if x['variant'] == 'name'}
with open(HERE / 'results/side_by_side.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['clip_id', 'pred(서버/득점/타구수/국면)', 'gold(서버/득점/타구수/국면)', 'assumed7_winner', 'v1_text', 'v2_text', 'v2_name_text', 'v1_sev', 'v2_sev', 'situation'])
    for k, x in enumerate(P):
        p, g = x['pred'], x['gold']
        w.writerow([x['id'], f"{p.get('server')}/{p.get('point_winner')}/{p.get('shot_count')}/{p.get('end_phase')}", f"{g['server']}/{g['point_winner']}/{g['shot_count']}/{g['end_phase']}",
                    A7.get(x['id'], ''), x['v1']['text'], x['v2']['text'], N[x['id']]['v2']['text'], JS[('pos', 'original', 'v1')][k]['severity'], JS[('pos', 'original', 'v2')][k]['severity'], x['v2']['sit'] + '/' + x['v2']['side']])
# 대표 20: 상황(구간×득점 쪽)별 1개씩(정렬 후 고정 시드), 남는 자리는 v1 국면 오류가 고쳐진 사례
rng = random.Random(20261128); groups = defaultdict(list)
for k, x in enumerate(P): groups[(x['v2']['sit'], x['v2']['side'])].append(k)
order = ['n1', 'n2s', 'n2', 'n34', 'n58', 'n911', 'n12', 'ps', 'pr', 'none']
chosen = []
for sit in order:
    for side in ('srv', 'ret'):
        if groups.get((sit, side)): ks = sorted(groups[(sit, side)]); rng.shuffle(ks); chosen.append(ks[0])
# 남는 자리: 아직 안 보인 v2 문형을 1개씩(문형 다양성 예시) → 그래도 남으면 v1 국면 오류가 고쳐진 사례
shown = {P[k]['v2']['tmpl'] for k in chosen}; bytm = defaultdict(list)
for k, x in enumerate(P): bytm[x['v2']['tmpl']].append(k)
for t in sorted(bytm):
    if len(chosen) >= 17: break
    if t not in shown: ks = sorted(bytm[t]); rng.shuffle(ks); chosen.append(ks[0]); shown.add(t)
fixed = sorted(k for k in range(340) if JS[('pos', 'original', 'v1')][k]['phase_ok'] is False and JS[('pos', 'original', 'v2')][k]['phase_ok'] is not False and k not in chosen); rng.shuffle(fixed)
chosen += fixed[:max(0, 20 - len(chosen))]
with open(HERE / 'results/representative.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['no', 'situation', 'clip_id', 'pred(서버/득점/타구수/국면)', 'gold', 'v1_text', 'v1_sev', 'v2_text', 'v2_sev', 'v2_name_text'])
    for i, k in enumerate(chosen, 1):
        x = P[k]; p, g = x['pred'], x['gold']
        w.writerow([i, x['v2']['sit'] + '/' + x['v2']['side'], x['id'], f"{p.get('server')}/{p.get('point_winner')}/{p.get('shot_count')}/{p.get('end_phase')}",
                    f"{g['server']}/{g['point_winner']}/{g['shot_count']}/{g['end_phase']}", x['v1']['text'], JS[('pos', 'original', 'v1')][k]['severity'],
                    x['v2']['text'], JS[('pos', 'original', 'v2')][k]['severity'], N[x['id']]['v2']['text']])
res['representative'] = [P[k]['id'] for k in chosen]
# 사람 평가(블라인드): 상황별 층화 40쌍(name 변형 — 실제 방송 형태에 가까움), A/B 순서 무작위
br = random.Random(11); pool = []
for key, ks in sorted(groups.items()):
    ks = sorted(ks); br.shuffle(ks); pool += ks[:max(2, round(40 * len(ks) / 340))]
pool = sorted(set(pool)); br.shuffle(pool); pool = pool[:40]; keymap = {}
with open(HERE / 'review/human_review_pairs.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['review_id', 'clip_id(영상 확인용)', '해설_A', '해설_B', 'A_자연스러움(1-5)', 'B_자연스러움(1-5)', 'A_반복감(1-5, 높을수록 덜 반복적)', 'B_반복감', '선호(A/B/같음)', 'A_사실 오류(영상 기준)', 'B_사실 오류', '메모'])
    for i, k in enumerate(pool, 1):
        x = N[P[k]['id']]; flip = br.random() < 0.5; a, b = ('v2', 'v1') if flip else ('v1', 'v2'); rid = f'P{i:02d}'
        keymap[rid] = {'clip_id': x['id'], 'A': a, 'B': b}; w.writerow([rid, x['id'], x[a]['text'], x[b]['text']] + [''] * 8)
(HERE / 'private/blind_key.json').write_text(json.dumps(keymap, ensure_ascii=False, indent=1))
used = Counter(x['v2']['tmpl'] for x in P)
with open(HERE / 'review/human_review_templates_v2.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['template_id', 'situation/side', '문형', '예문', '검증 340 사용 횟수', '자연스러움(1-5)', '어색한 부분', '방송 사용 가능(Y/N)'])
    i = 0
    for (sit, side), opts in V2.BANK.items():
        for t in opts:
            i += 1; w.writerow([f'V{i:02d}', f'{sit}/{side}', t, V2.fill(t, 'Kenin 선수', 'Muguruza 선수', {'n1': 1, 'n2s': 2, 'n2': 2, 'n34': 3, 'n58': 6, 'n911': 10, 'n12': 12}.get(sit)), used.get(t, 0), '', '', ''])
res['human_review'] = {'pairs': len(pool), 'templates': i}
(HERE / 'results/compare.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps(res, ensure_ascii=False, indent=1))
