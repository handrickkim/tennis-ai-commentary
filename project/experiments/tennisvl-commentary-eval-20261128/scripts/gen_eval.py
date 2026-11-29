"""r1/epoch2 vs S2/epoch2 — 저장 예측(검증 340)만으로 최종 한국어 해설을 만들고 사실 정확성·환각·반복성을 비교(CPU, 모델 추론 없음).

해설 생성 = 서비스 데모(service-demo-tvl-20261128/build_demo_tvl.py)와 동일 경로:
  commentary-bridge-tvl-20261128/bridge.py(5필드 연결기, 수정 없이 import) + 같은 입력 구성 + 포핸드/백핸드 '불확실' 억제(UNCERTAIN_FH_BH=True).
  재현 확인: r1/epoch2 해설이 데모 저장 해설(demo_tvl_data.json)과 340/340 동일해야 진행.
변형:
  pos  (기본, 배포 설정): 선수 이름 매핑 없음 → '위쪽 선수/아래쪽 선수'
  name (가정 변형): 위치→선수 매핑이 경기 메타데이터로 주어진다고 가정(val.jsonl server_name/returner_name + 정답 서버 위치로 매핑).
        모델 입력·예측은 동일하고 표시 이름만 바뀜. 이름 사실 평가용이며 배포 성능이 아님.
사실 판정은 '생성된 문장'을 정규식으로 다시 읽어서 함(입력값이 아니라 실제 문장 기준). 정답 = 원본 라벨(기본) / 7건 보정 가정(민감도).
출력: results/commentary_<sys>_<variant>.jsonl, results/fact_eval.json, results/side_by_side_all.csv, results/side_by_side_winner_diff.csv"""
from __future__ import annotations
import csv, json, math, random, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent; PROJ = EXP.parent
sys.path.insert(0, str(EXP / 'commentary-bridge-tvl-20261128'))
import bridge as BR  # noqa: E402

SYS = {'r1/epoch2': EXP / 'tennisvl-qlora-20261128/results/eval/tvl_val__r1-epoch2.jsonl',
       's2/epoch2': EXP / 'tennisvl-s2clean-20261128/results/eval/tvl_val__s2-epoch2.jsonl'}
META = {json.loads(l)['clip_id']: json.loads(l) for l in open(EXP / 'tennisvl-qlora-20261128/data/val.jsonl')}
A7 = {i['clip_id']: i['assumed_point_winner'] for i in json.loads((EXP / 'tennisvl-val-sensitivity-20261128/assumed_labels_7.json').read_text())['items']}
PT = {r['clip_id']: r for r in csv.DictReader(open(EXP / 'tennisvl-r1-error-analysis-20261128/point_table.csv', encoding='utf-8-sig'))}
DEMO = {x['id']: x for x in json.loads((PROJ / 'service-demo-tvl-20261128/demo_tvl_data.json').read_text())['items'] if x['dataset'].startswith('TennisVL')}
OTHER = {'위쪽': '아래쪽', '아래쪽': '위쪽'}


def surname(full): return full.strip().split()[-1]


def players_map(cid, gold_server):
    m = META[cid]; return {gold_server: f"{surname(m['server_name'])} 선수", OTHER[gold_server]: f"{surname(m['returner_name'])} 선수"}


def make_input(p, players):   # build_demo_tvl.val_items 와 같은 구성(players 만 변형)
    inp = {'server': p.get('server'), 'point_winner': p.get('point_winner'), 'rally_count': p.get('shot_count'),
           'last_shot': p.get('last_shot'), 'serve_or_rally': p.get('end_phase'), 'players': players}
    if p.get('last_shot') in ('포핸드', '백핸드'): inp['uncertain'] = ['last_shot']
    return inp


# ---------- 생성 문장 다시 읽기 ----------
def parse(text):
    f = {}
    m = re.search(r'^(.+?)(?:이|가) 서브한 포인트', text) or re.search(r'^(.+?)의 서브와 리턴 단계', text)
    f['server'] = m.group(1) if m else None
    m = re.search(r'([^\s,]+(?: 선수)?)(?:이|가) (?:포인트를 가져갑니다|득점합니다)', text)
    f['winner'] = m.group(1) if m else None
    m = re.search(r'(\d+)구( 이상)?', text); f['count'] = (int(m.group(1)), bool(m.group(2))) if m else None
    if '1구로 끝났고' in text or '서브와 리턴 단계' in text: f['phase'] = '서브 종료'
    elif '랠리' in text: f['phase'] = '랠리 종료'
    else: f['phase'] = None
    f['fh_bh'] = [w for w in ('포핸드', '백핸드') if w in text]
    return f


def who(label, players):   # 문장 속 선수 표현 → 위치
    for pos, nm in players.items():
        if label == nm: return pos
    for pos in ('위쪽', '아래쪽'):
        if label == f'{pos} 선수': return pos
    return None


def judge(text, r, players, assumed):
    g = r['gold']; gw = A7.get(r['id'], g['point_winner']) if assumed else g['point_winner']; f = parse(text); J = {}
    sp, wp = who(f['server'], players), who(f['winner'], players)
    J['server_stated'] = sp is not None; J['server_ok'] = sp == g['server'] if sp else None
    J['winner_stated'] = wp is not None; J['winner_ok'] = wp == gw if wp else None
    if f['count']:
        n, plus = f['count']; gs = g['shot_count']; J['count_stated'] = True
        J['count_ok'] = (gs >= 12) if plus else (n == gs); J['count_absdiff'] = 0 if (plus and gs >= 12) else abs(n - gs)
    else: J['count_stated'] = False; J['count_ok'] = None; J['count_absdiff'] = None
    J['phase_stated'] = f['phase'] is not None; J['phase_ok'] = (f['phase'] == g['end_phase']) if f['phase'] else None
    J['fh_bh_restored'] = bool(f['fh_bh'])
    crit = J['server_ok'] is False or J['winner_ok'] is False
    major = J['count_absdiff'] is not None and J['count_absdiff'] >= 2
    minor = (J['count_absdiff'] == 1) or J['phase_ok'] is False
    J['severity'] = 'critical' if crit else 'major' if major else 'minor' if minor else 'none'
    J['all_stated_ok'] = J['severity'] == 'none'
    return J


def placeholder(text, players, p):
    t = text
    for pos in ('위쪽', '아래쪽'):
        nm = players.get(pos) or f'{pos} 선수'
        tag = '{S}' if pos == p.get('server') else '{R}'
        t = t.replace(nm, tag)
    return re.sub(r'\d+', '#', t)


def diversity(texts, phs):
    n = len(texts); c = Counter(texts); cp = Counter(phs)
    ent = -sum(v / n * math.log2(v / n) for v in cp.values())
    sents = [len([s for s in re.split(r'(?<=[.!?])\s+', t) if s]) for t in texts]
    return {'n': n, 'distinct_text_ratio': round(len(c) / n, 4), 'cross_point_duplicate_rate': round(sum(v for v in c.values() if v > 1) / n, 4),
            'n_templates(이름·숫자 자리표시)': len(cp), 'top_template_share': round(cp.most_common(1)[0][1] / n, 4), 'template_entropy_bits': round(ent, 3),
            'top_templates': cp.most_common(6), 'intra_repeat_rate(6자 이상 구절 반복)': round(sum(bool(re.search(r'(.{6,}).*\1', p)) for p in phs) / n, 4),
            'mean_chars': round(sum(map(len, texts)) / n, 1), 'sentences_per_text': dict(Counter(sents))}


def run():
    out = {'note': '해설=5필드 규칙 연결기(데모와 동일). 사실 판정은 생성 문장 재해석 기준. 7건 보정은 민감도(가상 라벨). 검증 340 재사용 → 낙관 편향 가능. 공식 테스트·AF 미사용.'}
    S = {k: {json.loads(l)['id']: json.loads(l) for l in open(v)} for k, v in SYS.items()}
    ids = sorted(S['r1/epoch2']); assert set(ids) == set(S['s2/epoch2']) == set(META) and len(ids) == 340
    gen = {}
    for sysname, D in S.items():
        for var in ('pos', 'name'):
            rows = []
            for i in ids:
                r = D[i]; pl = {} if var == 'pos' else players_map(i, r['gold']['server'])
                inp = make_input(r.get('pred') or {}, pl); b = BR.bridge(inp)
                text = b.get('text') or b.get('fallback_text') or ''
                rows.append({'id': i, 'match_id': r['match_id'], 'system': sysname, 'variant': var, 'pred': r.get('pred'), 'gold': r['gold'], 'players': pl,
                             'route': b['route'], 'notes': b.get('notes'), 'bridge_check': b.get('check'), 'text': text})
            gen[(sysname, var)] = rows
            with open(ROOT / f"results/commentary_{sysname.replace('/', '-')}_{var}.jsonl", 'w') as f:
                for x in rows: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    # 재현 확인: 데모 저장 해설과 동일한가
    demo_match = sum(BR_key(x['id']) in DEMO and DEMO[BR_key(x['id'])]['commentary'] == x['text'] for x in gen[('r1/epoch2', 'pos')])
    out['reproduction_check'] = {'r1e2_pos_equals_demo_saved': f'{demo_match}/340'}
    assert demo_match == 340, demo_match

    def ev(rows, assumed):
        J = [judge(x['text'], {'id': x['id'], 'gold': x['gold']}, x['players'], assumed) for x in rows]; n = len(J)
        rate = lambda k: (round(sum(j[k] is True for j in J) / max(1, sum(j[k] is not None for j in J)), 4), sum(j[k] is not None for j in J))
        sev = Counter(j['severity'] for j in J)
        pw_wrong = [j for x, j in zip(rows, J) if x['pred'].get('point_winner') != (A7.get(x['id'], x['gold']['point_winner']) if assumed else x['gold']['point_winner'])]
        return J, {'n': n, 'route': dict(Counter(x['route'] for x in rows)),
                   'fact_server_ok(정확도, 언급수)': rate('server_ok'), 'fact_winner_ok': rate('winner_ok'), 'fact_count_exact': rate('count_ok'),
                   'fact_count_within1': (round(sum(j['count_absdiff'] is not None and j['count_absdiff'] <= 1 for j in J) / max(1, sum(j['count_stated'] for j in J)), 4), sum(j['count_stated'] for j in J)),
                   'fact_phase_ok': rate('phase_ok'), 'count_omitted(충돌로 버림)': sum(not j['count_stated'] for j in J),
                   'all_stated_facts_ok': round(sum(j['all_stated_ok'] for j in J) / n, 4), 'critical_free(서버·득점자 모두 맞음)': round(sum(j['severity'] != 'critical' for j in J) / n, 4),
                   'severity': dict(sev), 'fh_bh_restored': sum(j['fh_bh_restored'] for j in J),
                   'input_unsupported_content(연결기 점검 실패)': sum((x['bridge_check'] or {}).get('verdict') == 'error' for x in rows),
                   'propagation': {'pred_winner_wrong': len(pw_wrong), 'commentary_states_wrong_winner': sum(j['winner_ok'] is False for j in pw_wrong),
                                   'held_or_no_winner': sum(j['winner_ok'] is None for j in pw_wrong)},
                   'by_len': {k: round(sum(j['all_stated_ok'] for x, j in zip(rows, J) if f(x['gold']['shot_count'])) / max(1, sum(f(x['gold']['shot_count']) for x in rows)), 4)
                              for k, f in (('1-2', lambda s: s <= 2), ('3-4', lambda s: 3 <= s <= 4), ('5+', lambda s: s >= 5))},
                   'double_fault_winner_ok': f"{sum(j['winner_ok'] is True for x, j in zip(rows, J) if PT[x['id']]['end_type'] == '더블폴트')}/8"}

    def paired(Ja, Jb, key, nb=10000):
        a = [bool(j[key]) for j in Ja]; b = [bool(j[key]) for j in Jb]; n = len(a)
        bo = sum(x and not y for x, y in zip(a, b)); no = sum(y and not x for x, y in zip(a, b)); m = bo + no
        p = min(1.0, 2 * sum(math.comb(m, k) for k in range(min(bo, no) + 1)) / 2 ** m) if m else 1.0
        rng = random.Random(0); D = []
        for _ in range(nb):
            s = [rng.randrange(n) for _ in range(n)]; D.append(sum(b[i] - a[i] for i in s) / n)
        D.sort(); return {'r1_only': bo, 's2_only': no, 'mcnemar_p': round(p, 4), 'diff': round((sum(b) - sum(a)) / n, 4), 'ci95': [round(D[int(nb * .025)], 4), round(D[int(nb * .975)], 4)]}

    JJ = {}
    for lab, assumed in (('original', False), ('assumed7', True)):
        out[lab] = {}
        for var in ('pos', 'name'):
            out[lab][var] = {}
            for sysname in SYS:
                J, M = ev(gen[(sysname, var)], assumed); JJ[(lab, var, sysname)] = J; out[lab][var][sysname] = M
            for key in ('all_stated_ok', 'winner_ok'):
                Ja = [{**j, 'winner_ok': j['winner_ok'] is True} for j in JJ[(lab, var, 'r1/epoch2')]]; Jb = [{**j, 'winner_ok': j['winner_ok'] is True} for j in JJ[(lab, var, 's2/epoch2')]]
                out[lab][var][f'paired_s2_vs_r1[{key}]'] = paired(Ja, Jb, key)
    for var in ('pos', 'name'):
        out[f'diversity_{var}'] = {s: diversity([x['text'] for x in gen[(s, var)]], [placeholder(x['text'], x['players'], x['pred']) for x in gen[(s, var)]]) for s in SYS}
    a, b = gen[('r1/epoch2', 'pos')], gen[('s2/epoch2', 'pos')]
    out['text_level_diff'] = {'identical_text': sum(x['text'] == y['text'] for x, y in zip(a, b)), 'winner_pred_differs': sum(x['pred'].get('point_winner') != y['pred'].get('point_winner') for x, y in zip(a, b)),
                              'same_winner_but_text_differs': sum(x['pred'].get('point_winner') == y['pred'].get('point_winner') and x['text'] != y['text'] for x, y in zip(a, b))}
    (ROOT / 'results/fact_eval.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    # 나란히 비교표
    hdr = ['clip_id', 'match_id', 'gold_shot', 'end_type', 'gold_server', 'gold_winner', 'assumed7_winner', 'r1_pred_winner', 's2_pred_winner',
           'r1_text', 's2_text', 'r1_severity(orig)', 's2_severity(orig)', 'r1_severity(a7)', 's2_severity(a7)', 'r1_text_name', 's2_text_name']
    def rowof(k):
        x, y = a[k], b[k]; i = x['id']
        return [i, x['match_id'], x['gold']['shot_count'], PT[i]['end_type'], x['gold']['server'], x['gold']['point_winner'], A7.get(i, ''), x['pred'].get('point_winner'), y['pred'].get('point_winner'),
                x['text'], y['text'], JJ[('original', 'pos', 'r1/epoch2')][k]['severity'], JJ[('original', 'pos', 's2/epoch2')][k]['severity'],
                JJ[('assumed7', 'pos', 'r1/epoch2')][k]['severity'], JJ[('assumed7', 'pos', 's2/epoch2')][k]['severity'],
                gen[('r1/epoch2', 'name')][k]['text'], gen[('s2/epoch2', 'name')][k]['text']]
    for fn, cond in (('side_by_side_all.csv', lambda k: True), ('side_by_side_winner_diff.csv', lambda k: a[k]['pred'].get('point_winner') != b[k]['pred'].get('point_winner'))):
        with open(ROOT / 'results' / fn, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f); w.writerow(hdr); [w.writerow(rowof(k)) for k in range(340) if cond(k)]
    return out


def BR_key(s):   # build_demo_tvl.key 와 동일
    import hashlib
    k = re.sub(r'[^A-Za-z0-9_\-]', '_', s)
    return k if len(k) <= 120 else k[:100] + '_' + hashlib.sha1(s.encode()).hexdigest()[:10]


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, indent=1))
