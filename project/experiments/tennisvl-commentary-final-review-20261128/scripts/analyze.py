"""8776 블라인드 평가(v1 vs v2 해설) 분석 — CPU, 표준 라이브러리만. 입력은 모두 읽기 전용.
  ../../tennisvl-commentary-naturalness-review-20261128/results/pairs_log.jsonl (사용자 평가 이력, 최초 저장본 = 기본 분석)
  ../../tennisvl-commentary-bridge-v2-20261128/private/blind_key.json            (A/B ↔ v1/v2)
  ../../tennisvl-commentary-bridge-v2-20261128/results/commentary_v1_v2.jsonl    (name 변형 — 평가에 쓰인 문장·VLM 예측·정답)
  ../../tennisvl-val-sensitivity-20261128/assumed_labels_7.json                  (7건 보정 가정 — 별도 표시만)
  ../../tennisvl-qlora-20261128/data/val.jsonl                                   (commentary_en: 참고 열)
  memo_coding.py (메모 수동 코딩)
출력: ../results/*.csv, ../results/stats.json"""
import csv, hashlib, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUT = HERE.parent / 'intermediate'; EXP = HERE.parent.parent
sys.path.insert(0, str(HERE)); from memo_coding import CODING  # noqa: E402
LOG = EXP / 'tennisvl-commentary-naturalness-review-20261128/results/pairs_log.jsonl'
REVEAL = EXP / 'tennisvl-commentary-naturalness-review-20261128/results/reveal_log.jsonl'
KEY = json.loads((EXP / 'tennisvl-commentary-bridge-v2-20261128/private/blind_key.json').read_text())
COM = {r['id']: r for r in map(json.loads, open(EXP / 'tennisvl-commentary-bridge-v2-20261128/results/commentary_v1_v2.jsonl')) if r['variant'] == 'name'}
A7 = {i['clip_id']: i['assumed_point_winner'] for i in json.loads((EXP / 'tennisvl-val-sensitivity-20261128/assumed_labels_7.json').read_text())['items']}
META = {json.loads(l)['clip_id']: json.loads(l) for l in open(EXP / 'tennisvl-qlora-20261128/data/val.jsonl')}
OTHER = {'위쪽': '아래쪽', '아래쪽': '위쪽'}
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
OUT.mkdir(exist_ok=True)

# ---------- 1. 무결성 ----------
L = [json.loads(l) for l in open(LOG)]
by = defaultdict(list)
for j in L: by[j['id']].append(j)
first = {k: min(v, key=lambda j: j['version']) for k, v in by.items()}
latest = {k: max(v, key=lambda j: j['version']) for k, v in by.items()}
FIELDS = ['preference'] + [f'{s}_{f}' for s in 'AB' for f in ('natural', 'broadcast', 'name_repeat', 'phrase_repeat')] + ['memo']
integ = {'log_sha256': sha(LOG), 'records': len(L), 'unique_pairs': len(by), 'expected_pairs': 40, 'missing': sorted(set(KEY) - set(by)),
         'multi_saved': {k: [j['version'] for j in v] for k, v in by.items() if len(v) > 1},
         'multi_saved_content_changed': {k: [f for f in FIELDS if first[k][f] != latest[k][f]] for k, v in by.items() if len(v) > 1},
         'versions_contiguous': all(sorted(j['version'] for j in v) == list(range(1, len(v) + 1)) for v in by.values()),
         'saved_after_reveal_records': sum(j['saved_after_reveal'] for j in L), 'server_reveal_logged': REVEAL.exists() and REVEAL.stat().st_size > 0,
         'clip_ids_match_key': all(first[k]['clip_id'] == KEY[k]['clip_id'] for k in by),
         'field_values_valid': all(j[f'{s}_natural'] in '12345' and j[f'{s}_broadcast'] in '12345' and j[f'{s}_name_repeat'] in ('있음', '없음') for j in L for s in 'AB'),
         'first_saved_at': min(j['saved_at'] for j in L), 'last_saved_at': max(j['saved_at'] for j in L),
         'note': '기본 분석 = 각 쌍의 최초 저장본(version 1). 공개 후 수정 없음(서버 공개 기록 없음). 분석 시점 이후 8776 에서 저장되는 것은 이 분석에 포함되지 않음.'}

# ---------- 2. v1/v2 매칭 ----------
rows = []
for pid in sorted(KEY):
    j = first[pid]; k = KEY[pid]; side = {k['A']: 'A', k['B']: 'B'}
    c = COM[k['clip_id']]; pl = c['players']
    r = {'review_id': pid, 'clip_id': k['clip_id'], 'A_is': k['A'], 'pref_side': j['preference'],
         'pref_version': k[j['preference']] if j['preference'] in 'AB' else '동률'}
    for v in ('v1', 'v2'):
        s = side[v]; t = c[v]['text']
        r.update({f'{v}_text': t, f'{v}_natural': int(j[f'{s}_natural']), f'{v}_broadcast': int(j[f'{s}_broadcast']),
                  f'{v}_name_repeat': j[f'{s}_name_repeat'] == '있음', f'{v}_phrase_repeat': j[f'{s}_phrase_repeat'] == '있음',
                  f'{v}_auto_name_repeat': any(t.count(n) > 1 for n in pl.values())})
    r['v2_template'] = c['v2']['tmpl']; r['v2_situation'] = f"{c['v2']['sit']}/{c['v2']['side']}"
    rows.append(r)
N = len(rows)


def binom_two_sided(k, n, p=0.5):
    from math import comb
    pr = [comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(n + 1)]
    return min(1.0, sum(x for x in pr if x <= pr[k] * (1 + 1e-9)))


def wilson(k, n, z=1.96):
    if n == 0: return (None, None)
    ph = k / n; d = 1 + z * z / n; c = (ph + z * z / (2 * n)) / d; h = z * ((ph * (1 - ph) / n + z * z / (4 * n * n)) ** .5) / d
    return (round(c - h, 3), round(c + h, 3))


def perm_exact(d):
    """대응 부호 뒤집기 정확 검정(합 통계량, 양측)."""
    d = [x for x in d if x != 0]; obs = abs(sum(d)); dist = Counter({0: 1})
    for x in d:
        nd = Counter()
        for s, c in dist.items(): nd[s + x] += c; nd[s - x] += c
        dist = nd
    tot = sum(dist.values()); return sum(c for s, c in dist.items() if abs(s) >= obs - 1e-9) / tot


def boot_ci(d, B=20000, seed=7):
    rg = random.Random(seed); n = len(d); ms = sorted(sum(d[rg.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return (round(ms[int(.025 * B)], 3), round(ms[int(.975 * B) - 1], 3))


def mcnemar(a, b):   # a,b: bool 리스트 (v1, v2)
    b10 = sum(x and not y for x, y in zip(a, b)); b01 = sum(y and not x for x, y in zip(a, b))
    return {'v1만_있음': b10, 'v2만_있음': b01, 'both': sum(x and y for x, y in zip(a, b)), 'neither': sum(not x and not y for x, y in zip(a, b)),
            'p_exact': round(binom_two_sided(min(b10, b01), b10 + b01), 6) if b10 + b01 else 1.0}


S = {'n_pairs': N, 'rater': '1명', 'basis': 'version 1(최초 블라인드 저장)'}
pc = Counter(r['pref_version'] for r in rows)
S['preference'] = {'v2': pc['v2'], 'v1': pc['v1'], '동률': pc['동률'], 'v2_rate': round(pc['v2'] / N, 3), 'v2_rate_wilson95': wilson(pc['v2'], N),
                   'tie_rate': round(pc['동률'] / N, 3), 'sign_test_p(v2 vs v1, 동률 제외)': round(binom_two_sided(pc['v2'], pc['v2'] + pc['v1']), 8),
                   'side_A_chosen': sum(r['pref_side'] == 'A' for r in rows), 'side_B_chosen': sum(r['pref_side'] == 'B' for r in rows),
                   'v2_shown_as_A': sum(r['A_is'] == 'v2' for r in rows)}
for m in ('natural', 'broadcast'):
    a = [r[f'v1_{m}'] for r in rows]; b = [r[f'v2_{m}'] for r in rows]; d = [y - x for x, y in zip(a, b)]
    S[m] = {'v1_mean': round(sum(a) / N, 3), 'v2_mean': round(sum(b) / N, 3), 'v1_dist': {i: a.count(i) for i in range(1, 6)}, 'v2_dist': {i: b.count(i) for i in range(1, 6)},
            'diff_mean(v2-v1)': round(sum(d) / N, 3), 'diff_boot95': boot_ci(d), 'diff_dist': dict(sorted(Counter(d).items())),
            'v2_higher': sum(x > 0 for x in d), 'v1_higher': sum(x < 0 for x in d), 'equal': sum(x == 0 for x in d), 'paired_perm_exact_p': perm_exact(d)}
for m in ('name_repeat', 'phrase_repeat', 'auto_name_repeat'):
    a = [r[f'v1_{m}'] for r in rows]; b = [r[f'v2_{m}'] for r in rows]
    S[m] = {'v1_rate': round(sum(a) / N, 3), 'v1_wilson95': wilson(sum(a), N), 'v2_rate': round(sum(b) / N, 3), 'v2_wilson95': wilson(sum(b), N), 'mcnemar': mcnemar(a, b)}
S['rater_vs_auto_name_repeat_agreement'] = {v: sum(r[f'{v}_name_repeat'] == r[f'{v}_auto_name_repeat'] for r in rows) for v in ('v1', 'v2')}
S['natural_eq_broadcast_same_score'] = sum(r[f'{v}_natural'] == r[f'{v}_broadcast'] for r in rows for v in ('v1', 'v2'))
S['pref_consistent_with_natural'] = sum((r['pref_version'] == 'v2') == (r['v2_natural'] > r['v1_natural']) for r in rows)
# v2 문형별
T = defaultdict(list)
for r in rows: T[r['v2_template']].append(r)
trows = []
for t, rs in sorted(T.items(), key=lambda x: -len(x[1])):
    trows.append({'v2_template': t, 'situation': rs[0]['v2_situation'], 'n_pairs': len(rs), 'v2_pref': sum(r['pref_version'] == 'v2' for r in rs),
                  'v2_mean_natural': round(sum(r['v2_natural'] for r in rs) / len(rs), 2), 'v2_mean_broadcast': round(sum(r['v2_broadcast'] for r in rs) / len(rs), 2),
                  'v2_phrase_repeat_있음': sum(r['v2_phrase_repeat'] for r in rs), 'review_ids': ' '.join(r['review_id'] for r in rs)})
S['v2_templates_covered'] = len(T)

# ---------- 3. 사실 오류(메모 기반) ----------
def pos_of(surname, pl):
    hit = [p for p, n in pl.items() if n.replace(' 선수', '').split()[-1] == surname]
    return hit[0] if hit else None


def claims_pos(cl, pl):
    pos = lambda nm: next((p for p, n in pl.items() if n == nm), None)
    return pos(cl['server']), pos(cl['winner']), (cl['count'][0] if cl['count'] else None)


facts = []; label_ref = []
for r in rows:
    pid = r['review_id']; c = COM[r['clip_id']]; pl = c['players']; m = CODING[pid]; p = c['pred']; g = c['gold']; a7 = A7.get(r['clip_id'])
    # 문장 충실도: v1·v2 문장이 VLM 예측 그대로인지
    faithful = all(claims_pos(c[v]['claims'], pl) == (p['server'], p['point_winner'], p['shot_count']) for v in ('v1', 'v2'))
    uw = pos_of(m['actual_winner'], pl) if m.get('actual_winner') else None
    us = pos_of(m['server_claim'], pl) if m.get('server_claim') else None
    cats = []
    if m.get('winner') == 'reversed': cats.append('득점자 반대')
    if us: cats.append('서버 오류')
    if m.get('count_claim') is not None and m['count_claim'] != p['shot_count']: cats.append('타구 수 불일치' + ('(암시)' if m.get('count_implied') else ''))
    if m.get('fault'): cats.append('서브 폴트인데 서버 득점 단정')
    if m.get('truncated'): cats.append('영상 종료 전 득점자 단정')
    if m.get('cause_omitted'): cats.append(f"종료 원인 누락({m['cause']})")
    # 사용자 판단 vs TennisVL 원본 정답
    dis = []
    if uw and uw != g['point_winner']: dis.append(f"득점자: 사용자 {m['actual_winner']}({uw}) ≠ 원본 정답 {pl[g['point_winner']]}({g['point_winner']})" + (f"; 7건 보정 가정({pl[a7]})과는 일치" if a7 == uw else ''))
    if us and us != g['server']: dis.append(f"서버: 사용자 {m['server_claim']}({us}) ≠ 원본 정답·메타데이터 {pl[g['server']]}({g['server']})")
    if m.get('count_claim') is not None and m['count_claim'] != g['shot_count']: dis.append(f"타구 수: 사용자 {m['count_claim']}{'(암시)' if m.get('count_implied') else ''} ≠ 원본 정답 {g['shot_count']}")
    if m.get('fault') and g['shot_count'] != 1: dis.append(f"서브 폴트(사용자) vs 원본 정답 {g['shot_count']}구·{g['end_phase']}·득점 {pl[g['point_winner']]}({'서버' if g['point_winner'] == g['server'] else '리시버'})")
    # 원인 구분
    if not cats and m.get('winner') != 'correct': cause = '사실 판단 없음'
    elif dis: cause = '사용자 영상 판단 ↔ 원본 정답 불일치(라벨 또는 판단 재확인 필요) — VLM 예측은 원본 정답과 ' + ('같음' if all((p[k] == g[k]) for k in ('server', 'point_winner')) else '다름')
    elif m.get('winner') == 'undetermined': cause = '판정 보류(영상으로 득점자 확정 불가) — 해설이 확정되지 않은 결과를 단정'
    elif any(x.startswith(('득점자', '서버', '타구')) for x in cats): cause = 'VLM 예측 오류(사용자 판단 = 원본 정답) → v1·v2 동일 전파'
    elif cats: cause = '입력 정보 부족(종료 원인 필드 없음) — 문장 생성기 구조적 한계'
    else: cause = '오류 없음(사용자 확인)'
    facts.append({'review_id': pid, 'clip_id': r['clip_id'], '사용자_득점자판정': m.get('winner') or '언급 없음', '분류': '; '.join(cats) or '-', '근거유형': m['evidence'],
                  '사용자_실제득점자': m.get('actual_winner', ''), '사용자_서버': m.get('server_claim', ''), '사용자_타구수': '' if m.get('count_claim') is None else m['count_claim'],
                  '사용자_종료원인': m.get('cause', ''), 'VLM예측(서버/득점/타구/국면)': f"{pl[p['server']]}/{pl[p['point_winner']]}/{p['shot_count']}/{p['end_phase']}",
                  '원본정답(서버/득점/타구/국면)': f"{pl[g['server']]}/{pl[g['point_winner']]}/{g['shot_count']}/{g['end_phase']}", '7건보정가정_득점자': pl[a7] if a7 else '',
                  '해설=VLM예측(v1·v2)': faithful, '사용자↔원본정답_불일치': ' | '.join(dis), '원인구분': cause, 'v1': c['v1']['text'], 'v2': c['v2']['text'], '메모근거': m['quote'],
                  'commentary_en(참고)': META[r['clip_id']].get('commentary_en', '')})
    # 라벨 대조(참고, 사용자 판단 아님 — 메모에 언급되지 않은 항목)
    diffs = [f"{k}: 예측 {p[k]} / 정답 {g[k]}" for k in ('server', 'point_winner', 'shot_count', 'end_phase') if p[k] != g[k]]
    if diffs: label_ref.append({'review_id': pid, '예측≠원본정답 항목': '; '.join(diffs), '메모 언급 여부': '있음' if cats else '없음(사용자 확인 대상 아님 — 오류로 세지 않음)'})

fc = Counter(); ev = Counter(); wj = Counter(m.get('winner') or 'none' for m in CODING.values())
for f in facts:
    for x in f['분류'].split('; '):
        if x != '-': fc[x.split('(')[0] if x.startswith('종료') else x] += 1
    ev[f['근거유형']] += 1
judged = [f for f in facts if f['사용자_득점자판정'] in ('reversed', 'correct')]
S['facts'] = {'winner_judgment_counts': dict(wj), 'category_counts': dict(fc), 'evidence_type_counts': dict(ev),
              'user_judged_winner_n': len(judged), 'user_judged_winner_reversed': sum(f['사용자_득점자판정'] == 'reversed' for f in judged),
              'user_vs_original_label_winner_agree': sum(1 for f in judged if '득점자:' not in f['사용자↔원본정답_불일치']),
              'disagreement_cases': [f['review_id'] for f in facts if f['사용자↔원본정답_불일치']],
              'texts_faithful_to_vlm_pred': sum(f['해설=VLM예측(v1·v2)'] for f in facts),
              'cause_counts': dict(Counter(f['원인구분'].split(' — ')[0] for f in facts)),
              'note': '40쌍은 상황별 층화 추출(자연스러움 평가용) — 무작위 표본이 아니고, 사실 판단은 일부 쌍에만 있어 오류율을 340 전체로 일반화하지 않음.'}

# 표현 지적(메모) — v1/v2 로 변환
wrows = []
for pid, m in CODING.items():
    for s, phrase, note in m.get('wording', []):
        v = KEY[pid][s]; wrows.append({'review_id': pid, 'version': v, 'phrase': phrase, 'memo_note': note,
                                       'v2_template': COM[KEY[pid]['clip_id']]['v2']['tmpl'] if v == 'v2' else ''})
S['wording_flags'] = dict(Counter(w['version'] for w in wrows))

# ---------- 저장 ----------
def wcsv(name, rs):
    with open(OUT / name, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)


wcsv('pair_level_v1v2.csv', rows); wcsv('v2_template_ratings_from_pairs.csv', trows); wcsv('fact_cases.csv', facts)
wcsv('label_reference_not_user_found.csv', label_ref); wcsv('wording_flags.csv', wrows)
summ = [{'metric': '선호', 'v1': pc['v1'], 'v2': pc['v2'], 'tie': pc['동률'], 'test': 'sign test(동률 제외)', 'p': S['preference']['sign_test_p(v2 vs v1, 동률 제외)'], 'ci95': f"v2 선호율 {S['preference']['v2_rate_wilson95']}"}]
for m in ('natural', 'broadcast'):
    summ.append({'metric': f'{m} 평균', 'v1': S[m]['v1_mean'], 'v2': S[m]['v2_mean'], 'tie': S[m]['equal'], 'test': '대응 부호뒤집기 정확검정', 'p': S[m]['paired_perm_exact_p'], 'ci95': f"차이 {S[m]['diff_mean(v2-v1)']} {S[m]['diff_boot95']}"})
for m in ('name_repeat', 'phrase_repeat', 'auto_name_repeat'):
    summ.append({'metric': f'{m} 비율', 'v1': S[m]['v1_rate'], 'v2': S[m]['v2_rate'], 'tie': S[m]['mcnemar']['both'] + S[m]['mcnemar']['neither'], 'test': 'McNemar 정확', 'p': S[m]['mcnemar']['p_exact'], 'ci95': f"v1 {S[m]['v1_wilson95']} / v2 {S[m]['v2_wilson95']}"})
wcsv('summary_stats.csv', summ)
(OUT / 'stats.json').write_text(json.dumps({'integrity': integ, 'stats': S, 'v2_templates': trows}, ensure_ascii=False, indent=1))
print(json.dumps({'integrity': integ, 'stats': S}, ensure_ascii=False, indent=1))
for t in trows: print(t)
