"""ZA 리허설·AF 외부 보조 평가 채점(CPU, 읽기만). usage: eval_match_1204.py za|af   → service_1204/results/eval_<za|af>.{json,md}
- 분할: 기존 inference-web eval/seg_eval.py 의 iou·evaluate 를 그대로 재사용(τ 0.5 주, 0.3 보조). 정답 경계는 '자동 분할 + 사람 검수'라 순환 → 분할 수치는 개발용.
  ZA 정답 = match_points_reviewed set_01(30), AF 정답 = labels_af.csv certainty '확실'(S1 49·S2 44·S3 29 = 122; 판단불가 6 제외).
- 포인트 짝: τ=0.5 일대일 매칭 쌍만 경기 정보를 채점. 짝 없는 정답 = 누락, 짝 없는 검출 = 초과(정답 없는 장면 포함), 같은 정답에 겹친 검출 2+ = 중복.
- 경기 정보: AF = 서버·득점자·종료 국면(정답에 타구 수·마지막 타구 없음 → 판정 불가). ZA = 5항목(종료 국면은 labels.py 정의: 1구 종료 또는 2구 리턴 실수 = 서브 종료).
- 해설 사실: 저장된 해설 텍스트를 bridge_v2.read_claims 로 재해석, commentary_policy_eval.judge 와 같은 정의(critical = 서버·득점자 틀림, minor = 국면 틀림, 타구 수 차 1 minor·2+ major).
  AF 는 타구 수 진술을 '판정 불가'로 따로 센다. 해설 정책 P0(서비스 그대로).
- CI: 포인트 단위 bootstrap(B=4000, seed 0) 95%. 경기 하나뿐이라 경기 군집 CI 불가."""
import ast, csv, json, sys
from pathlib import Path
import numpy as np
A = Path(__file__).resolve().parents[2]; X = A.parent; P = X.parent; WEB = P / 'inference-web-20261201'
sys.dont_write_bytecode = True; sys.path.insert(0, str(X / 'tennisvl-commentary-bridge-v2-20261128'))
import bridge_v2 as V2  # noqa: E402
NAMES = [V2.BR.name_of(x, {}) for x in ('위쪽', '아래쪽')]; pos = lambda nm: next((q for q in ('위쪽', '아래쪽') if V2.BR.name_of(q, {}) == nm), None)
ns = {'np': np}
for n in ast.parse((WEB / 'eval/seg_eval.py').read_text()).body:
    if (isinstance(n, ast.FunctionDef) and n.name == 'evaluate') or (isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'iou'):
        exec(compile(ast.Module([n], []), 'seg_eval.py', 'exec'), ns)
iou, evaluate = ns['iou'], ns['evaluate']
which = sys.argv[1]; R = A / 'service_1204/results'


def za_sets():
    G = P / 'datasets/gold-match-zverev-alcaraz-20261124-153323-65b8b315/match_points_reviewed.jsonl'; gold = []
    for x in map(json.loads, open(G)):
        if x['set_id'] != 'set_01': continue
        n = x['shot_count']; seq = x.get('shot_sequence') or []; last = seq[-1]['shot'] if seq else None
        srv, win = x['server_position'], x['point_winner']
        ep = None if n is None else '서브 종료' if (n <= 1 or (n == 2 and win == srv)) else '랠리 종료'
        ls = next((k for k in ('서브', '포핸드', '백핸드') if (last or '').startswith(k)), None)   # 스매시 등 3종 밖 = 판정 불가(기존 ZA 호환 규칙)
        gold.append({'id': x['clip_id'], 'se': (x['clip_start_seconds'], x['clip_end_seconds']),
                     'g': {'server': srv, 'point_winner': win, 'shot_count': None if n is None else min(n, 12), 'last_shot': ls, 'end_phase': ep}})
    return {'set_01': (R / 'za_rehearsal/timeline.json', gold)}


def af_sets():
    rows = [x for x in csv.DictReader(open(X / 'af-independent-eval-20261125/labels/labels_af.csv', encoding='utf-8-sig')) if x['certainty'] == '확실']
    return {s: (A / f'service_1204/af/{s}/timeline.json',
                [{'id': x['point_id'], 'se': (float(x['start_seconds']), float(x['end_seconds'])),
                  'g': {'server': x['server'], 'point_winner': x['point_winner'], 'end_phase': x['end_phase']}} for x in rows if x['set_id'] == s]) for s in ('S1', 'S2', 'S3')}


def judge(text, g):
    cl = V2.read_claims(text, NAMES)
    sv = None if not cl['server'] else pos(cl['server']) == g['server']; wn = None if not cl['winner'] else pos(cl['winner']) == g['point_winner']
    cd = None; cnt_unjudged = False
    if cl['count']:
        if g.get('shot_count') is None: cnt_unjudged = True
        else: n, plus = cl['count']; cd = 0 if (plus and g['shot_count'] >= 12) else abs(n - g['shot_count'])
    ph = None if (not cl['phase'] or g.get('end_phase') is None) else cl['phase'] == g['end_phase']
    sev = 'critical' if sv is False or wn is False else 'major' if (cd or 0) >= 2 else 'minor' if cd == 1 or ph is False else 'none'
    return {'sev': sev, 'stated': sum(x is not None for x in (sv, wn, cd, ph)), 'count_unjudged': cnt_unjudged, 'server_ok': sv, 'winner_ok': wn, 'phase_ok': ph, 'count_diff': cd}


def boot(v, B=4000):
    v = np.asarray(v, float); idx = np.random.default_rng(0).integers(0, len(v), (B, len(v)))
    return [round(float(v.mean()), 4), [round(float(x), 4) for x in np.quantile(v[idx].mean(1), [0.025, 0.975])]] if len(v) else None


out = {'which': which, 'sets': {}}; PR = []
for s, (tlp, gold) in (za_sets() if which == 'za' else af_sets()).items():
    if not tlp.exists(): out['sets'][s] = {'error': f'timeline 없음: {tlp}'}; continue
    tl = json.loads(tlp.read_text()); dur = tl['duration_seconds']
    act = [p for p in tl['points'] if p['state'] == 'active']; dets = [(p['start_seconds'], p['end_seconds']) for p in act]
    G3 = [(g['se'][0], g['se'][1], g['id']) for g in gold]
    e5, e3 = evaluate(dets, G3, dur, 0.5), evaluate(dets, G3, dur, 0.3)
    # 같은 τ=0.5 탐욕 일대일 매칭으로 짝(분석된 포인트 결과 연결)
    pairs = sorted(((iou(d, g[:2]), i, j) for i, d in enumerate(dets) for j, g in enumerate(G3)), reverse=True); ud, ug, m = set(), set(), []
    for v, i, j in pairs:
        if v >= 0.5 and i not in ud and j not in ug: ud.add(i); ug.add(j); m.append((i, j, v))
    S = {'duration': dur, 'segmenter': tl['segmenter'], 'auto_choice': tl['auto_choice'], 'mock': tl['mock'], 'counts': tl['counts'], 'detections_active': len(dets), 'gold': len(gold),
         'seg@0.5': {k: v for k, v in e5.items() if k not in ('unmatched_detections',)}, 'seg@0.3': {k: e3[k] for k in ('precision', 'recall', 'f1', 'matched')},
         'unmatched_detections@0.5': e5['unmatched_detections'], 'paired': len(m)}
    rows = []
    for i, j, v in m:
        p = act[i]; r = p.get('result') or {}; g = gold[j]['g']
        if r.get('status') != 'ok': rows.append({'set': s, 'gold_id': gold[j]['id'], 'status': r.get('status', 'no_result'), 'error': r.get('error')}); continue
        mi = r.get('match_info') or {}; c = (r.get('commentary') or {}); txt = c.get('text') or ''
        row = {'set': s, 'gold_id': gold[j]['id'], 'point_id': p['point_id'], 'tiou': round(v, 3), 'status': 'ok', 'parsed': r.get('parsed'), 'pred': mi, 'gold': g,
               'route': c.get('route'), 'commentary': txt}
        for k in g:
            if g[k] is not None: row[f'{k}_ok'] = mi.get(k) == g[k]
        row['judge'] = judge(txt, g) if c.get('route') != 'hold' else {'sev': 'hold', 'stated': 0, 'count_unjudged': False}
        rows.append(row)
    S['rows'] = rows; out['sets'][s] = S; PR += rows
ok = [r for r in PR if r['status'] == 'ok']
fields = ['server', 'point_winner', 'end_phase'] + (['shot_count', 'last_shot'] if which == 'za' else [])
summ = {'paired_points': len(PR), 'analyzed_ok': len(ok), 'failed_or_missing_result': len(PR) - len(ok), 'parse_fail': sum(not r['parsed'] for r in ok)}
for k in fields:
    v = [r[f'{k}_ok'] for r in ok if f'{k}_ok' in r]; summ[f'{k}_acc'] = boot(v); summ[f'{k}_n'] = len(v)
sev = [r['judge']['sev'] for r in ok]
summ['commentary'] = {'n': len(sev), 'severity': {x: sev.count(x) for x in ('none', 'minor', 'major', 'critical', 'hold')},
                      '해설 사실 정확도(none 비율, 보류=오답)': boot([x == 'none' for x in sev]), '치명 오류율': boot([x == 'critical' for x in sev]),
                      '정보 제공률(말한 사실/4)': boot([r['judge']['stated'] / 4 for r in ok]), '타구 수 진술 판정 불가(정답 없음)': sum(r['judge'].get('count_unjudged', False) for r in ok)}
# 득점자 MF1(역할: 서버 득점/리시버 득점)
yt = [r['gold']['point_winner'] == r['gold']['server'] for r in ok]; yp = [r['pred'].get('point_winner') == r['pred'].get('server') for r in ok]
def f1(c):
    tp = sum(a == c and b == c for a, b in zip(yt, yp)); fp = sum(a != c and b == c for a, b in zip(yt, yp)); fn = sum(a == c and b != c for a, b in zip(yt, yp))
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0
summ['winner_macro_f1_role'] = round((f1(True) + f1(False)) / 2, 4) if ok else None
summ['always_server_baseline_acc'] = round(float(np.mean(yt)), 4) if ok else None
out['summary'] = summ
out['notes'] = ['분할 정답은 자동 분할 + 사람 검수(순환) → 분할 수치는 개발용.', 'CI 는 포인트 단위 bootstrap. 경기 하나라 경기 군집 CI 불가.',
                'AF: 학습·선정 미사용이나 이전 시스템 평가·시연에 쓰였던 외부 보조 데이터(완전한 독립 아님). 타구 수·마지막 타구 정답 없음.' if which == 'af' else
                'ZA: 학습 미사용(B 학습 데이터에 ZA 클립 0개 확인). 분할기 개발 데이터라 분할은 개발용. 경기 정보·해설은 리허설 참고치.']
(R / f'eval_{which}.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
md = [f'# {which.upper()} 채점 (B_s42_e2, 해설 P0, 실제 추론)', '', *[f'- {n}' for n in out['notes']], '', '## 분할(τ=0.5 주 / 0.3 보조)', '',
      '| 세트 | 규칙 | 길이(s) | 검출 | 정답 | 매칭 | P | R | F1 | F1@0.3 | 누락 | 초과 | 중복 정답 | 분석 실패 |', '|' + '---|' * 14]
for s, S in out['sets'].items():
    if 'error' in S: md.append(f'| {s} | 오류: {S["error"]} |'); continue
    e = S['seg@0.5']
    md.append(f"| {s} | {S['segmenter']} | {S['duration']} | {e['detections_evaluated']} | {e['gold']} | {e['matched']} | {e['precision']} | {e['recall']} | {e['f1']} | {S['seg@0.3']['f1']} | {len(e['missed_gold'])} | {len(S['unmatched_detections@0.5'])} | {len(e['gold_with_multiple_detections'])} | {S['counts']['failed']} |")
md += ['', '## 짝지은 포인트의 경기 정보와 해설', '', '```', json.dumps(summ, ensure_ascii=False, indent=1), '```']
(R / f'eval_{which}.md').write_text('\n'.join(md) + '\n'); print('\n'.join(md))
