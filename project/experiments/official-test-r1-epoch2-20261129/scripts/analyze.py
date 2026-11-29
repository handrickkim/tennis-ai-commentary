"""Official test analysis (CPU only, reads saved predictions). Same definitions as
  - tennisvl-qlora-20261128/scripts/evaluate.py :: metrics()           (field accuracies, macro-F1, confusion)
  - final-presentation-evidence/scripts/vlm_stats.py                   (always-server baseline, exact McNemar, match-cluster bootstrap B=4000 seed 0)
  - tennisvl-commentary-bridge-v2-20261128/compare_v1_v2.py            (make_input, judge, input check)
Validation (r1 epoch2, 340) is recomputed with the same functions for the comparison table."""
import csv, json, math, random, statistics, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent; X = HERE.parent
R1 = X / 'tennisvl-qlora-20261128'
sys.path.insert(0, str(R1 / 'scripts')); sys.path.insert(0, str(X / 'tennisvl-commentary-bridge-v2-20261128'))
import bridge_v2 as V2  # noqa: E402
BR = V2.BR
OTHER = {'위쪽': '아래쪽', '아래쪽': '위쪽'}
F5 = ['server', 'shot_count', 'last_shot', 'end_phase', 'point_winner']
rdl = lambda p: [json.loads(l) for l in open(p) if l.strip()]

TEST = rdl(HERE / 'results/eval/tvl_test__r1-epoch2.jsonl')
VAL = rdl(R1 / 'results/eval/tvl_val__r1-epoch2.jsonl')
TIM = {r['id']: r for r in rdl(HERE / 'results/eval/tvl_test__r1-epoch2__timing.jsonl')}
META = {r['clip_id']: r for r in rdl(HERE / 'data/test.jsonl')} | {r['clip_id']: r for r in rdl(R1 / 'data/val.jsonl')}
assert len(TEST) == 380 and len({r['id'] for r in TEST}) == 380
assert all(META[r['id']]['target'] == r['gold'] for r in TEST)


# ---------------- field metrics ----------------
def role(g, w): return None if w is None else ('서버 득점' if w == g['server'] else '리시버 득점')


def prf(gs, ps, c):
    tp = sum(g == c and p == c for g, p in zip(gs, ps)); fp = sum(g != c and p == c for g, p in zip(gs, ps)); fn = sum(g == c and p != c for g, p in zip(gs, ps))
    P = tp / (tp + fp) if tp + fp else 0.0; R = tp / (tp + fn) if tp + fn else 0.0; return P, R, (2 * P * R / (P + R) if P + R else 0.0)


def pw_stats(recs, always=False):
    gs = [role(r['gold'], r['gold']['point_winner']) for r in recs]
    ps = ['서버 득점' if always else role(r['gold'], r['pred'].get('point_winner')) for r in recs]
    acc = sum(a == b for a, b in zip(gs, ps)) / len(recs); s = prf(gs, ps, '서버 득점'); rr = prf(gs, ps, '리시버 득점')
    return {'acc': acc, 'macro_f1': (s[2] + rr[2]) / 2, 'server_win_P_R_F1': s, 'receiver_win_P_R_F1': rr,
            'confusion': {f'{a}→{b}': sum(x == a and y == b for x, y in zip(gs, ps)) for a in ('서버 득점', '리시버 득점') for b in ('서버 득점', '리시버 득점', None)},
            'pred_server_win_rate': sum(p == '서버 득점' for p in ps) / len(recs), 'gold_server_win_rate': sum(g == '서버 득점' for g in gs) / len(recs)}


def f1_macro(pairs, labels):
    fs = []
    for c in labels:
        tp = sum(g == c and p == c for g, p in pairs); fp = sum(g != c and p == c for g, p in pairs); fn = sum(g == c and p != c for g, p in pairs)
        fs.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(fs) / len(fs)


def field_metrics(recs):
    n = len(recs); P = lambda r, k: (r['pred'] or {}).get(k); G = lambda r, k: r['gold'][k]
    M = {'n': n, 'json_parsed': sum(r['parsed'] for r in recs), 'strict_json': sum(bool(r['strict']) for r in recs)}
    M['parse_failure_rate'] = round(1 - M['json_parsed'] / n, 4)
    for k in ('server', 'point_winner', 'end_phase', 'last_shot'):
        M[k + '_acc'] = round(sum(P(r, k) == G(r, k) for r in recs) / n, 4)
    pw = pw_stats(recs)
    M.update({'point_winner_macro_f1': round(pw['macro_f1'], 4), 'server_win_recall': round(pw['server_win_P_R_F1'][1], 4),
              'receiver_win_recall': round(pw['receiver_win_P_R_F1'][1], 4), 'server_win_precision': round(pw['server_win_P_R_F1'][0], 4),
              'receiver_win_precision': round(pw['receiver_win_P_R_F1'][0], 4), 'pred_server_win_rate': round(pw['pred_server_win_rate'], 4),
              'gold_server_win_rate': round(pw['gold_server_win_rate'], 4), 'point_winner_confusion_role': pw['confusion']})
    err = [abs((P(r, 'shot_count') if P(r, 'shot_count') is not None else 0) - G(r, 'shot_count')) for r in recs]   # evaluate.py: invalid → 0
    M['shot_count_exact'] = round(sum(e == 0 for e in err) / n, 4); M['shot_count_within1'] = round(sum(e <= 1 for e in err) / n, 4); M['shot_count_mae'] = round(sum(err) / n, 3)
    M['end_phase_macro_f1'] = round(f1_macro([(G(r, 'end_phase'), P(r, 'end_phase')) for r in recs], ('서브 종료', '랠리 종료')), 4)
    M['last_shot_macro_f1'] = round(f1_macro([(G(r, 'last_shot'), P(r, 'last_shot')) for r in recs], ('서브', '포핸드', '백핸드')), 4)
    for k in ('server', 'point_winner', 'end_phase', 'last_shot'):
        M[k + '_confusion'] = {f'{a}→{b}': v for (a, b), v in sorted(Counter((G(r, k), P(r, k)) for r in recs).items(), key=str)}
    M['shot_count_pred_dist'] = dict(sorted(Counter(P(r, 'shot_count') for r in recs).items(), key=str))
    M['server+winner+end_phase'] = round(sum(all(P(r, k) == G(r, k) for k in ('server', 'point_winner', 'end_phase')) for r in recs) / n, 4)
    M['all_5_fields'] = round(sum(all(P(r, k) == G(r, k) for k in F5) for r in recs) / n, 4)
    rl = Counter(); rc = Counter()
    for r in recs:
        g = r['gold']['shot_count']; b = '1–2' if g <= 2 else '3–4' if g <= 4 else '5+'
        rl[b] += 1; rc[b] += P(r, 'point_winner') == G(r, 'point_winner')
    M['point_winner_acc_by_rally_length'] = {b: {'n': rl[b], 'acc': round(rc[b] / rl[b], 4)} for b in ('1–2', '3–4', '5+')}
    df = [r for r in recs if r['gold']['end_phase'] == '서브 종료' and r['gold']['shot_count'] == 1 and r['gold']['point_winner'] != r['gold']['server']]
    M['double_fault_like(서브 종료·1구·리시버 득점)'] = f"{sum(P(r, 'point_winner') == G(r, 'point_winner') for r in df)}/{len(df)}"
    return M


def binom_two(k, n):
    if n == 0: return 1.0
    lp = lambda i: math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2); pk = lp(k)
    return min(1.0, sum(math.exp(lp(i)) for i in range(n + 1) if lp(i) <= pk + 1e-9))


def vs_always(recs, B=4000, seed=0):
    m = pw_stats(recs); a = pw_stats(recs, always=True)
    gs = [role(r['gold'], r['gold']['point_winner']) for r in recs]; ps = [role(r['gold'], r['pred'].get('point_winner')) for r in recs]
    b = sum(x == y and x != '서버 득점' for x, y in zip(gs, ps)); c = sum(x != y and x == '서버 득점' for x, y in zip(gs, ps))
    ms = sorted({r['match_id'] for r in recs}); by = {mm: [r for r in recs if r['match_id'] == mm] for mm in ms}; rg = random.Random(seed); da, df = [], []
    for _ in range(B):
        sub = [r for mm in (rg.choice(ms) for _ in ms) for r in by[mm]]
        A = pw_stats(sub); Z = pw_stats(sub, always=True); da.append(A['acc'] - Z['acc']); df.append(A['macro_f1'] - Z['macro_f1'])
    q = lambda v: [round(sorted(v)[int(.025 * B)], 4), round(sorted(v)[int(.975 * B) - 1], 4)]
    return {'model_acc': round(m['acc'], 4), 'always_server_acc': round(a['acc'], 4), 'acc_diff': round(m['acc'] - a['acc'], 4),
            'model_macro_f1': round(m['macro_f1'], 4), 'always_server_macro_f1': round(a['macro_f1'], 4), 'macro_f1_diff': round(m['macro_f1'] - a['macro_f1'], 4),
            'model_server_win_recall': round(m['server_win_P_R_F1'][1], 4), 'always_server_server_win_recall': 1.0,
            'model_receiver_win_recall': round(m['receiver_win_P_R_F1'][1], 4), 'always_server_receiver_win_recall': 0.0,
            'mcnemar_model_only_correct': b, 'mcnemar_baseline_only_correct': c, 'mcnemar_exact_p': round(binom_two(min(b, c), b + c), 4),
            'acc_diff_ci95_match_cluster_boot': q(da), 'macro_f1_diff_ci95_match_cluster_boot': q(df), 'bootstrap': {'B': B, 'seed': seed, 'unit': 'match', 'n_matches': len(ms)}}


# ---------------- commentary v2 ----------------
def sn(f): return (' '.join(f.split()[-2:]) if len(f.split()) > 2 and f.split()[-2].lower() in ('de', 'van', 'von', 'del', 'da', 'di', 'le') else f.split()[-1]) + ' 선수'


def make_input(p, players):   # = compare_v1_v2.make_input (= build_demo_tvl.val_items)
    inp = {'server': p.get('server'), 'point_winner': p.get('point_winner'), 'rally_count': p.get('shot_count'), 'last_shot': p.get('last_shot'),
           'serve_or_rally': p.get('end_phase'), 'players': players}
    if p.get('last_shot') in ('포핸드', '백핸드'): inp['uncertain'] = ['last_shot']
    return inp


def judge(cl, g, players):   # = compare_v1_v2.judge (original labels)
    pos = lambda nm: next((p for p in ('위쪽', '아래쪽') if BR.name_of(p, players) == nm), None)
    J = {'server_ok': (pos(cl['server']) == g['server']) if cl['server'] else None, 'winner_ok': (pos(cl['winner']) == g['point_winner']) if cl['winner'] else None}
    if cl['count']:
        n, plus = cl['count']; gs = g['shot_count']; J['count_ok'] = (gs >= 12) if plus else n == gs; J['count_diff'] = 0 if (plus and gs >= 12) else abs(n - gs)
    else: J['count_ok'] = None; J['count_diff'] = None
    J['phase_ok'] = (cl['phase'] == g['end_phase']) if cl['phase'] else None
    crit = J['server_ok'] is False or J['winner_ok'] is False; major = J['count_diff'] is not None and J['count_diff'] >= 2
    minor = J['count_diff'] == 1 or J['phase_ok'] is False
    J['severity'] = 'critical' if crit else 'major' if major else 'minor' if minor else 'none'
    return J


def commentary(recs, variant):
    rows = []
    for r in recs:
        p = r['pred'] or {}; m = META[r['id']]; gs = r['gold']['server']
        pl = {} if variant == 'pos' else {gs: sn(m['server_name']), OTHER[gs]: sn(m['returner_name'])}
        inp = make_input(p, pl); out = V2.bridge_v2(inp, seed_key=r['id'])
        names = [BR.name_of(x, pl) for x in ('위쪽', '아래쪽')]
        cl = V2.read_claims(out['text'], names) if out['route'] != 'hold' else {'server': None, 'winner': None, 'count': None, 'phase': None}
        c = out.get('clean') or {}
        pos = lambda nm: next((q for q in ('위쪽', '아래쪽') if BR.name_of(q, pl) == nm), None)
        preserved = None if out['route'] == 'hold' else (
            (cl['server'] is None or pos(cl['server']) == c.get('server')) and (cl['winner'] is None or pos(cl['winner']) == c.get('point_winner')) and
            (cl['count'] is None or c.get('rally_count') is None or (cl['count'][0] == c['rally_count'] or (cl['count'][1] and c['rally_count'] >= 12))) and
            (cl['phase'] is None or cl['phase'] == c.get('serve_or_rally')))
        J = judge(cl, r['gold'], pl) if out['route'] != 'hold' else {'severity': 'hold'}
        rows.append({'id': r['id'], 'match_id': r['match_id'], 'variant': variant, 'route': out['route'], 'text': out['text'],
                     'template': out.get('template'), 'situation': out.get('situation'), 'side': out.get('side'),
                     'check_verdict': (out.get('check') or {}).get('verdict'), 'fallback': 'replaced_after' in (out.get('check') or {}),
                     'input_preserved': preserved, 'claims': cl, 'judge': J})
    return rows


def comm_summary(rows):
    n = len(rows); ok = lambda k: round(sum(r['judge'].get(k) is True for r in rows) / n, 4)
    return {'n': n, 'hold': sum(r['route'] == 'hold' for r in rows), 'check_pass': sum(r['check_verdict'] == 'pass' for r in rows),
            'fallback_safe_sentence': sum(r['fallback'] for r in rows), 'input_preserved': sum(r['input_preserved'] is True for r in rows),
            'fact_server_vs_label': ok('server_ok'), 'fact_winner_vs_label': ok('winner_ok'), 'fact_phase_vs_label': ok('phase_ok'),
            'fact_count_exact_vs_label': ok('count_ok'), 'all_stated_facts_correct': round(sum(r['judge']['severity'] == 'none' for r in rows) / n, 4),
            'severity': dict(Counter(r['judge']['severity'] for r in rows)), 'templates_used': len({r['template'] for r in rows}),
            'top_template_share': round(Counter(r['template'] for r in rows).most_common(1)[0][1] / n, 4)}


# ---------------- run ----------------
valid = [r for r in TEST if r['parsed'] and all((r['pred'] or {}).get(k) is not None for k in F5)]
M = {'test_full_380': field_metrics(TEST), 'test_valid_outputs': field_metrics(valid) if valid else None, 'n_valid_outputs': len(valid),
     'validation_340_recomputed': field_metrics(VAL)}
M['baseline_always_server'] = {'test': vs_always(TEST), 'validation': vs_always(VAL)}
tt = [TIM[r['id']] for r in TEST]; tot = [t['encode_s'] + t['generate_s'] for t in tt]
run_done = json.load(open(HERE / 'results/run_done.json')); summ = json.load(open(HERE / 'results/eval/tvl_test__summary__r1-epoch2.json'))
M['timing'] = {'clips': len(tt), 'per_clip_total_s': {'mean': round(statistics.mean(tot), 3), 'median': round(statistics.median(tot), 3), 'min': round(min(tot), 3), 'max': round(max(tot), 3),
                                                     'p95': round(sorted(tot)[int(.95 * len(tot)) - 1], 3)},
               'per_clip_generate_s_mean': round(statistics.mean(t['generate_s'] for t in tt), 3), 'per_clip_encode_s_mean': round(statistics.mean(t['encode_s'] for t in tt), 3),
               'inference_loop_seconds(evaluate.py meta)': summ['meta']['seconds'], 'wall_seconds_incl_model_load': run_done['wall_seconds_incl_model_load'],
               'peak_reserved_gib': summ['meta']['peak_reserved_gib'], 'reached_token_limit': sum(t['reached_token_limit'] for t in tt),
               'by_frames': {str(f): round(statistics.mean(x for x, r in zip(tot, TEST) if r['frames'] == f), 3) for f in sorted({r['frames'] for r in TEST})},
               'note': 'encode = 프레임 PNG 읽기 + 전처리(이미 추출된 프레임), generate = GPU 생성. 영상 디코딩·프레임 추출·포인트 분할 시간은 포함하지 않음.'}
M['evaluate_py_summary_gold'] = summ['metrics']['r1/epoch2']['gold']; M['evaluate_py_summary_gold_desc'] = summ['metrics']['r1/epoch2'].get('gold_desc(독립 기술형 주석)')

CT = {v: commentary(TEST, v) for v in ('pos', 'name')}; CV = {v: commentary(VAL, v) for v in ('pos',)}
M['commentary_v2'] = {'test_pos(배포 설정)': comm_summary(CT['pos']), 'test_name': comm_summary(CT['name']), 'validation_pos_recomputed': comm_summary(CV['pos'])}
M['by_match_test'] = {m: {'n': len(rr), 'point_winner_acc': round(sum(r['pred'].get('point_winner') == r['gold']['point_winner'] for r in rr) / len(rr), 4),
                          'always_server_acc': round(sum(r['gold']['point_winner'] == r['gold']['server'] for r in rr) / len(rr), 4)}
                      for m in sorted({r['match_id'] for r in TEST}) for rr in [[r for r in TEST if r['match_id'] == m]]}
(HERE / 'TEST_METRICS.json').write_text(json.dumps(M, ensure_ascii=False, indent=1, default=lambda o: list(o) if isinstance(o, tuple) else str(o)))

# predictions file (one line per clip)
with open(HERE / 'TEST_PREDICTIONS.jsonl', 'w') as f:
    for r, c in zip(TEST, CT['pos']):
        t = TIM[r['id']]
        f.write(json.dumps({'clip_id': r['id'], 'match_id': r['match_id'], 'system': r['system'], 'raw_output': r['output'], 'parsed': r['parsed'], 'strict_json': r['strict'],
                            'pred': r['pred'], 'gold': r['gold'], 'gold_desc': r.get('gold_desc'), 'field_correct': {k: (r['pred'] or {}).get(k) == r['gold'][k] for k in F5},
                            'inference_ok': bool(r['parsed']), 'frames': r['frames'], 'video_tokens': r['video_tokens'],
                            'time_encode_s': t['encode_s'], 'time_generate_s': t['generate_s'], 'time_total_s': round(t['encode_s'] + t['generate_s'], 4),
                            'generated_tokens': t['generated_tokens'], 'ended_with_eos': t['ended_with_eos'], 'v2_commentary_pos': c['text']}, ensure_ascii=False) + '\n')

with open(HERE / 'TEST_COMMENTARY_V2.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['clip_id', 'match_id', 'vlm_raw_output', 'pred_server', 'pred_shot_count', 'pred_last_shot', 'pred_end_phase', 'pred_point_winner',
                'gold_server', 'gold_shot_count', 'gold_last_shot', 'gold_end_phase', 'gold_point_winner', 'v2_text_pos(배포 설정)', 'v2_text_name',
                'route', 'check_verdict', 'fallback_safe_sentence', 'input_preserved(문장=입력)', 'server_ok_vs_label', 'winner_ok_vs_label', 'count_ok_vs_label',
                'phase_ok_vs_label', 'severity_vs_label', 'situation', 'template'])
    for r, c, cn in zip(TEST, CT['pos'], CT['name']):
        p = r['pred'] or {}; g = r['gold']; J = c['judge']
        w.writerow([r['id'], r['match_id'], r['output'], *(p.get(k) for k in F5), *(g[k] for k in F5), c['text'], cn['text'], c['route'], c['check_verdict'], c['fallback'],
                    c['input_preserved'], J.get('server_ok'), J.get('winner_ok'), J.get('count_ok'), J.get('phase_ok'), J['severity'], f"{c['situation']}/{c['side']}", c['template']])
(HERE / 'results/commentary_rows.json').write_text(json.dumps({'test_pos': CT['pos'], 'test_name': CT['name']}, ensure_ascii=False))
print(json.dumps({k: M[k] for k in ('n_valid_outputs', 'timing')}, ensure_ascii=False, indent=1))
for k in ('test_full_380', 'validation_340_recomputed'):
    mm = M[k]; print(k, {x: mm[x] for x in ('server_acc', 'point_winner_acc', 'point_winner_macro_f1', 'server_win_recall', 'receiver_win_recall', 'shot_count_exact', 'shot_count_within1', 'last_shot_acc', 'end_phase_acc', 'all_5_fields', 'parse_failure_rate', 'pred_server_win_rate')})
print('baseline', json.dumps(M['baseline_always_server'], ensure_ascii=False))
print('commentary', json.dumps(M['commentary_v2'], ensure_ascii=False))
