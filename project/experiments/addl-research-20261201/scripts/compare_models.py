"""Compare saved prediction files on one evaluation set (CPU, read-only). Definitions = official-test analyze.py / evaluate.py.
Usage: python compare_models.py <set_name> <ref_name> name=path [name=path ...]   -> results/compare_<set_name>.{json,csv,md}
Reports per system: winner Acc / macro-F1 / per-role P-R-F1 / over-prediction, server, end phase, shot exact/±1, last-shot acc,
macro-F1, per-class P-R-F1, confusion, prediction distribution, raw-output '백핸드' count, all-5, parse failures, v2 commentary facts.
Paired vs <ref_name>: exact McNemar on winner correctness, match-clustered bootstrap CI (B=4000, seed 0) for winner acc & macro-F1 diffs."""
import csv, json, math, random, sys, collections as C
from pathlib import Path
X = Path(__file__).resolve().parents[2]; OUT = X / 'addl-research-20261201/results'; OUT.mkdir(parents=True, exist_ok=True)
sys.dont_write_bytecode = True
sys.path.insert(0, str(X / 'tennisvl-commentary-bridge-v2-20261128')); import bridge_v2 as V2  # noqa: E402
BR = V2.BR; F5 = ['server', 'shot_count', 'last_shot', 'end_phase', 'point_winner']; LS = ('서브', '포핸드', '백핸드')
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
setname, ref = sys.argv[1], sys.argv[2]; SYS = dict(a.split('=', 1) for a in sys.argv[3:])
D = {k: {r['id']: r for r in rd(v)} for k, v in SYS.items()}
ids = sorted(D[ref]); assert all(set(D[k]) == set(ids) for k in D), 'different clip sets'
G = {i: D[ref][i]['gold'] for i in ids}; MID = {i: D[ref][i]['match_id'] for i in ids}
assert all(D[k][i]['gold'] == G[i] for k in D for i in ids)
P = lambda k, i: (D[k][i]['pred'] or {})
role = lambda g, w: None if w is None else ('서버 득점' if w == g['server'] else '리시버 득점')

def prf(gs, ps, c):
    tp = sum(g == c and p == c for g, p in zip(gs, ps)); fp = sum(g != c and p == c for g, p in zip(gs, ps)); fn = sum(g == c and p != c for g, p in zip(gs, ps))
    Pp = tp / (tp + fp) if tp + fp else 0.0; R = tp / (tp + fn) if tp + fn else 0.0; return [round(Pp, 4), round(R, 4), round(2 * Pp * R / (Pp + R) if Pp + R else 0.0, 4)]

def win(k, sub):
    gs = [role(G[i], G[i]['point_winner']) for i in sub]; ps = [role(G[i], P(k, i).get('point_winner')) for i in sub]
    s, r = prf(gs, ps, '서버 득점'), prf(gs, ps, '리시버 득점'); return sum(a == b for a, b in zip(gs, ps)) / len(sub), (s[2] + r[2]) / 2, s, r, gs, ps

def judge(cl, g):   # = compare_v1_v2.judge, position wording (players = {})
    pos = lambda nm: next((p for p in ('위쪽', '아래쪽') if BR.name_of(p, {}) == nm), None)
    J = {'server_ok': (pos(cl['server']) == g['server']) if cl['server'] else None, 'winner_ok': (pos(cl['winner']) == g['point_winner']) if cl['winner'] else None}
    if cl['count']:
        n, plus = cl['count']; gs = g['shot_count']; J['count_diff'] = 0 if (plus and gs >= 12) else abs(n - gs)
    else: J['count_diff'] = None
    J['phase_ok'] = (cl['phase'] == g['end_phase']) if cl['phase'] else None
    crit = J['server_ok'] is False or J['winner_ok'] is False; major = J['count_diff'] is not None and J['count_diff'] >= 2
    minor = J['count_diff'] == 1 or J['phase_ok'] is False
    return 'critical' if crit else 'major' if major else 'minor' if minor else 'none'

def commentary(k):
    sev = C.Counter(); pres = 0
    for i in ids:
        p = P(k, i); inp = {'server': p.get('server'), 'point_winner': p.get('point_winner'), 'rally_count': p.get('shot_count'), 'last_shot': p.get('last_shot'),
                            'serve_or_rally': p.get('end_phase'), 'players': {}}
        if p.get('last_shot') in ('포핸드', '백핸드'): inp['uncertain'] = ['last_shot']
        o = V2.bridge_v2(inp, seed_key=i)
        if o['route'] == 'hold': sev['hold'] += 1; continue
        cl = V2.read_claims(o['text'], [BR.name_of(x, {}) for x in ('위쪽', '아래쪽')]); c = o.get('clean') or {}
        ok = (cl['server'] is None or cl['server'] == BR.name_of(c.get('server'), {})) and (cl['winner'] is None or cl['winner'] == BR.name_of(c.get('point_winner'), {}))
        pres += ok; sev[judge(cl, G[i])] += 1
    return {'input_preserved': pres, 'all_stated_facts_correct': round(sev['none'] / len(ids), 4), 'severity': dict(sev)}

def binom(k, n):
    if n == 0: return 1.0
    lp = lambda j: math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) - n * math.log(2); pk = lp(k)
    return min(1.0, sum(math.exp(lp(j)) for j in range(n + 1) if lp(j) <= pk + 1e-9))

M = {}
for k in SYS:
    n = len(ids); acc, mf1, s, r, gs, ps = win(k, ids)
    lg = [G[i]['last_shot'] for i in ids]; lp = [P(k, i).get('last_shot') for i in ids]
    m = {'n': n, 'parse_failure_rate': round(1 - sum(D[k][i]['parsed'] for i in ids) / n, 4),
         'winner_acc': round(acc, 4), 'winner_macro_f1': round(mf1, 4), 'server_win_PRF': s, 'receiver_win_PRF': r,
         'pred_server_win_rate': round(sum(p == '서버 득점' for p in ps) / n, 4), 'gold_server_win_rate': round(sum(g == '서버 득점' for g in gs) / n, 4),
         'winner_confusion': {f'{a}→{b}': sum(x == a and y == b for x, y in zip(gs, ps)) for a in ('서버 득점', '리시버 득점') for b in ('서버 득점', '리시버 득점', None)},
         'server_acc': round(sum(P(k, i).get('server') == G[i]['server'] for i in ids) / n, 4), 'end_phase_acc': round(sum(P(k, i).get('end_phase') == G[i]['end_phase'] for i in ids) / n, 4)}
    err = [abs((P(k, i).get('shot_count') if isinstance(P(k, i).get('shot_count'), int) else 0) - G[i]['shot_count']) for i in ids]
    m.update({'shot_exact': round(sum(e == 0 for e in err) / n, 4), 'shot_within1': round(sum(e <= 1 for e in err) / n, 4),
              'last_shot_acc': round(sum(a == b for a, b in zip(lg, lp)) / n, 4), 'last_shot_PRF': {c: prf(lg, lp, c) for c in LS},
              'last_shot_macro_f1': round(sum(prf(lg, lp, c)[2] for c in LS) / 3, 4), 'last_shot_gold_dist': dict(C.Counter(lg)), 'last_shot_pred_dist': dict(C.Counter(lp)),
              'last_shot_confusion': {f'{a}→{b}': v for (a, b), v in sorted(C.Counter(zip(lg, lp)).items(), key=str)},
              'raw_output_contains_backhand': sum('백핸드' in (D[k][i]['output'] or '') for i in ids),
              'all_5_fields': round(sum(all(P(k, i).get(f) == G[i][f] for f in F5) for i in ids) / n, 4), 'commentary_v2': commentary(k)})
    if k != ref:
        ok_r = {i: P(ref, i).get('point_winner') == G[i]['point_winner'] for i in ids}; ok_k = {i: P(k, i).get('point_winner') == G[i]['point_winner'] for i in ids}
        b = sum(ok_k[i] and not ok_r[i] for i in ids); c = sum(ok_r[i] and not ok_k[i] for i in ids)
        ms = sorted(set(MID.values())); by = {mm: [i for i in ids if MID[i] == mm] for mm in ms}; rg = random.Random(0); da, df = [], []
        for _ in range(4000):
            sub = [i for mm in (rg.choice(ms) for _ in ms) for i in by[mm]]; A1 = win(k, sub); A0 = win(ref, sub); da.append(A1[0] - A0[0]); df.append(A1[1] - A0[1])
        q = lambda v: [round(sorted(v)[100], 4), round(sorted(v)[3899], 4)]
        m['vs_ref'] = {'ref': ref, 'acc_diff': round(acc - win(ref, ids)[0], 4), 'macro_f1_diff': round(mf1 - win(ref, ids)[1], 4), 'mcnemar_this_only:ref_only': [b, c],
                       'mcnemar_p': round(binom(min(b, c), b + c), 4), 'acc_diff_ci95': q(da), 'macro_f1_diff_ci95': q(df),
                       'winner_disagreement_with_ref': sum(P(k, i).get('point_winner') != P(ref, i).get('point_winner') for i in ids)}
    M[k] = m
(OUT / f'compare_{setname}.json').write_text(json.dumps({'set': setname, 'ref': ref, 'files': SYS, 'n_clips': len(ids), 'n_matches': len(set(MID.values())), 'metrics': M}, ensure_ascii=False, indent=1))
cols = ['winner_acc', 'winner_macro_f1', 'pred_server_win_rate', 'server_acc', 'end_phase_acc', 'shot_exact', 'shot_within1', 'last_shot_acc', 'last_shot_macro_f1', 'all_5_fields', 'parse_failure_rate']
with open(OUT / f'compare_{setname}.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['system'] + cols + ['server_win_P', 'server_win_R', 'server_win_F1', 'receiver_win_P', 'receiver_win_R', 'receiver_win_F1',
                                                     'backhand_P', 'backhand_R', 'backhand_F1', 'forehand_F1', 'serve_F1', 'pred_backhand_n', 'commentary_all_facts', 'acc_diff_vs_ref', 'mf1_diff_vs_ref', 'mf1_ci95', 'mcnemar_p'])
    for k, m in M.items():
        v = m.get('vs_ref', {})
        w.writerow([k] + [m[c] for c in cols] + m['server_win_PRF'] + m['receiver_win_PRF'] + m['last_shot_PRF']['백핸드'] + [m['last_shot_PRF']['포핸드'][2], m['last_shot_PRF']['서브'][2],
                   m['last_shot_pred_dist'].get('백핸드', 0), m['commentary_v2']['all_stated_facts_correct'], v.get('acc_diff', ''), v.get('macro_f1_diff', ''), v.get('macro_f1_diff_ci95', ''), v.get('mcnemar_p', '')])
print(open(OUT / f'compare_{setname}.csv', encoding='utf-8-sig').read())
