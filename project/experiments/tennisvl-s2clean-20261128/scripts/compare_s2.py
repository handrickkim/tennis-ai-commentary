"""[s2] compare_ef.py 복사본(SYS·경로만 변경): 경로·SYS 만 변경. r1 결과는 r1 폴더에서 읽기만 함. 출력: results/compare/
출력: results/balanced_pw/val_compare.json, val_compare_by_match.csv"""
import csv, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / 'results/compare'; R1 = ROOT.parent / 'tennisvl-qlora-20261128'
SYS = ['r1/epoch1', 'r1/epoch2', 's2/epoch1', 's2/epoch2']
def f(s): return (ROOT if s.startswith('s2') else R1) / f"results/eval/tvl_val__{s.replace('/', '-')}.jsonl"
def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return round(p, 4), round(r, 4), round(2 * p * r / (p + r) if p + r else 0.0, 4)
def macro(gold, pred, labels):
    out = {}
    for l in labels:
        tp = sum(g == l and p == l for g, p in zip(gold, pred)); fp = sum(g != l and p == l for g, p in zip(gold, pred)); fn = sum(g == l and p != l for g, p in zip(gold, pred))
        out[l] = prf(tp, fp, fn)
    return out, round(sum(v[2] for v in out.values()) / len(labels), 4)
def bucket(n): return '1' if n == 1 else '2' if n == 2 else '3-4' if n <= 4 else '5-8' if n <= 8 else '9+'
res = {'sources': {}, 'systems': {}}; bymatch = defaultdict(dict)
for s in SYS:
    R = [json.loads(l) for l in open(f(s))]; res['sources'][s] = hashlib.sha256(f(s).read_bytes()).hexdigest(); assert len(R) == 340
    P = [r.get('pred') or {} for r in R]; G = [r['gold'] for r in R]
    rel = lambda x: None if x.get('point_winner') not in ('위쪽', '아래쪽') or x.get('server') not in ('위쪽', '아래쪽') else ('서버 득점' if x['point_winner'] == x['server'] else '리시버 득점')
    gr = [rel(g) for g in G]; pr = []
    for p, g in zip(P, G):   # 서버/리시버 판정은 '정답 서버' 기준으로 예측 득점 위치를 해석(서버 오인식과 분리)
        pw = p.get('point_winner'); pr.append(None if pw not in ('위쪽', '아래쪽') else ('서버 득점' if pw == g['server'] else '리시버 득점'))
    pwc, pwm = macro(gr, pr, ['서버 득점', '리시버 득점'])
    acc = lambda k: round(sum(p.get(k) == g[k] for p, g in zip(P, G)) / 340, 4)
    d = {'json_parse_rate': round(sum(bool(r.get('parsed')) for r in R) / 340, 4),
         'point_winner_acc': acc('point_winner'), 'point_winner_macro_f1': pwm,
         'server_win_PRF': pwc['서버 득점'], 'receiver_win_PRF': pwc['리시버 득점'],
         'confusion_gold_x_pred': dict(Counter(f'{g}→{p}' for g, p in zip(gr, pr))),
         'pred_server_win_rate': round(sum(p == '서버 득점' for p in pr) / 340, 4), 'gold_server_win_rate': round(sum(g == '서버 득점' for g in gr) / 340, 4),
         'server_acc': acc('server')}
    ep = macro([g['end_phase'] for g in G], [p.get('end_phase') for p in P], ['서브 종료', '랠리 종료']); d['end_phase_acc'] = acc('end_phase'); d['end_phase_macro_f1'] = ep[1]
    if s != 'f42':
        ls = macro([g['last_shot'] for g in G], [p.get('last_shot') for p in P], ['서브', '포핸드', '백핸드']); d['last_shot_acc'] = acc('last_shot'); d['last_shot_macro_f1'] = ls[1]
        d['last_shot_pred_dist'] = dict(Counter(p.get('last_shot') for p in P))
        sc = [(p.get('shot_count'), g['shot_count']) for p, g in zip(P, G)]
        ok = [(a, b) for a, b in sc if isinstance(a, int)]
        d['shot_count_mae'] = round(sum(abs(a - b) for a, b in ok) / max(1, len(ok)), 3); d['shot_count_within1'] = round(sum(abs(a - b) <= 1 for a, b in ok) / 340, 4)
    else:
        d['last_shot_acc'] = d['shot_count_mae'] = '해당 없음(F42 미학습)'
    rl = defaultdict(list)
    for p, g in zip(P, G): rl[bucket(g['shot_count'])].append(p.get('point_winner') == g['point_winner'])
    d['pw_acc_by_rally_len'] = {k: f"{round(sum(v)/len(v),3)} (n={len(v)})" for k, v in sorted(rl.items(), key=lambda x: ['1','2','3-4','5-8','9+'].index(x[0]))}
    mm = defaultdict(list)
    for r, p, g in zip(R, P, G): mm[r['match_id']].append(p.get('point_winner') == g['point_winner'])
    for k, v in mm.items(): bymatch[k][s] = round(sum(v) / len(v), 2)
    accs = [sum(v) / len(v) for v in mm.values()]; d['pw_acc_by_match_min_max_std'] = [round(min(accs), 2), round(max(accs), 2), round((sum((a - sum(accs)/len(accs))**2 for a in accs)/len(accs))**.5, 3)]
    res['systems'][s] = d
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'val_compare.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
with open(OUT / 'val_compare_by_match.csv', 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.writer(fh); w.writerow(['match_id'] + SYS)
    for k in sorted(bymatch): w.writerow([k] + [bymatch[k].get(s) for s in SYS])
print(json.dumps(res['systems'], ensure_ascii=False, indent=1))

# ---- 추가: 긴 랠리(5구+)·랠리 길이별 세부, r1/epoch2 대비 쌍대 비교
ext = {}
L = {s: [json.loads(l) for l in open(f(s))] for s in SYS}
base = {r['id']: r for r in L['r1/epoch2']}
for s in SYS:
    e = {}
    for name, cond in (('5+', lambda n: n >= 5), ('1-4', lambda n: n <= 4)):
        rr = [r for r in L[s] if cond(r['gold']['shot_count'])]; P = [r.get('pred') or {} for r in rr]; G = [r['gold'] for r in rr]
        rel = lambda pw, g: None if pw not in ('위쪽', '아래쪽') else ('서버 득점' if pw == g['server'] else '리시버 득점')
        gr = [rel(g['point_winner'], g) for g in G]; pr = [rel(p.get('point_winner'), g) for p, g in zip(P, G)]
        c, m = macro(gr, pr, ['서버 득점', '리시버 득점'])
        sc = [(p.get('shot_count'), g['shot_count']) for p, g in zip(P, G) if isinstance(p.get('shot_count'), int)]
        e[name] = {'n': len(rr), 'pw_acc': round(sum(p.get('point_winner') == g['point_winner'] for p, g in zip(P, G)) / len(rr), 4), 'pw_macro_f1': m,
                   'receiver_recall': c['리시버 득점'][1], 'pred_server_win_rate': round(sum(x == '서버 득점' for x in pr) / len(rr), 4),
                   'last_shot_acc': round(sum(p.get('last_shot') == g['last_shot'] for p, g in zip(P, G)) / len(rr), 4),
                   'end_phase_acc': round(sum(p.get('end_phase') == g['end_phase'] for p, g in zip(P, G)) / len(rr), 4),
                   'shot_count_mae': round(sum(abs(a - b) for a, b in sc) / max(1, len(sc)), 3)}
    if s != 'r1/epoch2':
        ok = lambda r: (r.get('pred') or {}).get('point_winner') == r['gold']['point_winner']
        b01 = sum(ok(base[r['id']]) and not ok(r) for r in L[s]); b10 = sum(not ok(base[r['id']]) and ok(r) for r in L[s])
        import math
        e['vs_r1e2_pw'] = {'r1e2_only_correct': b01, 'this_only_correct': b10,
                           'mcnemar_exact_p': round(min(1.0, 2 * sum(math.comb(b01 + b10, k) for k in range(min(b01, b10) + 1)) / 2 ** (b01 + b10)), 4) if b01 + b10 else 1.0}
        ch = {k: v.get(s) - v['r1/epoch2'] for k, v in bymatch.items() if v.get(s) is not None}
        e['per_match_vs_r1e2'] = {'better': sum(x > 0.001 for x in ch.values()), 'worse': sum(x < -0.001 for x in ch.values()), 'same': sum(abs(x) <= 0.001 for x in ch.values())}
    ext[s] = e
res['extra'] = ext
(OUT / 'val_compare.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps(ext, ensure_ascii=False, indent=1))
