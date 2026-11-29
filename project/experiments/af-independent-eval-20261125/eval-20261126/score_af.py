"""AF 독립 평가 채점·오류 분석 (CPU). 추론이 끝난 뒤에만 실행 — 고정 라벨 CSV(해시 확인)와 검수 메모를 여기서 처음 읽는다.
출력: results/summary.json, results/report_tables.md, results/per_point_long.csv, results/per_point_wide.csv
"""
from __future__ import annotations
import csv, hashlib, json, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
AF = HERE.parent
EXP = HERE.parents[1]
sys.path.insert(0, str(EXP / 'finetune-20261121-d9de859ba5')); sys.path.insert(0, str(EXP / 'multimodal-smoke-20261122-1160ee81'))
sys.path.insert(0, str(EXP / 'multimodal-events-20261122-v2'))
from train_events import parse, sign_test  # noqa: E402

CFG = json.loads((HERE / 'config.json').read_text())
FIN = ('위너', '네트 실수', '아웃', '더블폴트', '서브 에이스', '서비스 위너')
SERVE = ('서브 에이스', '서비스 위너', '더블폴트'); RALLY = ('위너', '아웃', '네트 실수')
SIDES = ('위쪽', '아래쪽')
SHOTS = {'드롭샷': ('드롭',), '로브': ('로브',), '발리': ('발리',), '스매시': ('스매시', '오버헤드'), '패싱샷': ('패싱',)}
INV = '(무효)'
GROUPS = {'v3 (5 fold)': [s for s in CFG['systems'] if s.startswith('v3_')], 'F형 (3 seed)': ['F42', 'F43', 'F44'], 'H형 (3 seed)': ['H42', 'H43', 'H44']}


def sha(b): return hashlib.sha256(b).hexdigest()


def load_gold():
    fr = json.loads((AF / CFG['freeze']).read_text()); p = AF / fr['labels_csv']['path']
    assert sha(p.read_bytes()) == fr['labels_csv']['sha256'] == CFG['frozen_labels_sha256'], '고정 라벨 해시 불일치'
    rows = {r['point_id']: r for r in csv.DictReader(open(p, encoding='utf-8-sig'))}
    return fr['eval_point_ids'], rows


def pred_of(text):
    if text is None:
        return {'server': None, 'point_winner': None, 'finish_type': None, 'parsed': False}
    _, p = parse(text); p = p or {}
    s = p.get('server') if p.get('server') is not None else p.get('server_position')
    return {'server': s if s in SIDES else None, 'point_winner': p.get('point_winner') if p.get('point_winner') in SIDES else None,
            'finish_type': p.get('finish_type') if p.get('finish_type') in FIN else None, 'parsed': bool(p)}


def shots(note):
    return [k for k, ws in SHOTS.items() if any(w in note for w in ws)]


def error_types(g, p):
    """정답 g(CSV 행), 예측 p → 오류 유형 목록(메모는 사후 분석 근거로만)."""
    t = []; gf, pf = g['finish_type'], p['finish_type']
    if p['server'] != g['server']: t.append('서브 선수 오류' if p['server'] else '서브 선수 무효')
    if pf is None: t.append('종료 방식 무효')
    elif pf != gf:
        pair = {gf, pf}
        if pair == {'서브 에이스', '서비스 위너'}: t.append('서브 에이스↔서비스 위너 혼동')
        elif '서비스 위너' in pair and pair & {'아웃', '네트 실수'}: t.append('서비스 위너↔아웃·네트 실수 혼동')
        elif pair == {'아웃', '네트 실수'}: t.append('랠리 중 아웃↔네트 실수 혼동')
        elif (gf in SERVE) != (pf in SERVE): t.append(f'서브/랠리 종료 그룹 오류({gf}→{pf})')
        else: t.append(f'랠리 종료 세부 오류({gf}→{pf})')
        if g.get('return_type') == '리턴 위너': t.append(f'리턴 위너 오분류(→{pf})')
        sh = shots(g['note'])
        if gf == '위너' and sh: t.append('특수 샷 위너 오류(' + '·'.join(sh) + ')')
    if p['point_winner'] is None: t.append('득점 선수 무효')
    elif p['point_winner'] != g['point_winner']:
        lh = g.get('last_hitter')
        if lh in SIDES and lh != g['point_winner'] and p['point_winner'] == lh:
            t.append('마지막 타구 선수를 득점자로 혼동')
        else:
            t.append('득점 선수 오류')
    return t


def metrics(ids, gold, preds):
    n = len(ids); c = Counter()
    conf = {gf: Counter() for gf in FIN}
    for i in ids:
        g, p = gold[i], preds[i]
        c['server'] += p['server'] == g['server']; c['point_winner'] += p['point_winner'] == g['point_winner']
        c['finish_type'] += p['finish_type'] == g['finish_type']
        c['all3'] += p['server'] == g['server'] and p['point_winner'] == g['point_winner'] and p['finish_type'] == g['finish_type']
        c['phase'] += p['finish_type'] is not None and (p['finish_type'] in SERVE) == (g['finish_type'] in SERVE)
        c['invalid'] += p['finish_type'] is None
        conf[g['finish_type']][p['finish_type'] or INV] += 1
    acc = {k: {'correct': c[k], 'n': n, 'acc': round(c[k] / n, 4)} for k in ('server', 'point_winner', 'finish_type', 'all3', 'phase')}
    prf = {}
    for f in FIN:
        tp = conf[f][f]; gp = sum(conf[f].values()); pp = sum(conf[g][f] for g in FIN)
        P = tp / pp if pp else None; R = tp / gp if gp else None
        F1 = 2 * P * R / (P + R) if P and R else (0.0 if gp and pp else None)
        prf[f] = {'support': gp, 'predicted': pp, 'tp': tp, 'precision': None if P is None else round(P, 3), 'recall': None if R is None else round(R, 3),
                  'f1': None if F1 is None else round(F1, 3)}
    present = [f for f in FIN if prf[f]['support']]
    macro = round(sum(prf[f]['f1'] or 0 for f in present) / len(present), 3)
    return {'accuracy': acc, 'invalid_finish': c['invalid'], 'per_class': prf, 'macro_f1_present_classes': macro,
            'confusion': {gf: dict(conf[gf]) for gf in FIN if conf[gf]}, 'predicted_counts': dict(Counter(preds[i]['finish_type'] or INV for i in ids))}


def main():
    ids, gold = load_gold(); assert len(ids) == CFG['n_eval']
    runs = {}
    for s in CFG['systems']:
        meta = json.loads((HERE / 'runs' / f'{s}_meta.json').read_text()); assert meta['status'] == 'success'
        p = HERE / 'runs' / f'{s}.jsonl'; assert sha(p.read_bytes()) == meta['output_sha256']
        recs = {json.loads(l)['point_id']: json.loads(l) for l in p.read_text().splitlines()}
        assert set(recs) == set(ids)
        runs[s] = recs
    res = {'n': len(ids), 'gold_finish': dict(Counter(gold[i]['finish_type'] for i in ids)),
           'gold_server_won': sum(gold[i]['server'] == gold[i]['point_winner'] for i in ids), 'systems': {}, 'paired': {}, 'groups': {}}
    P = {}
    for s, recs in runs.items():
        for dec in ('free', 'constrained'):
            P[(s, dec)] = {i: pred_of(recs[i][dec]) for i in ids}
            res['systems'][f'{s}|{dec}'] = metrics(ids, gold, P[(s, dec)])
        r = recs[ids[0]]
        res['systems'][f'{s}|constrained']['changed_points'] = sum(recs[i]['free'] != recs[i]['constrained'] for i in ids)
        if 'gated' in r:
            res['systems'][f'{s}|constrained']['gated_points'] = sum(recs[i]['gated'] for i in ids)
        pr = {}
        for k in ('server', 'point_winner', 'finish_type', 'all3'):
            ok = lambda d, i: (P[(s, d)][i]['server'] == gold[i]['server'] and P[(s, d)][i]['point_winner'] == gold[i]['point_winner'] and P[(s, d)][i]['finish_type'] == gold[i]['finish_type']) if k == 'all3' else P[(s, d)][i][k] == gold[i][k]
            a = sum(ok('constrained', i) and not ok('free', i) for i in ids); b = sum(ok('free', i) and not ok('constrained', i) for i in ids)
            pr[k] = {'constrained_only': a, 'free_only': b, 'sign_test_p': round(sign_test(a, b), 4)}
        res['paired'][s] = pr
    for gname, ss in GROUPS.items():
        for dec in ('free', 'constrained'):
            vals = {k: [res['systems'][f'{s}|{dec}']['accuracy'][k]['correct'] for s in ss] for k in ('server', 'point_winner', 'finish_type', 'all3')}
            res['groups'][f'{gname}|{dec}'] = {k: {'each': v, 'mean': round(sum(v) / len(v), 1), 'min': min(v), 'max': max(v)} for k, v in vals.items()}
            res['groups'][f'{gname}|{dec}']['macro_f1'] = [res['systems'][f'{s}|{dec}']['macro_f1_present_classes'] for s in ss]
    # 오류 유형 집계
    et = {}
    for (s, dec), pp in P.items():
        et[f'{s}|{dec}'] = dict(Counter(t for i in ids for t in error_types(gold[i], pp[i])).most_common())
    res['error_types'] = et
    # 포인트별 어려움(모든 학습 모델 자유 생성 기준)
    trained = [s for s in CFG['systems'] if s != 'base']
    res['finish_correct_by_point_free'] = {i: sum(P[(s, 'free')][i]['finish_type'] == gold[i]['finish_type'] for s in trained) for i in ids}
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results/summary.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n')
    # CSV
    with open(HERE / 'results/per_point_long.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['point_id', 'system', 'decoding', 'gold_server', 'gold_point_winner', 'gold_finish_type', 'gold_last_hitter', 'gold_return_type',
                    'pred_server', 'pred_point_winner', 'pred_finish_type', 'server_ok', 'winner_ok', 'finish_ok', 'all3_ok', 'error_types', 'raw_output', 'duration_s', 'review_note'])
        for i in ids:
            g = gold[i]
            for (s, dec), pp in P.items():
                p = pp[i]
                w.writerow([i, s, dec, g['server'], g['point_winner'], g['finish_type'], g['last_hitter'], g['return_type'],
                            p['server'] or INV, p['point_winner'] or INV, p['finish_type'] or INV,
                            int(p['server'] == g['server']), int(p['point_winner'] == g['point_winner']), int(p['finish_type'] == g['finish_type']),
                            int(p['server'] == g['server'] and p['point_winner'] == g['point_winner'] and p['finish_type'] == g['finish_type']),
                            '; '.join(error_types(g, p)), runs[s][i][dec], runs[s][i]['duration_seconds'], g['note']])
    with open(HERE / 'results/per_point_wide.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); cols = [(s, d) for s in CFG['systems'] for d in ('free', 'constrained')]
        w.writerow(['point_id', 'duration_s', 'gold (서버/득점/종료)', 'finish_correct_count_free(11모델)'] + [f'{s}:{d}' for s, d in cols] + ['review_note'])
        for i in ids:
            g = gold[i]
            w.writerow([i, runs['base'][i]['duration_seconds'], f"{g['server']}/{g['point_winner']}/{g['finish_type']}", res['finish_correct_by_point_free'][i]]
                       + ['/'.join(x or INV for x in (P[c][i]['server'], P[c][i]['point_winner'], P[c][i]['finish_type'])) for c in cols] + [g['note']])
    tables(res)


def tables(res):
    L = ['# AF 독립 평가 표 (n = %d, 고정 라벨 sha %s…)\n' % (res['n'], CFG['frozen_labels_sha256'][:8]),
         '정답 분포: ' + ', '.join(f'{k} {v}' for k, v in res['gold_finish'].items()) + f" · 서버 득점 {res['gold_server_won']}/{res['n']}\n",
         '| 시스템 | 생성 | 서브 선수 | 득점 선수 | 종료 방식 | 3항목 | 서브/랠리 | 무효 | macro-F1 |', '|---|---|---|---|---|---|---|---|---|']
    for k, m in res['systems'].items():
        s, d = k.split('|'); a = m['accuracy']
        L.append(f"| {s} | {'자유' if d == 'free' else '제약'} | " + ' | '.join(f"{a[x]['correct']}/{a[x]['n']} ({a[x]['acc']:.1%})" for x in ('server', 'point_winner', 'finish_type', 'all3', 'phase'))
                 + f" | {m['invalid_finish']} | {m['macro_f1_present_classes']} |")
    L += ['\n## 묶음 요약 (정답 수: 각 / 평균 [최소–최대])', '| 묶음 | 생성 | 서브 | 득점 | 종료 | 3항목 | macro-F1 |', '|---|---|---|---|---|---|---|']
    for k, g in res['groups'].items():
        n, d = k.split('|')
        L.append(f"| {n} | {'자유' if d == 'free' else '제약'} | " + ' | '.join(f"{g[x]['each']} → {g[x]['mean']} [{g[x]['min']}–{g[x]['max']}]" for x in ('server', 'point_winner', 'finish_type', 'all3')) + f" | {g['macro_f1']} |")
    L += ['\n## 자유 vs 제약 (짝 비교, 부호검정)', '| 시스템 | 바뀐 포인트 | 종료 방식 제약만/자유만 (p) | 3항목 제약만/자유만 (p) |', '|---|---|---|---|']
    for s, p in res['paired'].items():
        ch = res['systems'][f'{s}|constrained'].get('changed_points')
        L.append(f"| {s} | {ch} | {p['finish_type']['constrained_only']}/{p['finish_type']['free_only']} ({p['finish_type']['sign_test_p']}) | {p['all3']['constrained_only']}/{p['all3']['free_only']} ({p['all3']['sign_test_p']}) |")
    for k, m in res['systems'].items():
        L += [f'\n## {k} — 종료 방식별 P/R/F1 · 혼동행렬(행 = 정답, 열 = 예측)', '| 클래스 | 정답 수 | 예측 수 | TP | P | R | F1 |', '|---|---|---|---|---|---|---|']
        for f, v in m['per_class'].items():
            L.append(f"| {f} | {v['support']} | {v['predicted']} | {v['tp']} | {v['precision']} | {v['recall']} | {v['f1']} |")
        cols = list(FIN) + [INV]
        L += ['', '| 정답 \\ 예측 | ' + ' | '.join(cols) + ' |', '|---' * (len(cols) + 1) + '|']
        for gf, row in m['confusion'].items():
            L.append(f'| {gf} | ' + ' | '.join(str(row.get(c, 0)) for c in cols) + ' |')
    (HERE / 'results/report_tables.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
