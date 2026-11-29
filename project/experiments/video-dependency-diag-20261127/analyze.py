"""진단 결과 분석(CPU) — outputs/preds_F*.jsonl(해시 확인) → results/summary.json, results/per_point.csv"""
from __future__ import annotations
import csv, hashlib, json, math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent; EXP = HERE.parent
VIEW = EXP / 'hier-finish-20261125/data/view_za_split.jsonl'
FIN = ['위너', '아웃', '네트 실수', '서브 에이스', '서비스 위너', '더블폴트']; F3 = ('server', 'point_winner', 'finish_type'); CONDS = ('A', 'B1', 'B2', 'C')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ms(xs):
    m = sum(xs) / len(xs); return [round(m, 4), round(math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)), 4) if len(xs) > 1 else 0.0]


def main():
    G = {}
    for l in VIEW.read_text().splitlines():
        if l.strip():
            v = json.loads(l); G[v['clip_id']] = {'server': v['server_position'], 'point_winner': v['point_winner'], 'finish_type': v['finish_type']}
    per = {}; rows = []
    for s in (42, 43, 44):
        p = HERE / f'outputs/preds_F{s}.jsonl'; assert sha(p) == (HERE / f'outputs/preds_F{s}.sha256').read_text().strip()
        R = [json.loads(l) for l in p.read_text().splitlines()]; n = len(R); d = {'A_reproduces_stored': sum(r['A_equals_stored'] for r in R)}
        acc = lambda c, k, ref: sum(r[c]['pred'][k] == ref(r)[k] for r in R) / n
        all3 = lambda c, ref: sum(all(r[c]['pred'][k] == ref(r)[k] for k in F3) for r in R) / n
        own = lambda r: G[r['clip_id']]; don = lambda r: G[r['donor']]
        for c in CONDS:
            e = {f'{k}_acc_vs_own': round(acc(c, k, own), 4) for k in F3}; e['all3_vs_own'] = round(all3(c, own), 4)
            if c == 'C':
                e.update({f'{k}_acc_vs_donor': round(acc(c, k, don), 4) for k in F3}); e['all3_vs_donor'] = round(all3(c, don), 4)
            e['pred_finish_dist'] = dict(Counter(r[c]['pred']['finish_type'] for r in R))
            e['pred_server_win_rate'] = round(sum(r[c]['pred']['point_winner'] is not None and r[c]['pred']['point_winner'] == r[c]['pred']['server'] for r in R) / n, 4)
            e['invalid'] = sum(any(r[c]['pred'][k] is None for k in F3) for r in R)
            if c != 'A':
                e['change_vs_A'] = {k: round(sum(r[c]['pred'][k] != r['A']['pred'][k] for r in R) / n, 4) for k in F3}
                e['change_vs_A']['any'] = round(sum(r[c]['pred'] != r['A']['pred'] for r in R) / n, 4)
                srv = [r for r in R if own(r)['point_winner'] == own(r)['server']]; rcv = [r for r in R if own(r)['point_winner'] != own(r)['server']]
                ch = lambda rs: round(sum(r[c]['pred'] != r['A']['pred'] for r in rs) / len(rs), 4) if rs else None
                e['change_by_gold_role'] = {'server_won': ch(srv), 'receiver_won': ch(rcv)}
                e['change_by_gold_finish'] = {f: ch([r for r in R if own(r)['finish_type'] == f]) for f in FIN}
                e['change_by_A_pred'] = {'A_pred_server_win': ch([r for r in R if r['A']['pred']['point_winner'] == r['A']['pred']['server']]),
                                         'A_pred_service_winner': ch([r for r in R if r['A']['pred']['finish_type'] == '서비스 위너'])}
            d[c] = e
        # 영상과 무관한 반복: A = B2 = C (검은 화면·다른 영상에서도 같은 출력)
        d['same_A_B2_C'] = {k: round(sum(r['A']['pred'][k] == r['B2']['pred'][k] == r['C']['pred'][k] for r in R) / n, 4) for k in F3}
        d['same_A_B2_C']['all3'] = round(sum(r['A']['pred'] == r['B2']['pred'] == r['C']['pred'] for r in R) / n, 4)
        # C 에서 바뀐 예측이 교체 영상 정답과 더 맞는가
        chg = [r for r in R if r['C']['pred'] != r['A']['pred']]
        d['C_changed'] = {'n': len(chg), **{f'{k}_matches_donor': sum(r['C']['pred'][k] == don(r)[k] for r in chg) for k in ('point_winner', 'finish_type')},
                          **{f'{k}_matches_own': sum(r['C']['pred'][k] == own(r)[k] for r in chg) for k in ('point_winner', 'finish_type')},
                          'own_and_donor_same_finish': sum(own(r)['finish_type'] == don(r)['finish_type'] for r in chg)}
        per[s] = d
        for r in R:
            rows.append({'seed': s, 'clip_id': r['clip_id'], 'donor': r['donor'], 'gold': json.dumps(own(r), ensure_ascii=False), 'donor_gold': json.dumps(don(r), ensure_ascii=False),
                         **{c: json.dumps(r[c]['pred'], ensure_ascii=False) for c in CONDS}})
    agg = {}
    for c in CONDS:
        agg[c] = {k: ms([per[s][c][k] for s in (42, 43, 44)]) for k in per[42][c] if isinstance(per[42][c][k], (int, float))}
        if c != 'A': agg[c]['change_vs_A'] = {k: ms([per[s][c]['change_vs_A'][k] for s in (42, 43, 44)]) for k in per[42][c]['change_vs_A']}
    agg['same_A_B2_C'] = {k: ms([per[s]['same_A_B2_C'][k] for s in (42, 43, 44)]) for k in per[42]['same_A_B2_C']}
    out = {'note': 'ZA 2세트 50 개발 데이터. B1·B2·C 는 학습 분포 밖 입력', 'per_seed': per, 'mean_sd': agg}
    (HERE / 'results').mkdir(exist_ok=True); (HERE / 'results/summary.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
    with open(HERE / 'results/per_point.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(agg, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
