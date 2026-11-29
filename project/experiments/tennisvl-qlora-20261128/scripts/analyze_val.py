"""검증(val, 17경기 340개) 오류·편향 분석 — 모델 선택은 이 데이터로만. 공식 평가·AF 결과는 읽지 않는다.
입력: results/eval/tvl_val__<system>.jsonl  → results/val_analysis.json, results/val_error_examples.jsonl
분석: 핵심 지표 표, 리시버 득점 recall, 예측 분포(서버 득점 편향), 대회·성별·프레임 수·타구 수 구간별 득점 선수 정확도,
      출력 내부 모순(타구 수 ≥3 인데 서브 종료 / 1구인데 last_shot≠서브 등), 마지막 타구 혼동, 대표 오류 사례"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))


def rd(p): return [json.loads(l) for l in open(p)]


def rel(r, pos): return None if pos is None else ('서버' if pos == r['gold']['server'] else '리시버')


def core(R, system):
    import evaluate as E
    m = E.metrics(R); pw = m['point_winner']
    rec = lambda c: (lambda rr: round(sum(rel(r, r['pred']['point_winner']) == c for r in rr) / len(rr), 4) if rr else None)([r for r in R if rel(r, r['gold']['point_winner']) == c])
    out = {'n': m['n'], 'json_parse_rate': round(m['json_parsed'] / m['n'], 4),
           'server_acc': m['server']['acc'], 'point_winner_acc': pw['acc'], 'point_winner_macro_f1(서버/리시버)': pw['macro_f1_server_vs_receiver'],
           'receiver_win_recall': rec('리시버'), 'server_win_recall': rec('서버'), 'pred_server_win_rate': pw['pred_server_win_rate'], 'gold_server_win_rate': pw['gold_server_win_rate'],
           'end_phase_acc': m['end_phase']['acc'] if isinstance(m.get('end_phase'), dict) else None,
           'end_phase_macro_f1': m['end_phase'].get('macro_f1') if isinstance(m.get('end_phase'), dict) else None,
           'last_shot_acc': m['last_shot']['acc'] if isinstance(m.get('last_shot'), dict) else m.get('last_shot'),
           'shot_count_mae': m['shot_count']['mae'] if isinstance(m.get('shot_count'), dict) else m.get('shot_count'),
           'shot_count_exact': m['shot_count']['exact'] if isinstance(m.get('shot_count'), dict) else None,
           'shot_count_within1': m['shot_count']['within1'] if isinstance(m.get('shot_count'), dict) else None,
           'server+winner+end_phase': m['server+winner+end_phase'],
           'confusion': {'point_winner': pw['confusion_gold_x_pred'], 'end_phase': m['end_phase'].get('confusion_gold_x_pred') if isinstance(m.get('end_phase'), dict) else None,
                         'last_shot': m['last_shot'].get('confusion_gold_x_pred') if isinstance(m.get('last_shot'), dict) else None,
                         'shot_count_pred_dist': m['shot_count'].get('pred_dist') if isinstance(m.get('shot_count'), dict) else None}}
    return out


def groups(R):
    G = {}
    def acc(rr, k='point_winner'): return {'n': len(rr), 'acc': round(sum(r['pred'][k] == r['gold'][k] for r in rr) / len(rr), 3)} if rr else None
    bucket = lambda n: '1' if n == 1 else '2' if n == 2 else '3-4' if n <= 4 else '5-8' if n <= 8 else '9+'
    for name, key in (('tournament', lambda r: r['match_id'].split('-')[2]), ('gender', lambda r: r['match_id'].split('-')[1]), ('frames', lambda r: r['frames']),
                      ('gold_shot_count', lambda r: bucket(r['gold']['shot_count'])), ('match', lambda r: r['match_id'])):
        d = defaultdict(list)
        for r in R: d[key(r)].append(r)
        G[name] = {str(k): {'point_winner': acc(v), 'end_phase': acc(v, 'end_phase')} for k, v in sorted(d.items(), key=lambda kv: str(kv[0]))}
    return G


def inconsistency(R):
    c = Counter()
    for r in R:
        p = r['pred']
        if p['shot_count'] is None or p['end_phase'] is None: continue
        if p['shot_count'] >= 3 and p['end_phase'] == '서브 종료': c['shot>=3 but 서브 종료'] += 1
        if p['shot_count'] == 1 and p['last_shot'] not in (None, '서브'): c['shot=1 but last_shot≠서브'] += 1
        if p['shot_count'] >= 2 and p['last_shot'] == '서브': c['shot>=2 but last_shot=서브'] += 1
        if p['shot_count'] == 1 and p['end_phase'] == '랠리 종료': c['shot=1 but 랠리 종료'] += 1
        # 타구 수 홀짝 → 마지막 타자: 홀수 = 서버. 위너면 득점자 = 마지막 타자 — 종료 방식이 없어 판단 불가이므로 기록만
    c['n_checked'] = sum(r['pred']['shot_count'] is not None and r['pred']['end_phase'] is not None for r in R)
    return dict(c)


def main():
    systems = sys.argv[1].split(','); res = {}; ex = []
    for s in systems:
        R = rd(ROOT / f"results/eval/tvl_val__{s.replace('/', '-')}.jsonl")
        res[s] = {'core': core(R, s), 'inconsistency': inconsistency(R) if s != 'f42' else '해당 없음', 'groups': groups(R)}
        for r in R:
            if r['pred']['point_winner'] != r['gold']['point_winner'] and len([e for e in ex if e['system'] == s]) < 15:
                ex.append({'system': s, 'id': r['id'], 'gold': r['gold'], 'output': r['output'], 'frames': r['frames']})
    (ROOT / 'results/val_analysis.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    (ROOT / 'results/val_error_examples.jsonl').write_text(''.join(json.dumps(e, ensure_ascii=False) + '\n' for e in ex))
    for s in systems: print(s, json.dumps({k: v for k, v in res[s]['core'].items() if k != 'confusion'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
