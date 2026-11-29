"""포인트 쌍 평가(학습·검증 경기만, 공식 평가 경기 미사용). 정답(TennisVL 원시 주석 득점 선수·score_state=포인트 전 점수)은 채점에만 사용.
지표 분리: (1) 점수판 프레임 검출률 (2) 문자 인식 = 합의 상태가 score_state 와 일치(포인트 전 화면) (3) 득점 선수 Coverage (4) 판별한 것 중 Accuracy
사용: python eval_pairs.py <pairs.json> <tag>  → results/pairs_eval_<tag>.json / .csv"""
import csv, json, sys, time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import ocr_score as O  # noqa: E402
TVL = HERE.parent / 'tennisvl-qlora-20261128/data/clips'


def clip_path(v):
    f = Path(v).name
    return TVL / f if (TVL / f).exists() else HERE / 'clips' / f


def gold_state(ss, row_players):
    def get(d, name):
        for k, v in d.items():
            if k.lower() in name.lower().replace(' ', '') or name.split()[-1].lower() in k.lower(): return v
        return None
    g = ss['games_in_current_set']; p = ss['points_in_current_game']
    vals = [(get(g, n), get(p, n)) for n in row_players]
    if any(x is None for v in vals for x in v): return None
    norm = lambda x: 'AD' if str(x).upper() in ('A', 'AD') else str(x)
    return (int(vals[0][0]), norm(vals[0][1]), int(vals[1][0]), norm(vals[1][1]))


def main():
    pairs = json.load(open(HERE / sys.argv[1])); tag = sys.argv[2]; rows = []; t0 = time.time(); cache = {}
    for p in pairs:
        for key in ('clip_k', 'clip_next'):
            if p[key] not in cache: cache[p[key]] = O.read_clip(clip_path(p[key]), p['players'])
        b, a = cache[p['clip_k']], cache[p['clip_next']]; d = O.decide_pair(b, a)
        gs_b = gold_state(p['score_state_k'], b['row_players']) if b['row_players'] else None
        det = lambda x: sum(not isinstance(v, dict) and v != 'decode_fail' for v in x['detail'])
        rows.append({'tour': p['tour'], 'match_id': p['match_id'], 'k': p['k'], 'frames_total': len(b['detail']) + len(a['detail']),
                     'frames_detected': det(b) + det(a), 'state_before': b['state'], 'state_after': a['state'], 'gold_state_before': gs_b,
                     'state_before_matches_gold': (gs_b is not None and b['state'] is not None and tuple(b['state']) == gs_b),
                     'pred_winner': d['winner'], 'reason': d['reason'], 'gold_winner': p['gold_winner_name'],
                     'correct': '' if d['winner'] == 'unknown' else int(d['winner'] == p['gold_winner_name'])})
        print(p['tour'][:8], p['k'], b['state'], '→', a['state'], d['winner'], '| gold', p['gold_winner_name'], gs_b, flush=True)
    per = defaultdict(list)
    for r in rows: per[r['tour']].append(r); per['ALL'].append(r)
    S = {'ocr_version': O.__doc__.split(']')[0].strip('"[ '), 'pairs_file': sys.argv[1], 'seconds': round(time.time() - t0, 1), 'clips_read': len(cache), 'per_tournament': {}}
    for k, R in sorted(per.items()):
        dec = [r for r in R if r['pred_winner'] != 'unknown']; rd = [r for r in R if r['state_before'] is not None]
        S['per_tournament'][k] = {'pairs': len(R), 'scoreboard_frame_detect_rate': round(sum(r['frames_detected'] for r in R) / max(1, sum(r['frames_total'] for r in R)), 3),
                                  'consensus_read_before': f'{len(rd)}/{len(R)}', 'char_recognition_before_vs_score_state': f"{sum(r['state_before_matches_gold'] for r in rd)}/{len(rd)}",
                                  'winner_coverage': f'{len(dec)}/{len(R)}', 'winner_accuracy_on_decided': f"{sum(r['correct'] == 1 for r in dec)}/{len(dec)}",
                                  'unknown_reasons': dict(Counter(r['reason'].split(':')[0] for r in R if r['pred_winner'] == 'unknown'))}
    (HERE / 'results').mkdir(exist_ok=True)
    json.dump(S, open(HERE / f'results/pairs_eval_{tag}.json', 'w'), ensure_ascii=False, indent=1, default=str)
    with open(HERE / f'results/pairs_eval_{tag}.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(S, ensure_ascii=False, indent=1, default=str))


if __name__ == '__main__':
    main()
