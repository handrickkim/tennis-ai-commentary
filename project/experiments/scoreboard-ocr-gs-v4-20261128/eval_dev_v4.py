"""개발 22쌍(../scoreboard-ocr-gs-20261128/sample_pairs.json)만으로 v4 변형 비교. 독립 38쌍은 사용하지 않는다.
사용: python eval_dev_v4.py <variant: board|cell> → results/dev_<variant>.json/.csv. 정답은 채점에만 사용."""
import csv, json, sys, time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent; V3D = HERE.parent / 'scoreboard-ocr-gs-20261128'
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(V3D))
import ocr_score_v4 as O  # noqa: E402
import eval_pairs as E3   # noqa: E402  (clip_path, gold_state 재사용)


def main():
    variant = sys.argv[1]; cell = variant == 'cell'
    pairs = json.load(open(V3D / 'sample_pairs.json')); cache = {}; rows = []; t0 = time.time()
    for p in pairs:
        for key in ('clip_k', 'clip_next'):
            if p[key] not in cache: cache[p[key]] = O.read_clip(E3.clip_path(p[key]), p['players'], p['tour'], cell)
        b, a = cache[p['clip_k']], cache[p['clip_next']]; d = O.decide_pair(b, a)
        gs = E3.gold_state(p['score_state_k'], b['row_players']) if b['row_players'] else None
        rows.append({'tour': p['tour'], 'match_id': p['match_id'], 'k': p['k'], 'frames_read': b['frames'] + a['frames'], 'frames_detected': b['detected'] + a['detected'],
                     'state_before': b['state'], 'before_at_s': b['at_s'], 'state_after': a['state'], 'after_at_s': a['at_s'], 'gold_state_before': gs,
                     'state_before_matches_gold': gs is not None and b['state'] is not None and tuple(b['state']) == gs, 'cells_filled': b['cells_filled'] + a['cells_filled'],
                     'pred_winner': d['winner'], 'reason': d['reason'], 'gold_winner': p['gold_winner_name'], 'correct': '' if d['winner'] == 'unknown' else int(d['winner'] == p['gold_winner_name'])})
        print(p['tour'][:8], p['k'], b['state'], '→', a['state'], d['winner'], '| gold', p['gold_winner_name'], gs, flush=True)
    per = defaultdict(list)
    for r in rows: per[r['tour']].append(r); per['ALL'].append(r)
    S = {'variant': variant, 'seconds': round(time.time() - t0, 1), 'per_tournament': {}}
    for k, R in sorted(per.items()):
        dec = [r for r in R if r['pred_winner'] != 'unknown']; rd = [r for r in R if r['state_before'] is not None]
        S['per_tournament'][k] = {'pairs': len(R), 'frame_detect_rate': round(sum(r['frames_detected'] for r in R) / max(1, sum(r['frames_read'] for r in R)), 3),
                                  'stable_read_before': f'{len(rd)}/{len(R)}', 'char_recognition_before_vs_score_state': f"{sum(r['state_before_matches_gold'] for r in rd)}/{len(rd)}",
                                  'winner_coverage': f'{len(dec)}/{len(R)}', 'winner_accuracy_on_decided': f"{sum(r['correct'] == 1 for r in dec)}/{len(dec)}",
                                  'cells_filled': sum(r['cells_filled'] for r in R), 'unknown_reasons': dict(Counter(r['reason'].split(':')[0] for r in R if r['pred_winner'] == 'unknown'))}
    (HERE / 'results').mkdir(exist_ok=True)
    json.dump(S, open(HERE / f'results/dev_{variant}.json', 'w'), ensure_ascii=False, indent=1, default=str)
    with open(HERE / f'results/dev_{variant}.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(S, ensure_ascii=False, indent=1, default=str))


if __name__ == '__main__':
    main()
