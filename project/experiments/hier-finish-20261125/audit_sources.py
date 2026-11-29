"""원본 라벨 파일·스키마 점검 + 서브 종료/랠리 종료 이진 변환 검사(읽기만, GPU 없음).
원본: datasets/gold-mm-events-v2-*/tennis_mm_events_v2.jsonl (46 = 학습 44 + 제외 2),
      datasets/gold-match-zverev-alcaraz-*/match_points_reviewed.jsonl (ZA 80)
파생: mm-retrain-prep-20261124/data/mm_events_v3_view.jsonl (124 = 44 + 80, v3·B 학습에 쓴 보기)
출력: results/source_audit.json
"""
from __future__ import annotations
import hashlib, json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = HERE.parents[1]
V2 = next((P / 'datasets').glob('gold-mm-events-v2-*/tennis_mm_events_v2.jsonl'))
ZA = next((P / 'datasets').glob('gold-match-zverev-alcaraz-*/match_points_reviewed.jsonl'))
VIEW = P / 'experiments/mm-retrain-prep-20261124/data/mm_events_v3_view.jsonl'
EXCL = set(json.loads((P / 'experiments/mm-retrain-prep-20261124/config.json').read_text())['excluded_clips'])
SIX = {'서브 에이스': '서브 종료', '서비스 위너': '서브 종료', '더블폴트': '서브 종료', '위너': '랠리 종료', '아웃': '랠리 종료', '네트 실수': '랠리 종료'}
KEYS = ('server_position', 'receiver_position', 'point_winner', 'finish_type')


def load(p): return [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    v2, za, view = load(V2), load(ZA), load(VIEW)
    res = {'files': {str(p): {'sha256': sha(p), 'rows': n} for p, n in ((V2, len(v2)), (ZA, len(za)), (VIEW, len(view)))}, 'checks': {}}
    for name, rows in (('v2', v2), ('za', za), ('view', view)):
        keys = Counter(k for r in rows for k in r)
        res['checks'][f'{name}_schema'] = {'keys_in_all_rows': sorted(k for k, c in keys.items() if c == len(rows)),
                                          'keys_partial': {k: c for k, c in keys.items() if c != len(rows)},
                                          'finish_values': dict(Counter(r.get('finish_type') for r in rows)),
                                          'unknown_finish': sorted({repr(r.get('finish_type')) for r in rows if r.get('finish_type') not in SIX}),
                                          'position_values': sorted({r.get(k) for r in rows for k in KEYS[:3]} - {None}),
                                          'duplicate_clip_ids': [c for c, n in Counter(r['clip_id'] for r in rows).items() if n > 1]}
    src = {r['clip_id']: r for r in v2 + za}
    mism = [(r['clip_id'], k, src[r['clip_id']].get(k), r.get(k)) for r in view for k in KEYS if src.get(r['clip_id'], {}).get(k) != r.get(k)]
    res['checks']['view_vs_source'] = {'view_ids_missing_in_source': [r['clip_id'] for r in view if r['clip_id'] not in src],
                                       'source_ids_not_in_view': sorted(set(src) - {r['clip_id'] for r in view}),
                                       'target_field_mismatches': mism}
    binary = Counter((r['clip_id'] in EXCL, SIX.get(r['finish_type'])) for r in view)
    res['checks']['binary_conversion'] = {'rows': len(view), 'converted': sum(r['finish_type'] in SIX for r in view),
                                         'failed': [r['clip_id'] for r in view if r['finish_type'] not in SIX],
                                         'counts': {f'{"excluded" if e else "used"}/{b}': n for (e, b), n in binary.items()},
                                         'excluded_in_view': sorted(EXCL & {r['clip_id'] for r in view})}
    res['ok'] = (not res['checks']['binary_conversion']['failed'] and not mism and not res['checks']['view_vs_source']['view_ids_missing_in_source']
                 and all(not res['checks'][f'{n}_schema']['unknown_finish'] and not res['checks'][f'{n}_schema']['duplicate_clip_ids'] for n in ('v2', 'za', 'view')))
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results/source_audit.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1)[:5000])


if __name__ == '__main__':
    main()
