"""웹 전체 경기 작업의 자동 분할 결과를 ZA 정답(match_points_reviewed set_01)과 비교(읽기만). usage: seg_eval_job.py <job_id> [set_01]
한계: 정답은 자동 분할 + 사람 검수로 만들어졌다(순환). 독립 일반화 성능이 아니다."""
import ast, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]; P = HERE.parent
src = (HERE / 'eval/seg_eval.py').read_text(); ns = {'np': np}
for n in ast.parse(src).body:   # seg_eval.py 의 iou·evaluate 를 그대로 재사용(모듈 실행 없이)
    if (isinstance(n, ast.FunctionDef) and n.name == 'evaluate') or (isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'iou'):
        exec(compile(ast.Module([n], []), 'seg_eval.py', 'exec'), ns)
jid = sys.argv[1]; SET = sys.argv[2] if len(sys.argv) > 2 else 'set_01'
G = P / 'datasets/gold-match-zverev-alcaraz-20261124-153323-65b8b315'
gold = [(x['clip_start_seconds'], x['clip_end_seconds'], x['clip_id']) for x in map(json.loads, open(G / 'match_points_reviewed.jsonl')) if x['set_id'] == SET]
exc = [x for x in map(json.loads, open(G / 'match_points_excluded.jsonl')) if x.get('set_id') == SET]
tl = json.loads((HERE / 'jobs' / jid / 'timeline.json').read_text()); dur = tl['duration_seconds']
pts = [p for p in tl['points'] if p['state'] == 'active']; dets = [(p['start_seconds'], p['end_seconds']) for p in pts]
out = {'job': jid, 'set': SET, 'segmenter': tl.get('segmenter'), 'mock': tl.get('mock'), 'duration': dur, 'detections': len(dets), 'gold': len(gold), 'excluded_in_gold_source': len(exc),
       'note': '정답 경계는 자동 분할 + 사람 검수 결과다(같은 규칙에 유리, 순환). 개발용 수치이며 독립 일반화 성능이 아니다.',
       'eval@0.5': ns['evaluate'](dets, gold, dur, 0.5), 'eval@0.3': ns['evaluate'](dets, gold, dur, 0.3)}
iou = ns['iou']
for u in out['eval@0.5']['unmatched_detections']:   # 초과 검출이 정답에서 제외된 포인트(검수 제외)와 겹치는지
    d = u['det']; u['overlaps_excluded'] = [(x.get('clip_id'), x.get('exclusion_reason') or x.get('reason') or x.get('status')) for x in exc
                                            if iou(d, (x.get('clip_start_seconds', -1), x.get('clip_end_seconds', -1))) > 0.3]
out['missed_gold_detail'] = [(g[2], g[0], g[1]) for g in gold if g[2] in out['eval@0.5']['missed_gold']]
(HERE / 'eval' / f'seg_eval_job_{jid}.json').write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False, indent=1))
