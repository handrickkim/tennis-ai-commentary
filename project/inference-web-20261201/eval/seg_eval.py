"""자동 포인트 분할 개발용 평가(CPU, 시험 발췌 영상만, 정답 라벨 읽기만). usage: seg_eval.py <scratch> → <scratch>/seg_eval.json·.md

정답(둘 다 '자동 분할 + 사람 검수' 결과 — 분할 규칙과 독립이 아님 → 개발용 성능, 낙관적일 수 있음):
- ZA: datasets/gold-match-zverev-alcaraz…/match_points_reviewed.jsonl set_01 의 clip_start/end (발췌 40–220초 → −40초)
- AF: af-independent-eval labels_af.csv, 정답 확실성 '확실', S2 (발췌 0–200초)
제외: 발췌 경계에 걸린 정답(완전히 안에 있는 것만), 발췌 시작 1초 안·끝 1초 안에 닿는 검출(잘린 구간).
매칭: IoU 내림차순 탐욕적 일대일(τ = 0.5 주 기준, 0.3 보조). 지표: P·R·F1, 매칭 쌍의 평균 Temporal IoU, 시작·종료 오차(초).
초과 검출 분류: 어떤 정답과도 겹치지 않음(정답 없는 장면) / 정답과 겹치나 IoU < τ(경계 오차·분할) / 같은 정답에 2개 이상 겹침(중복·분할).
"""
import csv, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]; P = HERE.parent; sys.dont_write_bytecode = True; sys.path.insert(0, str(HERE))
import match_analysis as MA  # noqa: E402
work = Path(sys.argv[1]).resolve(); S = work.parent if (work.parent / 'za_s1_40_220.mp4').exists() else work


def gold_za():
    r = [json.loads(l) for l in open(P / 'datasets/gold-match-zverev-alcaraz-20261124-153323-65b8b315/match_points_reviewed.jsonl')]
    return [(x['clip_start_seconds'] - 40, x['clip_end_seconds'] - 40, x['clip_id']) for x in r if x['set_id'] == 'set_01' and 40 <= x['clip_start_seconds'] and x['clip_end_seconds'] <= 220]


def gold_af():
    r = [x for x in csv.DictReader(open(P / 'experiments/af-independent-eval-20261125/labels/labels_af.csv', encoding='utf-8-sig')) if x['certainty'] == '확실' and x['set_id'] == 'S2']
    return [(float(x['start_seconds']), float(x['end_seconds']), x['point_id']) for x in r if float(x['end_seconds']) <= 200]


iou = lambda a, b: max(0.0, min(a[1], b[1]) - max(a[0], b[0])) / max(1e-9, max(a[1], b[1]) - min(a[0], b[0]))


def evaluate(dets, gold, dur, tau):
    dets = [d for d in dets if d[0] > 1.0 and d[1] < dur - 1.0]   # 발췌 경계에 잘린 검출 제외
    pairs = sorted(((iou(d, g), i, j) for i, d in enumerate(dets) for j, g in enumerate(gold)), reverse=True); ud, ug, m = set(), set(), []
    for v, i, j in pairs:
        if v >= tau and i not in ud and j not in ug: ud.add(i); ug.add(j); m.append((i, j, v))
    tp = len(m); P_ = tp / len(dets) if dets else 0.0; R_ = tp / len(gold) if gold else 0.0
    se = [dets[i][0] - gold[j][0] for i, j, _ in m]; ee = [dets[i][1] - gold[j][1] for i, j, _ in m]
    extra = []
    for i, d in enumerate(dets):
        if i in ud: continue
        ov = [(iou(d, g), g[2]) for g in gold if iou(d, g) > 0]
        extra.append({'det': [round(d[0], 2), round(d[1], 2)], 'cause': '정답 없는 장면(리플레이·포인트 사이·판단불가 포인트 등)' if not ov else f'정답과 겹치나 IoU<{tau}(경계 오차·분할)', 'overlaps': [(round(v, 2), n) for v, n in ov]})
    dup = {g[2]: sum(iou(d, g) > 0.05 for d in dets) for g in gold}; dup = {k: v for k, v in dup.items() if v >= 2}
    miss = [g[2] for j, g in enumerate(gold) if j not in ug]
    return {'tau': tau, 'detections_evaluated': len(dets), 'gold': len(gold), 'matched': tp, 'precision': round(P_, 3), 'recall': round(R_, 3),
            'f1': round(2 * P_ * R_ / (P_ + R_), 3) if P_ + R_ else 0.0, 'mean_tIoU_matched': round(float(np.mean([v for *_, v in m])), 3) if m else None,
            'start_err_s(det−gold) median/mean_abs': [round(float(np.median(se)), 2), round(float(np.mean(np.abs(se))), 2)] if se else None,
            'end_err_s median/mean_abs': [round(float(np.median(ee)), 2), round(float(np.mean(np.abs(ee))), 2)] if ee else None,
            'unmatched_detections': extra, 'missed_gold': miss, 'gold_with_multiple_detections': dup}


out = {'note': '개발용 성능: 정답 경계가 자동 분할 + 사람 검수에서 나왔으므로 같은 규칙에 유리(순환). 시험 발췌 2개(각 3분)뿐.', 'videos': {}}
for name, vid, gold in (('ZA_set1_40-220s', S / 'za_s1_40_220.mp4', gold_za()), ('AF_set2_0-200s', S / 'af_s2_0_200.mp4', gold_af())):
    w = work / f'seg_{name}'; w.mkdir(parents=True, exist_ok=True)
    res = MA.segment_all(vid, w)   # 두 규칙 모두
    dur = res['duration']; V = {'gold_points': len(gold), 'duration': round(dur, 1), 'rules': {}}
    for rule, pts in res['rules'].items():
        kept = [p for p in pts if p['confidence'] != 'excluded']; dets = [(p['start_seconds'], p['end_seconds']) for p in kept]
        V['rules'][rule] = {'segments': len(pts), 'excluded_by_rule': len(pts) - len(kept), 'plausibility': MA.plausibility(kept, dur),
                            'eval@0.5': evaluate(dets, gold, dur, 0.5), 'eval@0.3': evaluate(dets, gold, dur, 0.3)}
    V['auto_old(count)'] = max(V['rules'], key=lambda k: (sum(1 for p in res['rules'][k] if p['confidence'] != 'excluded'), k == 'za'))
    V['auto_new(plausibility)'] = MA.choose_rule({k: [p for p in v if p['confidence'] != 'excluded'] for k, v in res['rules'].items()}, dur)[0]
    out['videos'][name] = V
(work / 'seg_eval.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
md = ['# 자동 분할 개발용 평가', '', out['note'], '', '| 영상 | 규칙 | 검출(평가) | 정답 | 매칭 | P | R | F1 | 평균 tIoU | 시작 오차 중앙/평균절대 | 종료 오차 | 정답 없는 검출 | 경계 오차·분할 | 중복 정답 |', '|' + '---|' * 14]
for n, V in out['videos'].items():
    for r, x in V['rules'].items():
        e = x['eval@0.5']; c = ['none' if u['cause'].startswith('정답 없는') else 'part' for u in e['unmatched_detections']]
        md.append(f"| {n} | {r} | {e['detections_evaluated']} | {e['gold']} | {e['matched']} | {e['precision']} | {e['recall']} | {e['f1']} | {e['mean_tIoU_matched']} | {e['start_err_s(det−gold) median/mean_abs']} | {e['end_err_s median/mean_abs']} | {c.count('none')} | {c.count('part')} | {len(e['gold_with_multiple_detections'])} |")
    md.append(f"| {n} | 자동 선택 | 기존(후보 수): {V['auto_old(count)']} · 개선(타당성): {V['auto_new(plausibility)']} | | | | | | | | | | | |")
(work / 'seg_eval.md').write_text('\n'.join(md) + '\n'); print('\n'.join(md))
