"""세부 종료 방식 오류 패턴 분석 (읽기만, GPU 없음, 새 추론 없음).

입력(수정하지 않음)
 - hier-finish-20261125/results/per_point.csv : F형(A) seed 42·43·44, H형(B3·H 자유·B2 Oracle) seed 42·43·44 예측
 - hier-finish-20261125/data/view_za_split.jsonl : 정답·타구 순서·구간
 - mm-retrain-prep-20261124/results/frame_manifest_variable16.json : 모델이 실제로 본 프레임
 - lastshot-feasibility-20261124/labels_human.csv : 사람 검수 마지막 타구·종료 이벤트 프레임(24포인트, 그중 S2 15)
출력: results/error_patterns.json, results/per_point_features.csv
ZA 2세트 = 탐색적 데이터.
"""
from __future__ import annotations
import csv, json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PP = EXP / 'hier-finish-20261125/results/per_point.csv'
VIEW = EXP / 'hier-finish-20261125/data/view_za_split.jsonl'
MAN = EXP / 'mm-retrain-prep-20261124/results/frame_manifest_variable16.json'
LS = EXP / 'lastshot-feasibility-20261124/labels_human.csv'
SERVE = ('서브 에이스', '서비스 위너', '더블폴트'); RALLY = ('위너', '아웃', '네트 실수'); SIX = RALLY + SERVE
MODELS = [f'A/{s}' for s in (42, 43, 44)] + [f'B3/{s}' for s in (42, 43, 44)]   # 실제 배포 가능한 6개
grp = lambda f: '서브 종료' if f in SERVE else '랠리 종료'


def dur_bin(d): return '≤5초' if d <= 5 else ('5–8초' if d <= 8 else ('8–15초' if d <= 15 else '>15초'))


def main():
    pp = list(csv.DictReader(open(PP, encoding='utf-8-sig')))
    view = {json.loads(l)['clip_id']: json.loads(l) for l in VIEW.read_text(encoding='utf-8').splitlines() if l.strip()}
    man = json.loads(MAN.read_text())['clips']
    ls = {r['point_id']: r for r in csv.DictReader(open(LS, encoding='utf-8-sig'))}
    res = {'note': 'ZA S2 50 탐색적. 모델 6개 = F형(A) seed 42·43·44 + H형 B3 seed 42·43·44. Oracle 조건 제외'}

    # 1. 클래스별 재현율·오분류 방향 (6개 모델 합계, 그리고 F/H 분리)
    by_cls = {}
    for c in SIX:
        pts = [r for r in pp if r['gold_finish'] == c]
        ent = {'n_points': len(pts)}
        for name, ms in (('F', MODELS[:3]), ('H', MODELS[3:]), ('all6', MODELS)):
            preds = Counter(r[m] for r in pts for m in ms)
            ent[name] = {'correct': preds[c], 'total': len(pts) * len(ms), 'pred_dist': dict(preds.most_common())}
        by_cls[c] = ent
    res['by_class'] = by_cls

    # 2. 포인트별 특징 + 6개 모델 정답 수
    feats = []
    for r in pp:
        cid = r['clip_id']; v = view[cid]; fr = man[cid]['frames']
        a, e = v['window']; fps = v['source_fps']; idx = [f['source_index'] for f in fr]
        seq = v.get('shot_sequence') or []
        last = seq[-1] if seq else {}
        row = {'clip_id': cid, 'gold': r['gold_finish'], 'phase': r['gold_phase'], 'dur_s': round((e - a) / fps, 2),
               'shot_count': v.get('shot_count'), 'serve_attempts': v.get('serve_attempts'),
               'last_shot': last.get('shot'), 'last_hitter': last.get('player_position'),
               'server': v['server_position'], 'point_winner': v['point_winner'],
               'n_frames': len(idx), 'tail_gap_s': round((idx[-1] - idx[-2]) / fps, 2) if len(idx) > 1 else None,
               'correct_F': sum(r[m] == r['gold_finish'] for m in MODELS[:3]), 'correct_H': sum(r[m] == r['gold_finish'] for m in MODELS[3:]),
               'preds': ' | '.join(r[m] for m in MODELS)}
        row['correct_all6'] = row['correct_F'] + row['correct_H']
        row['phase_correct_all6'] = sum(grp(r[m]) == r['gold_phase'] for m in MODELS)
        # 사람 검수 마지막 타구·종료 이벤트와 variable16 프레임 관계
        h = ls.get(cid)
        if h:
            lsf = int(h['last_shot_frame']) if h['last_shot_frame'] else None
            eef = int(h['end_event_frame(착지·네트·위너 통과)']) if h['end_event_frame(착지·네트·위너 통과)'] else None
            row['human_certainty'] = h['certainty(확실/불확실/판단불가)']
            if lsf: row['last_shot_nearest_frame_gap'] = min(abs(i - lsf) for i in idx)
            if eef:
                row['end_event_nearest_frame_gap'] = min(abs(i - eef) for i in idx)
                row['end_event_to_window_end_s'] = round((e - eef) / fps, 2)
                row['frames_after_end_event'] = sum(i >= eef for i in idx)
            if lsf and eef:
                row['frames_between_last_shot_and_end_event'] = sum(lsf < i < eef for i in idx)
                row['last_shot_to_end_event_s'] = round((eef - lsf) / fps, 2)
        feats.append(row)
    cols = sorted({k for f in feats for k in f}, key=lambda k: list(feats[0]).index(k) if k in feats[0] else 99)
    with open(HERE / 'results/per_point_features.csv', 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(feats)

    # 3. 클래스별: 항상 틀림 / 항상 맞음 / 길이·타구 수 구간별 정답률
    per_cls = {}
    for c in SIX:
        fs = [f for f in feats if f['gold'] == c]
        bins = defaultdict(lambda: [0, 0])
        for f in fs: b = bins[dur_bin(f['dur_s'])]; b[0] += f['correct_all6']; b[1] += 6
        sc = defaultdict(lambda: [0, 0])
        for f in fs: b = sc[f['shot_count']]; b[0] += f['correct_all6']; b[1] += 6
        per_cls[c] = {'never_correct(0/6)': [f['clip_id'] for f in fs if f['correct_all6'] == 0],
                      'mostly_correct(≥5/6)': [f['clip_id'] for f in fs if f['correct_all6'] >= 5],
                      'by_duration': {k: f'{v[0]}/{v[1]}' for k, v in sorted(bins.items())},
                      'by_shot_count': {str(k): f'{v[0]}/{v[1]}' for k, v in sorted(sc.items(), key=lambda kv: (kv[0] is None, kv[0] or 0))},
                      'points': [{k: f[k] for k in ('clip_id', 'dur_s', 'shot_count', 'last_shot', 'correct_F', 'correct_H', 'phase_correct_all6', 'preds')} for f in fs]}
    res['per_class'] = per_cls

    # 4. 핵심 혼동 쌍
    pair = Counter((r['gold_finish'], r[m]) for r in pp for m in MODELS if r[m] != r['gold_finish'])
    res['top_confusions_all6'] = [{'gold': g, 'pred': p, 'count': n} for (g, p), n in pair.most_common(12)]
    # 같은 그룹 안 혼동 vs 그룹 간 혼동
    res['error_split_all6'] = {'within_group': sum(n for (g, p), n in pair.items() if grp(g) == grp(p)),
                               'cross_group': sum(n for (g, p), n in pair.items() if grp(g) != grp(p)), 'total_predictions': len(pp) * 6}

    # 5. 득점 선수 정보로 풀 수 있는 혼동인지: 정답 득점자 = 마지막 타구자? (위너=마지막 타구자 득점, 아웃·네트=상대 득점)
    res['rally_end_rule'] = '위너: 마지막 타구자 득점 / 아웃·네트 실수: 마지막 타구자 실점 (라벨에서 확인)'
    chk = Counter()
    for f in feats:
        if f['gold'] in RALLY and f['last_hitter']:
            chk[(f['gold'], 'winner=last_hitter' if f['point_winner'] == f['last_hitter'] else 'winner≠last_hitter')] += 1
    res['rally_end_rule_check'] = {f'{a}/{b}': n for (a, b), n in chk.items()}

    # 6. 검수 라벨이 있는 포인트(24, S2 15)에서 프레임 관계 요약
    lsf = [f for f in feats if 'end_event_to_window_end_s' in f or 'last_shot_nearest_frame_gap' in f]
    res['lastshot_subset_S2'] = [{k: f.get(k) for k in ('clip_id', 'gold', 'human_certainty', 'last_shot_nearest_frame_gap', 'end_event_nearest_frame_gap',
                                                        'frames_between_last_shot_and_end_event', 'last_shot_to_end_event_s', 'end_event_to_window_end_s',
                                                        'frames_after_end_event', 'tail_gap_s', 'correct_all6')} for f in lsf]
    (HERE / 'results/error_patterns.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: res[k] for k in ('by_class', 'top_confusions_all6', 'error_split_all6', 'rally_end_rule_check')}, ensure_ascii=False, indent=1))
    for c in SIX: print(c, {k: per_cls[c][k] for k in ('never_correct(0/6)', 'mostly_correct(≥5/6)', 'by_duration', 'by_shot_count')})
    for x in res['lastshot_subset_S2']: print(x)


if __name__ == '__main__':
    (HERE / 'results').mkdir(parents=True, exist_ok=True); main()
