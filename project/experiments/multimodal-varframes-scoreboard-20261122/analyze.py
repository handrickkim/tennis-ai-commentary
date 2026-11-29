"""[탐색 실험] 채점·비교 (정답은 여기서만 사용). 출력: results/summary.json

조건
 A  기존 8프레임 + core3 fold QLoRA
 B  가변 프레임(규칙 12/16/24) + 같은 어댑터
 C  점수판 변화만으로 득점 선수. 점수판 득점 줄 → 화면 위치 변환에는 서브 표시 줄 + A 의 서브 선수 예측을 사용
    (서브 선수 정보 없이는 점수판 줄과 화면 위쪽/아래쪽을 대응시킬 수 없음). 보류 시 득점 선수 '판단 없음'
 C*  [진단용, 배포 불가] C 와 같지만 화면 대응에 정답 서브 위치를 사용 — 점수판 판독 자체의 정확도 확인용
 D  B 의 서브·종료 방식 + 점수판 득점(화면 대응은 B 의 서브 예측). 점수판 보류 시 B 의 득점 예측 사용
고정 프레임 수(8/12/16/24 전체 적용) 결과도 함께 낸다.
"""
from __future__ import annotations
import json, math, statistics
from collections import Counter

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import scoreboard as sb

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
DATASET = PROJECT / 'datasets/gold-mm-events-v2-20261122-014536-d6e349f4/tennis_mm_events_v2.jsonl'
CORE3 = PROJECT / 'experiments/multimodal-core3-20261122/folds'
K = ('server', 'point_winner', 'finish_type')


def sign_test(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def score(pred, gold):
    m = {k: pred.get(k) == gold[k] for k in K}
    m['all3'] = all(m[k] for k in K)
    return m


def agg(ms):
    return {'n': len(ms), **{k: sum(m[k] for m in ms) for k in K + ('all3',)}}


def main():
    gold = {r['clip_id']: {'server': r['server_position'], 'point_winner': r['point_winner'], 'finish_type': r['finish_type']}
            for r in map(json.loads, DATASET.read_text().splitlines()) if r['data_source'] == 'original_18'}
    preds = [json.loads(l) for l in (ROOT / 'results/model_predictions.jsonl').read_text().splitlines()]
    sbr = json.loads((ROOT / 'results/scoreboard_reads.json').read_text())['clips']
    by = {(p['clip_id'], p['frames']): p for p in preds}
    clips = sorted(gold)
    # 재현성: A(8프레임) == core3 저장 예측
    core3 = {}
    for f in CORE3.iterdir():
        for l in (f / 'predictions.jsonl').read_text().splitlines():
            r = json.loads(l)
            if r['system'] == 'lora':
                core3[r['clip_id']] = r['output']
    repro = {c: by[(c, 8)]['output'] == core3[c] for c in clips}

    res = {'note': '기존 평가 영상 18개로 개선 방법을 탐색한 실험. 최종 일반화 성능은 새 경기 영상으로 별도 검증 필요.',
           'a_reproduces_core3_outputs': f'{sum(repro.values())}/{len(repro)}', 'fixed_frames': {}, 'gpu_time': {}}
    for n in (8, 12, 16, 24):
        ps = [by[(c, n)] for c in clips]
        res['fixed_frames'][n] = {**agg([score(p['pred'], gold[p['clip_id']]) for p in ps]),
                                  'json_valid': sum(p['json_valid_strict'] for p in ps),
                                  'predicted_finish': dict(Counter(str(p['pred']['finish_type']) for p in ps))}
        res['gpu_time'][n] = {'video_tokens': sorted({p['video_tokens'] for p in ps}), 'mean_seconds': round(statistics.mean(p['seconds'] for p in ps), 2),
                              'max_seconds': max(p['seconds'] for p in ps), 'max_peak_allocated_gib': max(p['peak_allocated_gib'] for p in ps),
                              'max_peak_reserved_gib': max(p['peak_reserved_gib'] for p in ps)}

    A = {c: by[(c, 8)]['pred'] for c in clips}
    B = {c: by[(c, by[(c, 8)]['rule_count'])]['pred'] for c in clips}
    sb_stats = Counter(); C, Cstar, D, per = {}, {}, {}, []
    for c in clips:
        s = sbr[c]; dec = s['decision']
        cw, cst = sb.winner_side(dec, s['serving_row'], A[c].get('server'))
        ow, _ = sb.winner_side(dec, s['serving_row'], gold[c]['server'])
        dw, dst = sb.winner_side(dec, s['serving_row'], B[c].get('server'))
        sb_stats[cst if dec['status'] == 'decided' else dec['status']] += 1
        C[c] = cw; Cstar[c] = ow
        D[c] = {'server': B[c].get('server'), 'finish_type': B[c].get('finish_type'), 'point_winner': dw if dw else B[c].get('point_winner'),
                'winner_source': 'scoreboard' if dw else 'model_fallback'}
        per.append({'clip_id': c, 'gold': gold[c], 'A': A[c], 'B': B[c], 'B_frames': by[(c, 8)]['rule_count'],
                    'scoreboard': {'before': s['early']['consensus']['state'], 'after': s['late']['consensus']['state'],
                                   'start_agree': s['early']['consensus']['agree'], 'end_agree': s['late']['consensus']['agree'],
                                   'serving_row': s['serving_row'], 'status': dec['status'], 'reason': dec['reason'],
                                   'winner_row': dec['winner_row'], 'C_winner': cw, 'C_status': cst, 'Cstar_winner': ow},
                    'D': D[c]})
    win = lambda m: {'decided': sum(v is not None for v in m.values()),
                     'correct': sum(m[c] == gold[c]['point_winner'] for c in clips if m[c] is not None),
                     'correct_over_18': sum(m[c] == gold[c]['point_winner'] for c in clips)}
    res['scoreboard'] = {
        'start_read_ok': sum(sbr[c]['early']['consensus']['state'] is not None for c in clips),
        'end_read_ok': sum(sbr[c]['late']['consensus']['state'] is not None for c in clips),
        'serve_marker_ok': sum(sbr[c]['serving_row'] is not None for c in clips),
        'decision_status': dict(Counter(sbr[c]['decision']['status'] for c in clips)),
        'final_status_C': dict(sb_stats), 'C_winner': win(C), 'Cstar_winner_diagnostic': win(Cstar)}
    res['conditions'] = {
        'A_8frames': agg([score(A[c], gold[c]) for c in clips]),
        'B_variable': agg([score(B[c], gold[c]) for c in clips]),
        'C_scoreboard_winner_only': {'point_winner_correct': win(C)['correct_over_18'], 'decided': win(C)['decided'],
                                     'correct_when_decided': win(C)['correct']},
        'D_variable_plus_scoreboard': agg([score(D[c], gold[c]) for c in clips]),
        'D_winner_from_scoreboard': sum(D[c]['winner_source'] == 'scoreboard' for c in clips)}
    res['paired_vs_A'] = {}
    for name, X in (('B', B), ('D', D)):
        res['paired_vs_A'][name] = {}
        for k in K + ('all3',):
            sa = {c: score(A[c], gold[c])[k] for c in clips}; sx = {c: score(X[c], gold[c])[k] for c in clips}
            imp = [c for c in clips if sx[c] and not sa[c]]; wor = [c for c in clips if sa[c] and not sx[c]]
            res['paired_vs_A'][name][k] = {'improved': imp, 'worsened': wor, 'sign_test_p': round(sign_test(len(imp), len(wor)), 4)}
    res['per_clip'] = per
    (ROOT / 'results/summary.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=list) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'per_clip'}, ensure_ascii=False, indent=1, default=list))


if __name__ == '__main__':
    main()
