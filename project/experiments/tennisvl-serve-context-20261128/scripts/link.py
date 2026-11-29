"""서브 순서 맥락(이전 클립) 연결 규칙 — 학습 경기(164)에서만 설계, 검증 18경기(340 포함)에는 그대로 적용. 공식 테스트·AF 미사용. CPU, 읽기 전용.
연결 근거(현재 클립 k 와 직전 turn k−1):
  same_match·consecutive_turn(주석 turn 순서), same_score(sets·games·points 동일), same_server, prev_is_first_serve_fault(1구·first serve·winner 아님),
  gap_s = (k 시작 프레임 − k−1 끝 프레임)/fps  (클립 이름의 원본 프레임 번호)
규칙 결정(학습 경기에서): G = '주석상 두 번째 서브로 시작하고 앞 클립이 같은 점수 첫 서브 폴트인 쌍'의 gap 99백분위.
  context = 'second_serve(강)'  : 위 근거 모두 + gap ≤ G + 점수가 반복 가능한 상태(듀스 40-40, AD)가 아님
            'second_serve(중)'  : 위 근거 모두 + (gap > G 또는 듀스/AD 상태)
            'first_serve'       : 직전 turn 이 있고 첫 서브 폴트가 아님(=앞 포인트가 끝났거나 다른 상태)
            'unknown'           : 직전 turn 없음(경기 첫 클립)
참값(평가용): 현재 클립 rally[0].type 주석(first serve / second serve) — 영상에서 독립 확인한 값이 아님."""
import json, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent; R1 = EXP / 'tennisvl-qlora-20261128'; INT = EXP / 'tennisvl-integration-20261127'
sp = json.loads((R1 / 'data/split.json').read_text()); TR, VA = set(sp['train_matches']), set(sp['val_matches'])
bym = defaultdict(dict)
for l in open(INT / 'meta/rallies_train.jsonl'):
    r = json.loads(l)
    if r['match_id'] in TR | VA: bym[r['match_id']][r['turn']] = r
FPS = {}
for name in ('frame_manifest.json',):
    for c, m in json.loads((R1 / 'data' / name).read_text())['clips'].items(): FPS[c] = m['source_fps']
def fr(c): return tuple(map(int, re.findall(r'_(\d+)_(\d+)$', c)[0]))
def feats(d, t):
    r = d[t]; c = Path(r['video']).stem; m = r['meta']; pv = d.get(t - 1)
    f = {'clip_id': c, 'turn': t, 'serve_type': m['rally'][0]['type'], 'n_shots': len(m['rally']), 'last_outcome': m['rally'][-1]['shot_outcome'],
         'score': json.dumps({k: m['score_state'].get(k) for k in ('sets', 'games_in_current_set', 'points_in_current_game')}, sort_keys=True), 'server': m['score_state']['server']}
    pts = set(m['score_state']['points_in_current_game'].values()); f['repeatable_state'] = pts == {'40'} or 'AD' in pts
    if not pv: f.update(has_prev=False); return f
    pm = pv['meta']; pc = Path(pv['video']).stem; fps = FPS.get(c, 25.0)
    f.update(has_prev=True, prev_clip=pc, same_score=json.dumps({k: pm['score_state'].get(k) for k in ('sets', 'games_in_current_set', 'points_in_current_game')}, sort_keys=True) == f['score'],
             same_server=pm['score_state']['server'] == f['server'],
             prev_is_first_serve_fault=len(pm['rally']) == 1 and pm['rally'][0]['type'] == 'first serve' and pm['rally'][0]['shot_outcome'] != 'winner',
             gap_s=round((fr(c)[0] - fr(pc)[1]) / fps, 2))
    return f
def all_feats(matches):
    out = []
    for mid in sorted(matches):
        d = bym[mid]
        for t in sorted(d): out.append({**feats(d, t), 'match_id': mid})
    return out
def classify(f, G):
    if not f['has_prev']: return 'unknown'
    link = f['same_score'] and f['same_server'] and f['prev_is_first_serve_fault']
    if not link: return 'first_serve'
    return 'second_serve(강)' if f['gap_s'] <= G and not f['repeatable_state'] else 'second_serve(중)'
if __name__ == '__main__':
    trf = all_feats(TR)
    pos = [f['gap_s'] for f in trf if f['has_prev'] and f['serve_type'] == 'second serve' and f['same_score'] and f['same_server'] and f['prev_is_first_serve_fault']]
    G = float(np.quantile(pos, 0.99))
    res = {'G_gap_s(학습 99백분위)': round(G, 2), 'train_gap_quantiles(연결 쌍)': {q: round(float(np.quantile(pos, q)), 2) for q in (0.5, 0.9, 0.99)}}
    allgap = [f['gap_s'] for f in trf if f['has_prev'] and not f['prev_is_first_serve_fault']]
    res['train_gap_quantiles(그 밖의 연속 클립)'] = {q: round(float(np.quantile(allgap, q)), 2) for q in (0.05, 0.5, 0.9)}
    def evaluate(F):
        tab = Counter((classify(f, G), f['serve_type']) for f in F)
        ss = [f for f in F if f['serve_type'] == 'second serve']; fs = [f for f in F if f['serve_type'] == 'first serve']
        pred2 = lambda f: classify(f, G).startswith('second')
        return {'n_clips': len(F), 'table(context, annotated serve type)': {f'{a} | {b}': v for (a, b), v in sorted(tab.items())},
                'second_serve_recall(주석 두 번째 서브 중 맥락으로 복원)': f'{sum(pred2(f) for f in ss)}/{len(ss)}',
                'second_serve_strong_recall': f"{sum(classify(f, G) == 'second_serve(강)' for f in ss)}/{len(ss)}",
                'precision(맥락 두 번째 → 주석 두 번째)': f'{sum(pred2(f) for f in ss)}/{sum(pred2(f) for f in F)}',
                'precision_strong': f"{sum(classify(f, G) == 'second_serve(강)' for f in ss)}/{sum(classify(f, G) == 'second_serve(강)' for f in F)}",
                'first_serve_specificity(주석 첫 서브 중 first_serve 판정)': f"{sum(classify(f, G) == 'first_serve' for f in fs)}/{len(fs)}"}
    res['train'] = evaluate(trf)
    # 1구 클립 사전확률(학습 경기 전체 포인트 기준, 첫 서브 폴트 클립 포함)
    one = [f for f in trf if f['n_shots'] == 1]
    res['train_1shot_by_context'] = {k: dict(Counter(('fault' if f['last_outcome'] != 'winner' else 'winner') for f in one if classify(f, G).startswith(k))) for k in ('first_serve', 'second_serve', 'unknown')}
    vaf = all_feats(VA); res['val_matches_all_clips(평가만)'] = evaluate(vaf)
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results/link_rule.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    (ROOT / 'results/val_match_features.jsonl').write_text(''.join(json.dumps({**f, 'context': classify(f, G)}, ensure_ascii=False) + '\n' for f in vaf))
    print(json.dumps(res, ensure_ascii=False, indent=1))
