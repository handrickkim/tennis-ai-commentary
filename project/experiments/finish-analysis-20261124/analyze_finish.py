"""v3 종료 방식 실패 분석 (읽기 전용, GPU·학습 없음).
입력: mm-retrain-prep-20261124 의 view, frame manifest, 고정된 예측 파일(해시 확인 후 사용).
출력: results/finish_analysis.json — 개발용 분석이며 일반화 평가가 아님.
"""
import json, hashlib, statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREP = ROOT.parent / 'mm-retrain-prep-20261124'
RUN = PREP / 'runs/variable16'
SERVE_END = {'서브 에이스', '서비스 위너', '더블폴트'}
RALLY_END = {'위너', '아웃', '네트 실수'}
grp = lambda f: None if f is None else ('serve' if f in SERVE_END else 'rally' if f in RALLY_END else 'other')

rows = {r['clip_id']: r for r in map(json.loads, open(PREP / 'data/mm_events_v3_view.jsonl', encoding='utf-8'))}
man = json.load(open(PREP / 'results/frame_manifest_variable16.json'))['clips']
frozen = json.load(open(RUN / 'results/video_only_frozen.json'))
for p, h in frozen['sha256'].items():
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == h, f'prediction file changed: {p}'

def dur(r):
    a, e = r['window']; return (e - a) / r['source_fps']

preds = defaultdict(dict)   # system -> clip -> pred
for p in frozen['sha256']:
    for l in open(p, encoding='utf-8'):
        x = json.loads(l); preds[x['system']][x['clip_id']] = x['pred'] or {}

def q(v):
    v = sorted(v); return None if not v else {'n': len(v), 'min': round(v[0], 2), 'median': round(st.median(v), 2), 'max': round(v[-1], 2)}

out = {'note': '개발용 분석. M01–M04와 ZA 80은 모두 이전 개발·검수에 쓰인 데이터라 일반화 평가 아님.'}

# 1) 데이터 124개: 서브 종료 vs 랠리 종료
by_sess = defaultdict(Counter)
for r in rows.values():
    by_sess[r['session_id']][r['finish_type']] += 1
tot = Counter(r['finish_type'] for r in rows.values())
out['data'] = {
    'finish_total': dict(tot),
    'group_total': dict(Counter(grp(r['finish_type']) for r in rows.values())),
    'group_by_session': {s: dict(Counter(grp(f) for f in c.elements())) for s, c in by_sess.items()},
    'duration_by_group': {g: q([dur(r) for r in rows.values() if grp(r['finish_type']) == g]) for g in ('serve', 'rally')},
    'duration_by_finish': {f: q([dur(r) for r in rows.values() if r['finish_type'] == f]) for f in tot},
    'frames_by_group': {g: dict(Counter(len(man[c]['frames']) for c, r in rows.items() if grp(r['finish_type']) == g)) for g in ('serve', 'rally')},
    'shot_count_by_finish': {f: q([r['shot_count'] for r in rows.values() if r['finish_type'] == f and r['shot_count'] is not None and r.get('shot_count_trainable', True)]) for f in tot},
}

# 길이 하나로 서브/랠리를 가르는 기준선(개발용, 임계값은 데이터 전체에서 고른 낙관치)
best = None
for t in sorted({round(dur(r), 1) for r in rows.values()}):
    acc = sum((dur(r) <= t) == (grp(r['finish_type']) == 'serve') for r in rows.values())
    if best is None or acc > best[1]: best = (t, acc)
out['data']['duration_only_serve_rule_optimistic'] = {'threshold_s': best[0], 'correct': best[1], 'n': len(rows),
                                                      'majority_rally': sum(grp(r['finish_type']) == 'rally' for r in rows.values())}

# 2) 시스템별 서브/랠리 그룹 혼동, 모순
sysout = {}
for s, P in preds.items():
    cm = Counter(); contra = Counter(); fp_rally = []
    for c, p in P.items():
        r = rows[c]; g, pg = grp(r['finish_type']), grp(p.get('finish_type'))
        cm[f'{g}→{pg}'] += 1
        pf, ps, pw = p.get('finish_type'), p.get('server'), p.get('point_winner')
        # 출력 내부 모순 (라벨 사용 안 함)
        if pf in ('서브 에이스', '서비스 위너') and ps and pw and pw != ps: contra['self: ace/SW인데 득점=리시버'] += 1
        if pf == '더블폴트' and ps and pw and pw == ps: contra['self: DF인데 득점=서버'] += 1
        # 실제 타구 이벤트와 모순 (사람 라벨 대비, 분석 전용)
        sc = r['shot_count'] if r.get('shot_count_trainable', True) else None
        if pg == 'serve' and sc is not None and sc >= 3: contra['gold: 서브종료 예측인데 실제 타구 ≥3'] += 1
        if pf in ('서브 에이스', '서비스 위너') and r['finish_type'] == '더블폴트': contra['gold: 에이스/SW 예측인데 실제 DF'] += 1
        if pg == 'serve' and g == 'rally':
            fp_rally.append({'clip': c, 'gold': r['finish_type'], 'pred': pf, 'dur_s': round(dur(r), 2),
                             'frames': len(man[c]['frames']), 'shot_count': sc})
    n = len(P)
    sysout[s] = {'n': n, 'group_confusion': dict(cm), 'contradictions': dict(contra),
                 'rally_pred_as_serve': {'n': len(fp_rally),
                                         'dur': q([x['dur_s'] for x in fp_rally]),
                                         'frames': dict(Counter(x['frames'] for x in fp_rally)),
                                         'shot_count': q([x['shot_count'] for x in fp_rally if x['shot_count'] is not None]),
                                         'by_gold': dict(Counter(x['gold'] for x in fp_rally))},
                 'rally_pred_as_rally_dur': q([dur(rows[c]) for c, p in P.items() if grp(rows[c]['finish_type']) == 'rally' and grp(p.get('finish_type')) == 'rally'])}
    if s == 'lora':
        sysout[s]['rally_pred_as_serve_list'] = sorted(fp_rally, key=lambda x: x['dur_s'])
out['systems'] = sysout

# 3) 마지막 타구 구간 프레임 간격 (variable16 끝 H초 안의 프레임 수·간격)
tail = []
for c, r in rows.items():
    a0 = r['window'][0]
    ts = [(f['source_index'] - a0) / r['source_fps'] for f in man[c]['frames']]; T = dur(r)
    H = min(2.5, T / 4) if T > 5 else T
    t_in = [t for t in ts if t >= T - H]
    gaps = [b - a for a, b in zip(t_in, t_in[1:])]
    tail.append((grp(r['finish_type']), len(t_in), max(gaps) if gaps else None))
out['tail_window'] = {g: {'frames_in_tail': dict(Counter(k for gg, k, _ in tail if gg == g)),
                          'max_gap_s': q([m for gg, _, m in tail if gg == g and m is not None])} for g in ('serve', 'rally')}

(ROOT / 'results').mkdir(exist_ok=True)
(ROOT / 'results/finish_analysis.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
print(json.dumps({k: v for k, v in out.items() if k != 'systems'}, ensure_ascii=False, indent=1))
for s, v in sysout.items():
    print('##', s, json.dumps({k: v[k] for k in v if k != 'rally_pred_as_serve_list'}, ensure_ascii=False))
