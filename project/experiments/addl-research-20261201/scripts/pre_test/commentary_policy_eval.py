"""해설 정책 평가(고정, CPU, 읽기만): 기존 v2(P0) ↔ 타구 수 생략(P1). test-B 개봉 전 정의·평가 방법을 고정하기 위한 스크립트.
usage: commentary_policy_eval.py <evaluate 형식 예측 jsonl> <out.json>     (기존 출력 있으면 거부)
- P0: bridge_v2 배포 설정 그대로(포/백 last_shot = uncertain). P1: P0 입력에서 rally_count 만 None(나머지 동일). bridge_v2.py 수정 없음.
- 판정: compare_models.judge 와 같은 정의(critical = 서버·득점자 틀림, major = 타구 수 차 ≥2, minor = 타구 수 차 1 또는 국면 틀림). 'none' 만 정답.
- 지표(4개, 고정): 해설 사실 정확도 = 'none' 클립 / 전체(보류 = 오답), 치명 오류율 = critical / 전체, 정보 제공률 = 말한 사실 수(서버·득점자·타구 수·국면) / (4 × 전체),
  해설 제공률 = 보류 아닌 클립 / 전체. CI: 경기 군집 paired bootstrap(B=4000, seed 0) 95%, P1−P0 차이.
- 타구 수 정답(gold.shot_count)이 없는 데이터(예: AF)는 거부한다 → 타구 수 생략 효과를 그런 데이터로 검증했다고 주장하지 않는다.
- P1 의 정확도 향상은 말하는 정보를 줄인 효과다. 모델 인식 성능 개선으로 해석하지 않는다."""
import json, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
X = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(X / 'tennisvl-commentary-bridge-v2-20261128')); import bridge_v2 as V2  # noqa: E402
BR = V2.BR; NAMES = [BR.name_of(x, {}) for x in ('위쪽', '아래쪽')]
src, out = Path(sys.argv[1]), Path(sys.argv[2])
if out.exists(): raise SystemExit(f'{out} 이미 있음 — 덮어쓰지 않음')
R = [json.loads(l) for l in open(src) if l.strip()]; ids = [r['id'] for r in R]
assert len(set(ids)) == len(ids)
for r in R:
    if not isinstance((r.get('gold') or {}).get('shot_count'), int): raise SystemExit(f"타구 수 정답 없음({r['id']}) — 이 정책 비교에 쓸 수 없는 데이터")
pos = lambda nm: next((q for q in ('위쪽', '아래쪽') if BR.name_of(q, {}) == nm), None)


def judge(cl, g):
    sv = None if not cl['server'] else pos(cl['server']) == g['server']; wn = None if not cl['winner'] else pos(cl['winner']) == g['point_winner']
    if cl['count']:
        n, plus = cl['count']; cd = 0 if (plus and g['shot_count'] >= 12) else abs(n - g['shot_count'])
    else: cd = None
    ph = None if not cl['phase'] else cl['phase'] == g['end_phase']
    sev = 'critical' if sv is False or wn is False else 'major' if (cd or 0) >= 2 else 'minor' if cd == 1 or ph is False else 'none'
    return sev, sum(x is not None for x in (sv, wn, cd, ph))


def run(drop_count):
    v = {'prov': [], 'ok': [], 'crit': [], 'stated': [], 'sev': []}
    for r in R:
        q = r.get('pred') or {}
        inp = {'server': q.get('server'), 'point_winner': q.get('point_winner'), 'rally_count': None if drop_count else q.get('shot_count'), 'last_shot': q.get('last_shot'),
               'serve_or_rally': q.get('end_phase'), 'players': {}}
        if q.get('last_shot') in ('포핸드', '백핸드'): inp['uncertain'] = ['last_shot']
        o = V2.bridge_v2(inp, seed_key=r['id'])
        if o['route'] == 'hold': sev, st, pv = 'hold', 0, 0
        else: (sev, st), pv = judge(V2.read_claims(o['text'], NAMES), r['gold']), 1
        v['prov'].append(pv); v['ok'].append(sev == 'none'); v['crit'].append(sev == 'critical'); v['stated'].append(st); v['sev'].append(sev)
    return {k: (x if k == 'sev' else np.array(x, float)) for k, x in v.items()}


mid = [r['match_id'] for r in R]; ms = sorted(set(mid)); cm = np.array([ms.index(m) for m in mid])
dr = np.random.default_rng(0).integers(0, len(ms), size=(4000, len(ms)))
W = np.vstack([np.ones(len(R))[None], np.stack([np.bincount(d, minlength=len(ms)) for d in dr]).astype(float)[:, cm]])
MET = lambda v: {'해설 사실 정확도': (W @ v['ok']) / W.sum(1), '치명 오류율': (W @ v['crit']) / W.sum(1), '정보 제공률': (W @ v['stated']) / (4 * W.sum(1)), '해설 제공률': (W @ v['prov']) / W.sum(1)}
V = {'P0 기존 v2': run(False), 'P1 타구 수 생략': run(True)}; M = {k: MET(v) for k, v in V.items()}
res = {'source': str(src), 'n': len(R), 'n_matches': len(ms), 'note': 'P1 향상은 정보 축소 효과이며 모델 인식 성능 개선이 아님.',
       'point': {k: {kk: round(float(x[0]), 4) for kk, x in m.items()} for k, m in M.items()},
       'severity': {k: {s: v['sev'].count(s) for s in ('none', 'minor', 'major', 'critical', 'hold')} for k, v in V.items()},
       'diff_P1_minus_P0': {kk: {'diff': round(float(M['P1 타구 수 생략'][kk][0] - M['P0 기존 v2'][kk][0]), 4),
                                 'ci95': [round(float(x), 4) for x in np.quantile((M['P1 타구 수 생략'][kk] - M['P0 기존 v2'][kk])[1:], [0.025, 0.975])]} for kk in M['P0 기존 v2']}}
out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False, indent=1))
