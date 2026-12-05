"""G0 분석(CPU). 조건별·모델별: 예측 변화율(정상 대비), 정답 대비 성능, swap 에서 donor 추종률. 득점자·마지막 타구 따로.
정상 예측 = 저장된 val-B 예측(valB/results/eval)에서 같은 204클립. 재현 확인: g0/normal 20클립 재추론 결과와 문자열 비교.
CI: 경기 군집 bootstrap(B=4000, seed 0) 95%. 해석 제한: 검은 화면은 분포 밖 입력, 변화율 ≠ 영상 이해 능력.
--dry-run: black·swap 예측 대신 정상 예측을 넣어 코드 경로만 점검(변화율 0 이어야 함), 출력은 --out 폴더."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
A = Path(__file__).resolve().parents[1]; G0 = A / 'g0'; EV = A / 'valB/results/eval'
DRY = '--dry-run' in sys.argv; OUT = Path(sys.argv[sys.argv.index('--out') + 1]) if '--out' in sys.argv else G0 / 'results'; OUT.mkdir(parents=True, exist_ok=True)
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
sel = json.loads((G0 / 'selection.json').read_text()); ids = sel['subset']; donor = sel['donor']
fn = lambda s: s.replace('/', '-')
norm = {s: {r['id']: r for r in rd(EV / f'tvl_val__{fn(s)}.jsonl')} for s in sel['systems']}
cond = {}
for c in ('black', 'swap'):
    cond[c] = {s: (norm[s] if DRY else {r['id']: r for r in rd(G0 / c / f'results/eval/tvl_val__{fn(s)}.jsonl')}) for s in sel['systems']}
    for s in sel['systems']: assert set(ids) <= set(cond[c][s]), (c, s)
repro = {}
if not DRY:
    for s in sel['systems']:
        rr = {r['id']: r for r in rd(G0 / 'normal' / f'results/eval/tvl_val__{fn(s)}.jsonl')}
        repro[sel['labels'][s]] = f"{sum(rr[i]['output'] == norm[s][i]['output'] for i in rr)}/{len(rr)}"
gold = {i: norm[sel['systems'][0]][i]['gold'] for i in ids}; mid = {i: norm[sel['systems'][0]][i]['match_id'] for i in ids}
allgold = {i: r['gold'] for i, r in norm[sel['systems'][0]].items()}
ms = sorted(set(mid.values())); cm = np.array([ms.index(mid[i]) for i in ids])
draws = np.random.default_rng(0).integers(0, len(ms), size=(4000, len(ms))); W = np.stack([np.bincount(d, minlength=len(ms)) for d in draws]).astype(float)[:, cm]
ci = lambda v: [round(float(x), 3) for x in np.quantile((W @ v) / W.sum(1), [0.025, 0.975])]
pv = lambda R, i, f: (R[i]['pred'] or {}).get(f)
role = lambda g, w: None if w is None else ('서버 득점' if w == g['server'] else '리시버 득점')


def mf1(gs, ps, cls):
    out = []
    for c in cls:
        tp = sum(g == c and p == c for g, p in zip(gs, ps)); fp = sum(g != c and p == c for g, p in zip(gs, ps)); fn_ = sum(g == c and p != c for g, p in zip(gs, ps))
        out.append(2 * tp / (2 * tp + fp + fn_) if 2 * tp + fp + fn_ else 0.0)
    return round(sum(out) / len(cls), 3)


res = {}
for s in sel['systems']:
    lab = sel['labels'][s]; res[lab] = {}
    for c, R in [('normal', norm[s]), ('black', cond['black'][s]), ('swap', cond['swap'][s])]:
        e = {}
        for f, cls in [('point_winner', None), ('last_shot', ('서브', '포핸드', '백핸드'))]:
            ch = np.array([pv(R, i, f) != pv(norm[s], i, f) for i in ids], float)
            e[f] = {'change_rate': round(ch.mean(), 3), 'change_ci95': ci(ch), 'acc': round(float(np.mean([pv(R, i, f) == gold[i][f] for i in ids])), 3),
                    'pred_dist': dict(Counter(str(pv(R, i, f)) for i in ids))}
            if f == 'point_winner':
                e[f]['role_macro_f1'] = mf1([role(gold[i], gold[i]['point_winner']) for i in ids], [role(gold[i], pv(R, i, f)) for i in ids], ('서버 득점', '리시버 득점'))
                e[f]['pred_server_win_rate'] = round(float(np.mean([role(gold[i], pv(R, i, f)) == '서버 득점' for i in ids])), 3)
            else:
                e[f]['macro_f1'] = mf1([gold[i][f] for i in ids], [pv(R, i, f) for i in ids], cls)
            if c == 'swap':   # donor 추종: 같은 모델의 donor 정상 예측 / donor 정답과 일치
                fol = np.array([pv(R, i, f) == pv(norm[s], donor[i], f) for i in ids], float)
                e[f]['follows_donor_pred'] = round(fol.mean(), 3); e[f]['follows_donor_pred_ci95'] = ci(fol)
                e[f]['matches_donor_gold'] = round(float(np.mean([pv(R, i, f) == allgold[donor[i]][f] for i in ids])), 3)
                # 기준: 영상을 완전히 무시해도(원래 정상 예측 그대로) donor 정상 예측과 우연히 같은 비율 — 예측이 한 클래스에 몰리면 높다
                base = np.array([pv(norm[s], i, f) == pv(norm[s], donor[i], f) for i in ids], float)
                e[f]['follow_baseline_if_ignored'] = round(base.mean(), 3); e[f]['follow_minus_baseline'] = round(float(fol.mean() - base.mean()), 3)
                e[f]['follow_minus_baseline_ci95'] = ci(fol - base)
        res[lab][c] = e
f3 = lambda x: f'{x:.3f}'
L = [f"# G0 영상 의존성 시험 결과{' [DRY-RUN — 코드 점검용, 결과 아님]' if DRY else ''} (val-B 204클립, 경기당 12)", '',
     '- 탐색적 진단. 공식 선정과 무관. test-B 미사용. 검은 화면은 학습 분포 밖 입력이다. 예측 변화율만으로 영상 이해 능력을 단정하지 않는다.',
     f"- 정상 예측 재현(20클립 재추론, 출력 문자열 일치): {repro or '(dry-run)'}", '',
     '| 모델 | 조건 | 득점자 변화율 [CI] | 득점자 MF1(역할) | 예측 서버득점률 | 마지막 타구 변화율 [CI] | 마지막 타구 MF1 | swap: donor 예측 추종 득점자 / 마지막 타구 |', '|---|---|---|---|---|---|---|---|']
for lab, d in res.items():
    for c, e in d.items():
        w, l = e['point_winner'], e['last_shot']
        L.append(f"| {lab} | {c} | {f3(w['change_rate'])} {w['change_ci95']} | {f3(w['role_macro_f1'])} | {f3(w['pred_server_win_rate'])} | {f3(l['change_rate'])} {l['change_ci95']} | {f3(l['macro_f1'])} | "
                 + (f"{f3(w['follows_donor_pred'])} (무시 기준 {f3(w['follow_baseline_if_ignored'])}, 차 {w['follow_minus_baseline']:+.3f} {w['follow_minus_baseline_ci95']}) / "
                    f"{f3(l['follows_donor_pred'])} (무시 기준 {f3(l['follow_baseline_if_ignored'])}, 차 {l['follow_minus_baseline']:+.3f} {l['follow_minus_baseline_ci95']})" if c == 'swap' else '—') + ' |')
L += ['', '- swap donor 는 정답 득점자 위치·마지막 타구가 모두 원래 클립과 다르다. 영상을 따르면 변화율·donor 추종률이 높아지고, 무시하면 정상 예측과 같다.',
      '- donor 추종률은 같은 모델이 donor 클립 정상 영상에서 낸 예측과의 일치율이다(정답 일치가 아님).']
(OUT / 'G0_REPORT.md').write_text('\n'.join(L) + '\n'); (OUT / 'g0_analysis.json').write_text(json.dumps({'dry_run': DRY, 'repro': repro, 'results': res}, ensure_ascii=False, indent=1))
print('\n'.join(L))
