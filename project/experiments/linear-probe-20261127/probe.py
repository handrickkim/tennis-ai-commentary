"""Linear Probe (CPU, torch) — scikit-learn·scipy 미설치(설치 금지 조건)로 같은 모형을 직접 구현. 설정은 실행 전 고정, ZA 2세트로 조정하지 않음.

모형: 표준화(학습 74 의 평균·표준편차) + 다항 로지스틱 회귀(L2, 편향 비정규화), class_weight='balanced'(학습 빈도 역수), LBFGS 전체 배치 300 회
정규화 계수 λ ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1, 10}: 학습 74 안 층화 5-fold(시드 0) 평균 Macro-F1 최대(동률이면 큰 λ) → 74 전체로 다시 학습 → ZA 2세트 50 1회 평가
목표(각각 따로): role(서버 득점/리시버 득점), finish6(6종), phase(서브 종료/랠리 종료)
입력: all_mean · tail_mean · last(features.npz) / 길이 기준선 = log(구간 길이 초) 1차원 / 다수 클래스 기준선 / 기존 F42·F43·F44 저장 예측
중계 양식 기준선(학습 내부 교차검증만): 출처·경기장 원핫 → 학습 데이터에서 양식이 라벨을 얼마나 설명하는지(ZA 2세트는 양식 하나라 평가 불가)
"""
from __future__ import annotations
import hashlib, json, math, sys
from collections import Counter
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent; EXP = HERE.parent
VIEW = EXP / 'hier-finish-20261125/data/view_za_split.jsonl'
F_PRED = {42: EXP / 'za-adapt-20261125/runs/B/folds/za_set2_eval/predictions.jsonl', 43: EXP / 'hier-finish-20261125/runs/F43/folds/za_set2_eval/predictions.jsonl',
          44: EXP / 'hier-finish-20261125/runs/F44/folds/za_set2_eval/predictions.jsonl'}
FIN = ['위너', '아웃', '네트 실수', '서브 에이스', '서비스 위너', '더블폴트']; SE = {'서브 에이스', '서비스 위너', '더블폴트'}
LAMS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
TOR = {1, 2, 8, 9, 10, 11, 15, 16, 17, 18, 21, 22, 23, 24, 28}; WAS = {3, 4, 5, 6, 7, 13, 14, 19, 20}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def domain(cid):
    if cid.startswith('ZA_'): return 'torino_za'
    if cid.startswith('ADD_'): n = int(cid[4:]); return 'torino_add' if n in TOR else ('washington' if n in WAS else 'usopen')
    return {'M01': 'vienna', 'M02': 'ao', 'M03': 'beijing', 'M04': 'ao'}[cid[:3]]


def labels(v):
    return {'role': 'server_won' if v['point_winner'] == v['server_position'] else 'receiver_won', 'finish6': v['finish_type'],
            'phase': 'serve_end' if v['finish_type'] in SE else 'rally_end'}


def fit(X, y, classes, lam):
    torch.manual_seed(0)
    Xt = torch.tensor(X, dtype=torch.float64); yi = torch.tensor([classes.index(c) for c in y])
    cnt = Counter(y); w = torch.tensor([len(y) / (len(classes) * cnt[c]) if cnt[c] else 0.0 for c in classes], dtype=torch.float64)
    W = torch.zeros(X.shape[1], len(classes), dtype=torch.float64, requires_grad=True); b = torch.zeros(len(classes), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=300, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(Xt @ W + b, yi, weight=w) + 0.5 * lam * (W ** 2).sum(); loss.backward(); return loss
    opt.step(closure)
    return W.detach(), b.detach()


def predict(model, X, classes):
    W, b = model; return [classes[i] for i in (torch.tensor(X, dtype=torch.float64) @ W + b).argmax(1).tolist()]


def macro_f1(g, p, labels_):
    fs = []
    for c in labels_:
        tp = sum(a == c and q == c for a, q in zip(g, p)); fp = sum(a != c and q == c for a, q in zip(g, p)); fn = sum(a == c and q != c for a, q in zip(g, p))
        if tp + fp + fn: fs.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(fs) / len(fs)


def stratified_folds(y, k=5, seed=0):
    rng = np.random.RandomState(seed); folds = [[] for _ in range(k)]
    for c in sorted(set(y)):
        idx = [i for i, t in enumerate(y) if t == c]; rng.shuffle(idx)
        for j, i in enumerate(idx): folds[j % k].append(i)
    return folds


def standardize(Xtr, Xte):
    m = Xtr.mean(0); s = Xtr.std(0); s[s < 1e-6] = 1.0; return (Xtr - m) / s, (Xte - m) / s


def select_and_fit(Xtr, ytr, classes):
    folds = stratified_folds(ytr); cv = {}
    for lam in LAMS:
        sc = []
        for f in folds:
            tr = [i for i in range(len(ytr)) if i not in set(f)]
            a, bte = standardize(Xtr[tr], Xtr[f]); m = fit(a, [ytr[i] for i in tr], classes, lam)
            sc.append(macro_f1([ytr[i] for i in f], predict(m, bte, classes), classes))
        cv[lam] = float(np.mean(sc))
    best = max(LAMS, key=lambda l: (round(cv[l], 6), l))
    return best, cv


def evaluate(g, p, classes):
    return {'acc': round(sum(a == b for a, b in zip(g, p)) / len(g), 4), 'macro_f1': round(macro_f1(g, p, classes), 4),
            'recall': {c: (sum(a == c and b == c for a, b in zip(g, p)), sum(a == c for a in g)) for c in classes if any(a == c for a in g)},
            'pred_dist': dict(Counter(p)), 'confusion': {c: dict(Counter(b for a, b in zip(g, p) if a == c)) for c in classes if any(a == c for a in g)}}


def main():
    V = [json.loads(l) for l in VIEW.read_text().splitlines() if l.strip()]; Vd = {v['clip_id']: v for v in V}
    Z = np.load(HERE / 'features.npz'); ids = list(Z['ids'])
    tr = [i for i, c in enumerate(ids) if Vd[c]['session_id'] != 'za_set2_eval']; te = [i for i, c in enumerate(ids) if Vd[c]['session_id'] == 'za_set2_eval']
    assert len(tr) == 74 and len(te) == 50
    L = {c: labels(Vd[c]) for c in ids}; dur = np.array([[math.log((Vd[c]['window'][1] - Vd[c]['window'][0]) / Vd[c]['source_fps'])] for c in ids])
    doms = sorted({domain(c) for c in ids}); D = np.array([[float(domain(c) == d) for d in doms] for c in ids])
    CLS = {'role': ['server_won', 'receiver_won'], 'finish6': FIN, 'phase': ['serve_end', 'rally_end']}
    res = {'settings': __doc__, 'features_sha256': sha(HERE / 'features.npz'), 'train_class_counts': {t: dict(Counter(L[ids[i]][t] for i in tr)) for t in CLS},
           'test_class_counts': {t: dict(Counter(L[ids[i]][t] for i in te)) for t in CLS}, 'results': {}}
    preds = {}
    for t, classes in CLS.items():
        ytr = [L[ids[i]][t] for i in tr]; yte = [L[ids[i]][t] for i in te]; R = {}
        maj = Counter(ytr).most_common(1)[0][0]; R['majority(' + maj + ')'] = evaluate(yte, [maj] * len(yte), classes)
        for name, X in (('length_only', dur), ('probe_all_mean', Z['all_mean']), ('probe_tail_mean', Z['tail_mean']), ('probe_last', Z['last'])):
            lam, cv = select_and_fit(X[tr], ytr, classes); a, b = standardize(X[tr], X[te]); m = fit(a, ytr, classes, lam); p = predict(m, b, classes)
            R[name] = {**evaluate(yte, p, classes), 'lambda': lam, 'train_cv_macro_f1': {str(k): round(v, 4) for k, v in cv.items()}}
            preds[(t, name)] = dict(zip([ids[i] for i in te], p))
        lam, cv = select_and_fit(D[tr], ytr, classes); R['domain_only_train_cv'] = {'lambda': lam, 'train_cv_macro_f1_best': round(cv[lam], 4)}
        for s, fp in F_PRED.items():
            P = {json.loads(l)['clip_id']: json.loads(l)['pred'] for l in fp.read_text().splitlines() if json.loads(l)['system'] == 'lora'}
            conv = lambda p: {'role': 'server_won' if p.get('point_winner') is not None and p.get('point_winner') == p.get('server') else 'receiver_won',
                              'finish6': p.get('finish_type'), 'phase': 'serve_end' if p.get('finish_type') in SE else 'rally_end'}[t]
            R[f'F{s}'] = evaluate(yte, [conv(P[ids[i]]) for i in te], classes)
        res['results'][t] = R
    # 참고: F 서버 예측 + Probe(tail_mean) 득점 역할·종료 방식 → 위치 기준 득점 선수·3항목
    ref = {}
    for s, fp in F_PRED.items():
        P = {json.loads(l)['clip_id']: json.loads(l)['pred'] for l in fp.read_text().splitlines() if json.loads(l)['system'] == 'lora'}
        for name in ('probe_all_mean', 'probe_tail_mean', 'probe_last'):
            ok_w = ok3 = 0
            for i in te:
                c = ids[i]; v = Vd[c]; srv = P[c].get('server'); opp = {'위쪽': '아래쪽', '아래쪽': '위쪽'}.get(srv)
                w = srv if preds[('role', name)][c] == 'server_won' else opp
                ok_w += w == v['point_winner']; ok3 += srv == v['server_position'] and w == v['point_winner'] and preds[('finish6', name)][c] == v['finish_type']
            ref[f'F{s}_server+{name}'] = {'winner_position_acc': ok_w / 50, 'all3': ok3 / 50}
        ref[f'F{s}_own'] = {'winner_position_acc': sum(P[ids[i]].get('point_winner') == Vd[ids[i]]['point_winner'] for i in te) / 50,
                            'all3': sum(P[ids[i]].get('server') == Vd[ids[i]]['server_position'] and P[ids[i]].get('point_winner') == Vd[ids[i]]['point_winner'] and P[ids[i]].get('finish_type') == Vd[ids[i]]['finish_type'] for i in te) / 50}
    res['combined_reference'] = ref
    res['domain_label_table_train'] = {d: {t: dict(Counter(L[ids[i]][t] for i in tr if domain(ids[i]) == d)) for t in ('finish6', 'role')} for d in doms}
    (HERE / 'results').mkdir(exist_ok=True); (HERE / 'results/probe_results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n')
    for t in CLS:
        print('==', t)
        for k, v in res['results'][t].items():
            print(f"  {k:28s}", {kk: v[kk] for kk in ('acc', 'macro_f1', 'lambda') if kk in v} if 'acc' in v else v)


if __name__ == '__main__':
    main()
