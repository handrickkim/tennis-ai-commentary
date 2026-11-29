"""v3(sbz3 판독 + templates_v3, 판정 규칙은 sbz.py 그대로). ZA 개발 평가. predict: 정답 미사용 → results/za_predictions_v3.json(해시 고정)  /  score: 그 뒤 ZA 기존 라벨과 비교
ZA 포인트 = fullmatch-zverev-alcaraz points_final 의 confirmed 80개(구간 [window), 다음 화면 = 같은 세트 다음 후보 시작)
자동 서브 위치 = mm-retrain-prep v3 'zverev_alcaraz_match_01' fold(ZA 미학습) 저장 예측의 server
선정 20개 = (세트, 시작) 순서에서 위치 round(k·79/19), k=0..19 — 정답·예측 미참조. 전체 80개도 함께 보고
"""
from __future__ import annotations
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np, cv2

HERE = Path(__file__).resolve().parent; EXP = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(EXP / 'multimodal-events-20261122-v2')); sys.path.insert(0, str(EXP / 'finetune-20261121-d9de859ba5')); sys.path.insert(0, str(EXP / 'multimodal-smoke-20261122-1160ee81'))
import sbz, sbz3  # noqa: E402
from train_events import parse  # noqa: E402

FM = EXP / 'fullmatch-zverev-alcaraz-20261123/results'
VID = {'set_01': '1SET', 'set_02': '2SET'}
V3 = EXP / 'mm-retrain-prep-20261124/runs/variable16/folds/zverev_alcaraz_match_01/predictions.jsonl'
LABELS = EXP / 'za-adapt-20261125/data/view_za_split.jsonl'


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def predict():
    out = HERE / 'results/za_predictions_v3.json'
    if out.exists(): raise FileExistsError(out)
    pts = json.loads((FM / 'points_final.json').read_text())['points']
    allc = json.loads((FM / 'points.json').read_text())['points']
    conf = sorted([p for p in pts if p['status'] == 'confirmed'], key=lambda p: (p['set_id'], p['window'][0]))
    v3 = {}
    for l in V3.read_text().splitlines():
        x = json.loads(l)
        if x['system'] == 'lora':
            _, p = parse(x['output']); v3[x['clip_id']] = (p or {}).get('server')
    T = sbz3.load_templates(); RS = {}; recs = []
    for s, v in VID.items():
        RS[s] = sbz.runs(sbz3.timeline(np.load(HERE / f'scan_v3/ZA_{v}.npz'), T))
    for p in conf:
        fps = p['source_fps']; a, e = p['window'][0] / fps, p['window'][1] / fps
        nx = [c['window'][0] / fps for c in allc if c['set_id'] == p['set_id'] and c['window'][0] > p['window'][0]]
        nxt = min(nx) if nx else None
        side = v3.get(p['point_id']) if v3.get(p['point_id']) in sbz.OPP else None
        r = sbz.decide_point(RS[p['set_id']], a, e, nxt if nxt is not None else e + 6.0, side)
        r = sbz3.tb_guard(r, RS[p['set_id']], a)
        if nxt is None: r['next'] = None
        recs.append({'point_id': p['point_id'], 'set': p['set_id'], 'start': round(a, 3), 'end': round(e, 3), 'next_start': None if nxt is None else round(nxt, 3), **r})
    for s in VID:
        sbz.parity_check([r for r in recs if r['set'] == s])
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({'code_sha256': {f: sha(HERE / f) for f in ('sbz.py', 'sbz3.py', 'za_eval3.py', 'templates_v3.npz', 'templates_v3.json')}, 'points': recs}, ensure_ascii=False, indent=1, default=list) + '\n')
    (HERE / 'results/za_predictions_v3.sha256').write_text(sha(out) + '\n')
    sheets(recs)
    print('saved', len(recs), sha(out))


def sheets(recs):
    (HERE / 'sheets_v3').mkdir(exist_ok=True)
    for s, v in VID.items():
        want = {}
        for r in recs:
            if r['set'] == s:
                for k in ('before', 'after', 'next'):
                    if r[k]: want[(r['point_id'], k)] = (r[k]['t'][0] + r[k]['t'][1]) / 2
        cap = cv2.VideoCapture(f'{_WS}/tennis-commentary/full-match-videos/zverev-alcaraz/즈베알카{v}.mp4'); tg = sorted(want.items(), key=lambda x: x[1]); got = {}; j = 0
        while j < len(tg) and cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            while j < len(tg) and t >= tg[j][1] - 1e-3:
                ok, f = cap.retrieve(); h, w = f.shape[:2]
                got[tg[j][0]] = (cv2.resize(f[int(.83 * h):int(.98 * h), int(.03 * w):int(.36 * w)], None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC), t); j += 1
        for r in recs:
            if r['set'] != s: continue
            tiles = []
            for k in ('before', 'after', 'next'):
                if (r['point_id'], k) in got:
                    c, t = got[(r['point_id'], k)]; c = c.copy(); cv2.putText(c, f'{k} t={t:.2f}s', (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                else:
                    c = np.zeros_like(next(iter(got.values()))[0]); cv2.putText(c, f'{k}: no stable read', (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                tiles.append(c)
            bar = np.full((30, tiles[0].shape[1], 3), 30, np.uint8)
            cv2.putText(bar, f"{r['point_id']} {r['start']:.2f}-{r['end']:.2f}s", (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imwrite(str(HERE / 'sheets_v3' / f"{r['point_id']}.png"), np.concatenate([bar] + tiles, 0))


def score():
    out = HERE / 'results/za_predictions_v3.json'
    assert sha(out) == (HERE / 'results/za_predictions_v3.sha256').read_text().strip(), '예측 파일 변경됨'
    recs = json.loads(out.read_text())['points']
    G = {json.loads(l)['clip_id']: json.loads(l) for l in LABELS.read_text().splitlines() if l.strip()}
    sel_pos = [round(k * (len(recs) - 1) / 19) for k in range(20)]; sel = {recs[i]['point_id'] for i in sel_pos}
    rows = []
    for r in recs:
        g = G.get(r['point_id'])
        row = {'point_id': r['point_id'], 'selected20': int(r['point_id'] in sel), 'before': r['before'] and r['before']['state'], 'before_t': r['before'] and r['before']['t'],
               'after': r['after'] and r['after']['state'], 'after_t': r['after'] and r['after']['t'], 'next': r['next'] and r['next']['state'], 'next_t': r['next'] and r['next']['t'],
               'serve_row': r['serve_row'], 'server_side_auto': r['server_side_auto'], 'parity_ok': r.get('parity_ok'),
               'gold_server': g and g['server_position'], 'gold_winner': g and g['point_winner']}
        for m in ('strict', 'relaxed'):
            p = r[m]['pred_winner_side']; row[f'{m}_pred'] = p or '판단불가'; row[f'{m}_reason'] = r[m]['undecided_reason'] or r[m]['detail']
            row[f'{m}_ok'] = '' if not p or not g else int(p == g['point_winner'])
        rows.append(row)
    with open(HERE / 'results/za_vs_labels_v3.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    summ = {}
    for name, rr in (('selected20', [x for x in rows if x['selected20']]), ('all80', rows)):
        d = {'n': len(rr), 'labelled': sum(x['gold_winner'] is not None for x in rr),
             'scoreboard_detected': sum(bool(x['before'] and (x['after'] or x['next'])) for x in rr),
             'serve_marker': sum(x['serve_row'] is not None for x in rr), 'auto_server_side_correct': sum(x['server_side_auto'] == x['gold_server'] for x in rr)}
        for m in ('strict', 'relaxed'):
            dec = [x for x in rr if x[f'{m}_pred'] != '판단불가']
            d[m] = {'decided': len(dec), 'correct': sum(x[f'{m}_ok'] == 1 for x in dec), 'wrong': [x['point_id'] for x in dec if x[f'{m}_ok'] == 0],
                    'undecided_reasons': dict(__import__('collections').Counter(x[f'{m}_reason'] for x in rr if x[f'{m}_pred'] == '판단불가'))}
        d['server_wins_rule'] = sum(x['gold_server'] == x['gold_winner'] for x in rr)
        summ[name] = d
    (HERE / 'results/za_summary_v3.json').write_text(json.dumps(summ, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    predict() if sys.argv[1] == 'predict' else score()
