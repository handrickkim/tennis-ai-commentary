"""AF 122 최종 평가 실행기 — 고정된 v3(freeze_za_final_v3.json)만 사용. AF 템플릿·좌표·설정·정답 미사용.

  check   : 입력 준비 확인만(평가 ID 122, 구간, 영상 해시·해상도, v3 서브 예측 투표 수, 고정 해시 일치). 영상 판독·판정 없음
  predict : AF 세트 영상 3개를 sbz3.scan 으로 판독 → sbz.decide_point(엄격·완화·중간 변화) → sbz3.tb_guard → sbz.parity_check
            → results_af/af_predictions_v3.json (+ .sha256). 정답 미사용. 이미 있으면 거부(1회)
  score   : 예측 해시 확인 후 고정 라벨 CSV(labels_af-20261126-052014.csv)와 비교 → results_af/
서브 선수 화면 위치 = eval-20261126/runs 의 v3 5개 실행(M01–M04, zverev_alcaraz_match_01; 모두 AF 미학습) 자유 생성 server 다수결(≥3/5), 없으면 판단불가.
  (AF 예비 실험과 같은 보조 입력. 모델 출력이며 정답 아님)
다음 화면 = 같은 세트 다음 평가 대상·제외 포인트를 포함한 다음 포인트 시작(구간 파일 기준). 세트 영상 마지막 포인트는 다음 화면 없음.
"""
from __future__ import annotations
import csv, hashlib, json, sys, tempfile
from collections import Counter
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent; EXP = HERE.parent; AF = EXP / 'af-independent-eval-20261125'
for p in ('multimodal-events-20261122-v2', 'finetune-20261121-d9de859ba5', 'multimodal-smoke-20261122-1160ee81'):
    sys.path.insert(0, str(EXP / p))
sys.path.insert(0, str(EXP.parent / 'semiauto-commentary')); sys.path.insert(0, str(HERE))
import sbz, sbz3  # noqa: E402
from train_events import parse  # noqa: E402
from af_label_store import AFLabelStore  # noqa: E402

FREEZE_AF = AF / 'labels/freeze-20261126-052014.json'
FREEZE_V3 = HERE / 'freeze_za_final_v3.json'
OUT = HERE / 'results_af'
V3_RUNS = ['v3_match_session_M01', 'v3_match_session_M02', 'v3_match_session_M03', 'v3_match_session_M04', 'v3_zverev_alcaraz_match_01']


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify_frozen():
    fz = json.loads(FREEZE_V3.read_text()); bad = [f for f, h in fz['files'].items() if sha(HERE / f) != h]
    if bad: raise SystemExit(f'고정 해시 불일치: {bad}')
    return fz


def load_points():
    fr = json.loads(FREEZE_AF.read_text())
    with tempfile.TemporaryDirectory() as t:   # 라벨 CSV 미사용(없는 경로)
        st = AFLabelStore(AF, labels_path=Path(t) / 'none.csv', state_dir=Path(t), segments_path=AF / fr['segments_af_json']['path'], points_file=AF / fr['base_points']['path'])
        P = {p: dict(st.points[p]) for p in st.order}
    return fr, P


def server_votes():
    V = {}
    for name in V3_RUNS:
        for l in (AF / f'eval-20261126/runs/{name}.jsonl').read_text().splitlines():
            x = json.loads(l); _, p = parse(x['free']); V.setdefault(x['point_id'], []).append((p or {}).get('server'))
    return V


def side_of(votes):
    c = Counter(v for v in votes if v in sbz.OPP).most_common(1)
    return c[0][0] if c and c[0][1] >= 3 else None


def check():
    fz = verify_frozen(); fr, P = load_points(); ids = fr['eval_point_ids']; vm = json.loads((AF / 'results/videos_manifest.json').read_text())
    rep = {'frozen_v3_hashes_ok': True, 'n_eval_ids': len(ids), 'ids_with_segment': sum(i in P for i in ids),
           'segments_sha_ok': sha(AF / fr['segments_af_json']['path']) == fr['segments_af_json']['sha256'], 'videos': {}}
    for s, v in fr['videos'].items():
        cap = cv2.VideoCapture(vm[s]['path'])
        rep['videos'][s] = {'exists': Path(vm[s]['path']).exists(), 'size_ok': Path(vm[s]['path']).stat().st_size == v['size'],
                            'w': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 'h': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    V = server_votes(); rep['v3_runs'] = V3_RUNS
    rep['ids_with_5_votes'] = sum(len(V.get(i, [])) == 5 for i in ids); rep['ids_with_majority_server'] = sum(side_of(V.get(i, [])) is not None for i in ids)
    rep['per_set'] = dict(Counter(P[i]['set_key'] for i in ids if i in P))
    rep['outputs_absent'] = not (OUT / 'af_predictions_v3.json').exists()
    print(json.dumps(rep, ensure_ascii=False, indent=1)); return rep


def predict():
    fz = verify_frozen(); out = OUT / 'af_predictions_v3.json'
    if out.exists(): raise FileExistsError(out)
    fr, P = load_points(); ids = fr['eval_point_ids']; vm = json.loads((AF / 'results/videos_manifest.json').read_text())
    T = sbz3.load_templates(); V = server_votes(); OUT.mkdir(exist_ok=True); RS = {}
    for s in ('S1', 'S2', 'S3'):
        z = sbz3.scan(vm[s]['path']); np.savez_compressed(OUT / f'scan_AF_{s}.npz', **z); RS[s] = sbz.runs(sbz3.timeline(z, T))
    recs = []
    for pid in ids:
        p = P[pid]; s = p['set_key']; a, e = p['start_seconds'], p['end_seconds']
        nx = [q['start_seconds'] for q in P.values() if q['set_key'] == s and q['start_seconds'] > a + 0.01]; nxt = min(nx) if nx else None
        side = side_of(V.get(pid, []))
        r = sbz.decide_point(RS[s], a, e, nxt if nxt is not None else e + 6.0, side)
        if nxt is None: r['next'] = None
        r = sbz3.tb_guard(r, RS[s], a)
        recs.append({'point_id': pid, 'set': s, 'start': a, 'end': e, 'next_start': nxt, 'v3_server_votes': V.get(pid, []), **r})
    for s in ('S1', 'S2', 'S3'):
        sbz.parity_check([r for r in recs if r['set'] == s])
    out.write_text(json.dumps({'freeze_v3_sha256': sha(FREEZE_V3), 'points': recs}, ensure_ascii=False, indent=1, default=list) + '\n')
    (OUT / 'af_predictions_v3.sha256').write_text(sha(out) + '\n'); print('saved', len(recs), sha(out))


def score():
    out = OUT / 'af_predictions_v3.json'
    assert sha(out) == (OUT / 'af_predictions_v3.sha256').read_text().strip(), '예측 파일 변경됨'
    fr = json.loads(FREEZE_AF.read_text()); lab = AF / fr['labels_csv']['path']; assert sha(lab) == fr['labels_csv']['sha256'], '라벨 해시 불일치'
    G = {r['point_id']: r for r in csv.DictReader(open(lab, encoding='utf-8-sig'))}; recs = json.loads(out.read_text())['points']
    rows = []
    for r in recs:
        g = G[r['point_id']]; row = {'point_id': r['point_id'], 'set': r['set'], 'gold_server': g['server'], 'gold_winner': g['point_winner'],
                                     'server_side_auto': r['server_side_auto'], 'serve_row': r['serve_row'], 'parity_ok': r.get('parity_ok'), 'tb_guard': r.get('tb_guard')}
        for k in ('before', 'after', 'next'): row[k] = r[k] and r[k]['state']
        for m in ('strict', 'relaxed'):
            p = r[m]['pred_winner_side']; row[f'{m}_pred'] = p or '판단불가'; row[f'{m}_reason'] = r[m]['undecided_reason'] or r[m]['detail']
            row[f'{m}_ok'] = '' if not p else int(p == g['point_winner'])
        rows.append(row)
    with open(OUT / 'af_vs_labels_v3.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    summ = {'n': len(rows), 'server_wins_rule': sum(x['gold_server'] == x['gold_winner'] for x in rows)}
    for m in ('strict', 'relaxed'):
        dec = [x for x in rows if x[f'{m}_pred'] != '판단불가']
        summ[m] = {'decided(coverage)': len(dec), 'correct': sum(x[f'{m}_ok'] == 1 for x in dec), 'wrong': [x['point_id'] for x in dec if x[f'{m}_ok'] == 0],
                   'undecided_reasons': dict(Counter(x[f'{m}_reason'] for x in rows if x[f'{m}_pred'] == '판단불가'))}
    (OUT / 'af_summary_v3.json').write_text(json.dumps(summ, ensure_ascii=False, indent=1) + '\n'); print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    {'check': check, 'predict': predict, 'score': score}[sys.argv[1]]()
