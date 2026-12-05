"""규모 실험 클래스·안정성 분석(저장 결과만, GPU 없음). 입력: results/scale/<set>/summary.json(aggregate_scale.py 결과).
붕괴 = 백핸드 예측 < 정답의 5%(부록 A5). 과다 예측 = 백핸드 예측 > 정답의 150%(12-02 결과 확인 전 추가, 분석 전용·선정 기준 아님).
출력: results/scale/<set>/class_analysis.{md,csv} — 체크포인트별 표, epoch 변화(e1→e2), seed 변동(|s42−s43|)."""
import csv, json, pathlib, re, sys
R = pathlib.Path(__file__).resolve().parents[1]; SET = sys.argv[1] if len(sys.argv) > 1 else 'valB'
m = json.load(open(R / f'results/scale/{SET}/summary.json'))['metrics_raw']
K = ['winner_acc', 'winner_macro_f1', 'receiver_R', 'pred_server_win_rate', 'last_shot_macro_f1', 'bh_P', 'bh_R', 'bh_F1', 'bh_pred', 'bh_gold', 'bh_ratio',
     'fh_P', 'fh_R', 'fh_F1', 'fh_pred', 'all_5_fields', 'commentary_facts']
def row(k, x):
    bh, fh = x['last_shot_PRF']['백핸드'], x['last_shot_PRF']['포핸드']; pd, gd = x['last_shot_pred_dist'], x['last_shot_gold_dist']
    r = dict(model=k, winner_acc=x['winner_acc'], winner_macro_f1=x['winner_macro_f1'], receiver_R=x['receiver_win_PRF'][1], pred_server_win_rate=x['pred_server_win_rate'],
             last_shot_macro_f1=x['last_shot_macro_f1'], bh_P=bh[0], bh_R=bh[1], bh_F1=bh[2], bh_pred=pd.get('백핸드', 0), bh_gold=gd.get('백핸드', 0),
             fh_P=fh[0], fh_R=fh[1], fh_F1=fh[2], fh_pred=pd.get('포핸드', 0), all_5_fields=x['all_5_fields'], commentary_facts=x['commentary_v2']['all_stated_facts_correct'])
    r['bh_ratio'] = round(r['bh_pred'] / r['bh_gold'], 3) if r['bh_gold'] else None
    r['flag'] = '붕괴' if r['bh_pred'] < 0.05 * r['bh_gold'] else ('과다' if r['bh_pred'] > 1.5 * r['bh_gold'] else '-'); return r
rows = [row(k, x) for k, x in m.items()]; by = {r['model']: r for r in rows}
sp = lambda k: re.match(r'([A-Z])_s(\d+)_(.+)', k).groups()
f = lambda v: '-' if v is None else (f'{v:.3f}' if isinstance(v, float) else str(v))
md = [f'# 규모 실험 클래스·안정성 분석 — {SET} (저장 결과, 자동 생성)', '', '붕괴 = 백핸드 예측 < 정답 5%, 과다 = > 150%(분석 전용). @step은 분석 전용(선정 후보 아님).', '',
      '## 체크포인트별', '', '| 모델 | 판정 | ' + ' | '.join(K) + ' |', '|' + '---|' * (len(K) + 2)]
md += [f"| {r['model']} | {r['flag']} | " + ' | '.join(f(r[c]) for c in K) + ' |' for r in rows]
D = ['winner_macro_f1', 'winner_acc', 'receiver_R', 'last_shot_macro_f1', 'bh_F1', 'all_5_fields', 'commentary_facts']
md += ['', '## epoch 변화 (e2 − e1)', '', '| 실험·seed | ' + ' | '.join(D) + ' | 백핸드 예측 e1→e2 |', '|' + '---|' * (len(D) + 2)]
for k in rows:
    e, s, c = sp(k['model'])
    if c == 'e1' and f'{e}_s{s}_e2' in by:
        a, b = k, by[f'{e}_s{s}_e2']; md.append(f'| {e} s{s} | ' + ' | '.join(f'{b[c2] - a[c2]:+.3f}' for c2 in D) + f" | {a['bh_pred']}→{b['bh_pred']} |")
md += ['', '## seed 변동 |s42 − s43| (같은 체크포인트)', '', '| 실험·체크포인트 | ' + ' | '.join(D) + ' |', '|' + '---|' * (len(D) + 1)]
for k in rows:
    e, s, c = sp(k['model'])
    if s == '42' and f'{e}_s43_{c}' in by:
        b = by[f'{e}_s43_{c}']; md.append(f'| {e} {c} | ' + ' | '.join(f'{abs(k[c2] - b[c2]):.3f}' for c2 in D) + ' |')
out = R / f'results/scale/{SET}'; (out / 'class_analysis.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
with open(out / 'class_analysis.csv', 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, ['model', 'flag'] + K); w.writeheader(); w.writerows(rows)
print('\n'.join(md))
