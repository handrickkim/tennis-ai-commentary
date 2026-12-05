"""A(s42=r1, s43=aprime_s43) val-B 지표 표 — 저장된 결과만 읽음(GPU 추론 없음).
입력: results/scale/valB/summary.json(compare_models 지표), valB eval summary(시간), results/aprime_analysis/epoch_metrics_val340.csv(기존 val340)."""
import csv, json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]
m = json.load(open(R / 'results/scale/valB/summary.json'))['metrics_raw']
ev = json.load(open(R / 'valB/results/eval/tvl_val__summary__r1-epoch1_r1-epoch2_aprime_s43-epoch1_aprime_s43-epoch2.json'))['meta']
cols = ['winner_acc', 'winner_macro_f1', 'server_P', 'server_R', 'server_F1', 'receiver_P', 'receiver_R', 'receiver_F1', 'pred_server_win_rate',
        'server_acc', 'shot_exact', 'last_shot_acc', 'end_phase_acc', 'forehand_R', 'forehand_F1', 'backhand_R', 'backhand_F1', 'pred_backhand_n',
        'all_5_fields', 'commentary_all_facts', 'parse_failure_rate']
rows = []
for k in ['A_s42_e1', 'A_s42_e2', 'A_s43_e1', 'A_s43_e2']:
    x = m[k]; s, r = x['server_win_PRF'], x['receiver_win_PRF']; fh, bh = x['last_shot_PRF']['포핸드'], x['last_shot_PRF']['백핸드']
    rows.append(dict(set='valB', model=k, n=x['n'], winner_acc=x['winner_acc'], winner_macro_f1=x['winner_macro_f1'], server_P=s[0], server_R=s[1], server_F1=s[2],
        receiver_P=r[0], receiver_R=r[1], receiver_F1=r[2], pred_server_win_rate=x['pred_server_win_rate'], server_acc=x['server_acc'], shot_exact=x['shot_exact'],
        last_shot_acc=x['last_shot_acc'], end_phase_acc=x['end_phase_acc'], forehand_R=fh[1], forehand_F1=fh[2], backhand_R=bh[1], backhand_F1=bh[2],
        pred_backhand_n=x['last_shot_pred_dist'].get('백핸드', 0), all_5_fields=x['all_5_fields'],
        commentary_all_facts=x['commentary_v2']['all_stated_facts_correct'], parse_failure_rate=x['parse_failure_rate']))
g = m['A_s42_e1']['gold_server_win_rate']; f1s = 2 * g / (1 + g)
rows.append(dict(set='valB', model='항상 서버 득점', n=680, winner_acc=round(g, 4), winner_macro_f1=round(f1s / 2, 4), server_P=round(g, 4), server_R=1.0, server_F1=round(f1s, 4),
                 receiver_P=0.0, receiver_R=0.0, receiver_F1=0.0, pred_server_win_rate=1.0))
name = {'r1e1': 'A_s42_e1', 'r1e2': 'A_s42_e2', 'ap_e1': 'A_s43_e1', 'ap_e2': 'A_s43_e2'}
for c in csv.DictReader(open(R / 'results/aprime_analysis/epoch_metrics_val340.csv', encoding='utf-8-sig')):
    if c['system'] not in name: continue
    rows.append(dict(set='val340(기존)', model=name[c['system']], n=340, winner_acc=c['winner_acc'], winner_macro_f1=c['winner_macro_f1'], server_R=c['server_win_recall'],
        receiver_P=c['receiver_win_P'], receiver_R=c['receiver_win_recall'], receiver_F1=c['receiver_win_F1'], pred_server_win_rate=c['pred_server_win_rate'],
        server_acc=c['server_acc'], shot_exact=c['shot_exact'], last_shot_acc=c['last_shot_acc'], end_phase_acc=c['end_phase_acc'], forehand_F1=c['forehand_F1'],
        backhand_R=c['backhand_recall'], backhand_F1=c['backhand_F1'], pred_backhand_n=c['pred_backhand_n'], all_5_fields=c['all_5_fields'],
        commentary_all_facts=c['commentary_all_facts'], parse_failure_rate=c['parse_failure_rate']))
out = R / 'results/scale/valB'
with open(out / 'A_valB_report.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, ['set', 'model', 'n'] + cols); w.writeheader(); w.writerows(rows)
fmt = lambda v: '-' if v in (None, '') else (f'{float(v):.3f}' if isinstance(v, (float, str)) and str(v).replace('.', '').isdigit() and '.' in str(v) else str(v))
md = ['# A 모델 val-B 지표(저장 결과 집계, GPU 재추론 없음)', '',
      f"추론 시간: 4체크포인트×680 = 2,720클립 {ev['seconds']:.0f}s → 평균 {ev['seconds']/2720:.2f}s/클립(모델 로딩 포함), 최대 GPU 예약 {ev['peak_reserved_gib']} GiB. 체크포인트별 시간은 저장되지 않음.", '',
      '| 셋 | 모델 | ' + ' | '.join(cols) + ' |', '|' + '---|' * (len(cols) + 2)]
md += ['| ' + r['set'] + ' | ' + r['model'] + ' | ' + ' | '.join(fmt(r.get(c)) for c in cols) + ' |' for r in rows]
(out / 'A_valB_report.md').write_text('\n'.join(md) + '\n', encoding='utf-8'); print('\n'.join(md))
