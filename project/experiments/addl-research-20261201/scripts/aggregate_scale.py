"""A/B/C/D 규모 실험 결과 자동 집계·그래프(CPU, 읽기만 + results/scale/<set>/ 에만 씀).

usage: aggregate_scale.py --set valB        # 신규 val-B(680) 결과 — 모델 선정용 세트
       aggregate_scale.py --set val340      # 기존 validation-340 결과(기능 확인·과거 비교용). 두 세트는 절대 섞지 않는다.
재실행하면 새로 저장된 평가 결과로 표·그림을 다시 만든다(이전 출력은 덮어씀: results/scale/<set>/ 만).

- 지표 계산은 기존 compare_models.py 를 그대로 호출한다(득점자 Acc·Macro-F1·서버/리시버 P·R·F1·예측 비율, 서버·종료 국면·타구 수 정확/±1,
  마지막 타구 Acc·Macro-F1·클래스별 P·R·F1·예측 분포·혼동, 5항목 전체, 파싱 실패, v2 해설 사실 전체 일치, 기준 대비 McNemar·경기 bootstrap).
- 여기서는 등록 목록의 학습 정보(데이터 수·seed·epoch·optimizer step·학습 시간·최대 GPU 메모리·epoch 손실)와 평가 정보(평가 수·추론 시간)를 붙이고,
  실행 상태(완료 / 평가 대기 / 미실행)를 표시한다. 없는 결과는 만들지 않는다.
- 백핸드 붕괴 = 백핸드 예측 수 < 정답 백핸드 수의 5% (PLAN_REVISED 부록 A5).
"""
import argparse, csv, json, subprocess, sys
from pathlib import Path
A = Path(__file__).resolve().parents[1]; X = A.parent; PY = sys.executable
sys.dont_write_bytecode = True
ap = argparse.ArgumentParser(); ap.add_argument('--set', choices=['valB', 'val340'], required=True); ap.add_argument('--no-figs', action='store_true'); a = ap.parse_args()
OUT = A / 'results/scale' / a.set; OUT.mkdir(parents=True, exist_ok=True)
RUNS = {'r1': X / 'tennisvl-qlora-20261128/runs/r1', 'aprime_s43': A / 'aprime/runs/aprime_s43', 's2': X / 'tennisvl-s2clean-20261128/runs/s2'}
for e in 'BCD':
    for s in (42, 43): RUNS[f'{e}_s{s}'] = A / e / 'runs' / f'{e}_s{s}'
N = {'A': 3113, 'B': 6442, 'C': 9539, 'D': 21236, 'S2': None}
steps_of = lambda n, ep: ep * -(-n // 4)
# 등록 목록(PLAN_REVISED 2·5절). (표시명, 실험, seed, run 태그, 체크포인트, 선정 후보 여부)
REG = [('A_s42_e1', 'A', 42, 'r1', 'epoch1', True), ('A_s42_e2', 'A', 42, 'r1', 'epoch2', True),
       ('A_s43_e1', 'A', 43, 'aprime_s43', 'epoch1', True), ('A_s43_e2', 'A', 43, 'aprime_s43', 'epoch2', True)]
for s in (42, 43):
    REG += [(f'B_s{s}_e1', 'B', s, f'B_s{s}', 'epoch1', True), (f'B_s{s}_e2', 'B', s, f'B_s{s}', 'epoch2', True), (f'B_s{s}_@1558', 'B', s, f'B_s{s}', 'step1558', False),
            (f'D_s{s}_e1', 'D', s, f'D_s{s}', 'epoch1', True)] + [(f'D_s{s}_@{k}', 'D', s, f'D_s{s}', f'step{k}', False) for k in (1558, 1611, 3222, 4770)]
REG += [('C_s42_e1', 'C', 42, 'C_s42', 'epoch1', True), ('C_s42_e2', 'C', 42, 'C_s42', 'epoch2', True)] + [(f'C_s42_@{k}', 'C', 42, 'C_s42', f'step{k}', False) for k in (1558, 3222)]
if a.set == 'val340':   # 기존 결과만 존재(기능 확인용) + 참고 S2
    REG = [r for r in REG if r[1] == 'A'] + [('S2_s42_e1', 'S2', 42, 's2', 'epoch1', False), ('S2_s42_e2', 'S2', 42, 's2', 'epoch2', False)]


def pred_file(tag, ck):
    name = f"tvl_val__{tag}-{ck}.jsonl"
    if a.set == 'valB': return A / 'valB/results/eval' / name
    return {'r1': X / 'tennisvl-qlora-20261128/results/eval', 'aprime_s43': A / 'aprime/results/eval', 's2': X / 'tennisvl-s2clean-20261128/results/eval'}.get(tag, Path('/nonexistent')) / name


def train_info(exp, tag, ck):
    run = RUNS.get(tag); rep = run / 'training_report.json' if run else None
    if not rep or not rep.exists(): return {'train_status': '미실행'}
    R = json.loads(rep.read_text()); n = N.get(exp) or (R['epochs'][0]['examples'] if R.get('epochs') else None)
    ep = int(ck[5:]) if ck.startswith('epoch') else None; st = int(ck[4:]) if ck.startswith('step') else steps_of(n, ep)
    loss = {e['epoch']: round(e['train_loss'], 5) for e in R.get('epochs', []) if 'train_loss' in e}
    pk = (R.get('training_peak_gpu') or {}).get('peak_reserved_bytes')
    return {'train_status': R.get('status'), 'train_n': n, 'optimizer_step': st, 'clip_passes': round(st * 4 / n, 2) if n else None,
            'train_seconds_total': R.get('training_seconds'), 'peak_reserved_GiB': round(pk / 2 ** 30, 3) if pk else None, 'epoch_train_loss': loss}


def infer_info(tag, ck):
    d = pred_file(tag, ck).parent; sysname = f'{tag}/{ck}'
    for f in sorted(d.glob('tvl_val__summary__*.json')):
        m = json.loads(f.read_text())['meta']
        if sysname in m['systems']:
            return {'eval_n': m['n'], 'infer_seconds_per_clip(approx, 1 run 공유)': round(m['seconds'] / m['n'] / len(m['systems']), 2), 'eval_peak_reserved_GiB': m['peak_reserved_gib']}
    return {}


rows, have = [], {}
for name, exp, seed, tag, ck, cand in REG:
    pf = pred_file(tag, ck); r = {'model': name, 'exp': exp, 'seed': seed, 'checkpoint': ck, 'selection_candidate': cand, **train_info(exp, tag, ck)}
    r['eval_status'] = '완료' if pf.exists() else ('평가 대기' if r['train_status'] == 'success' else '미실행')
    if pf.exists(): have[name] = pf; r.update(infer_info(tag, ck))
    rows.append(r)
ref = 'A_s42_e2'
M = {}
if ref in have:
    args = [f'{k}={v}' for k, v in have.items()]
    p = subprocess.run([PY, '-I', '-B', str(A / 'scripts/compare_models.py'), f'scale_{a.set}', ref, *args], capture_output=True, text=True)
    if p.returncode: raise SystemExit(p.stderr[-2000:])
    M = json.loads((A / f'results/compare_scale_{a.set}.json').read_text())['metrics']
for r in rows:
    m = M.get(r['model'])
    if not m: continue
    gb = m['last_shot_gold_dist'].get('백핸드', 0); pb = m['last_shot_pred_dist'].get('백핸드', 0)
    r.update({'n': m['n'], 'parse_failure_rate': m['parse_failure_rate'], 'winner_acc': m['winner_acc'], 'winner_macro_f1': m['winner_macro_f1'],
              'server_win_P/R/F1': m['server_win_PRF'], 'receiver_win_P/R/F1': m['receiver_win_PRF'], 'pred_server_win_rate': m['pred_server_win_rate'],
              'gold_server_win_rate': m['gold_server_win_rate'], 'server_acc': m['server_acc'], 'end_phase_acc': m['end_phase_acc'], 'shot_exact': m['shot_exact'],
              'shot_within1': m['shot_within1'], 'last_shot_acc': m['last_shot_acc'], 'last_shot_macro_f1': m['last_shot_macro_f1'],
              'forehand_P/R/F1': m['last_shot_PRF']['포핸드'], 'backhand_P/R/F1': m['last_shot_PRF']['백핸드'], 'serve_P/R/F1': m['last_shot_PRF']['서브'],
              'pred_backhand_n': pb, 'gold_backhand_n': gb, 'backhand_collapse(<5%)': pb < 0.05 * gb, 'all_5_fields': m['all_5_fields'],
              'commentary_all_facts': m['commentary_v2']['all_stated_facts_correct'], 'vs_A_s42_e2': m.get('vs_ref')})
(OUT / 'summary.json').write_text(json.dumps({'set': a.set, 'note': 'val340 와 valB 는 섞지 않는다. 평가 대기·미실행 행은 지표 없음.', 'rows': rows, 'metrics_raw': M}, ensure_ascii=False, indent=1))
cols = ['model', 'exp', 'seed', 'checkpoint', 'selection_candidate', 'train_status', 'eval_status', 'train_n', 'optimizer_step', 'clip_passes', 'n', 'winner_acc', 'winner_macro_f1',
        'receiver_win_P/R/F1', 'server_win_P/R/F1', 'pred_server_win_rate', 'server_acc', 'end_phase_acc', 'shot_exact', 'shot_within1', 'last_shot_acc', 'last_shot_macro_f1',
        'forehand_P/R/F1', 'backhand_P/R/F1', 'pred_backhand_n', 'backhand_collapse(<5%)', 'all_5_fields', 'commentary_all_facts', 'parse_failure_rate',
        'train_seconds_total', 'peak_reserved_GiB', 'infer_seconds_per_clip(approx, 1 run 공유)', 'epoch_train_loss']
with open(OUT / 'summary.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(cols); [w.writerow([r.get(c, '') for c in cols]) for r in rows]
md = [f'# 규모 실험 집계 — {a.set} (자동 생성, compare_models.py 지표)', '', '| ' + ' | '.join(['모델', '상태', 'n', 'step', 'Acc', 'Macro-F1', '리시버 R', '서버예측률', '마지막샷 F1', '백핸드 R', '백핸드 예측', '5항목', '해설 사실']) + ' |', '|' + '---|' * 13]
for r in rows:
    md.append('| ' + ' | '.join(str(x) for x in [r['model'], r['eval_status'], r.get('n', '-'), r.get('optimizer_step', '-'), r.get('winner_acc', '-'), r.get('winner_macro_f1', '-'),
                                                (r.get('receiver_win_P/R/F1') or ['-'] * 3)[1], r.get('pred_server_win_rate', '-'), r.get('last_shot_macro_f1', '-'),
                                                (r.get('backhand_P/R/F1') or ['-'] * 3)[1], r.get('pred_backhand_n', '-'), r.get('all_5_fields', '-'), r.get('commentary_all_facts', '-')]) + ' |')
(OUT / 'summary.md').write_text('\n'.join(md) + '\n')
print('\n'.join(md))
if not a.no_figs and M:
    subprocess.run([PY, '-I', '-B', str(A / 'scripts/plot_scale.py'), '--set', a.set], check=True)
