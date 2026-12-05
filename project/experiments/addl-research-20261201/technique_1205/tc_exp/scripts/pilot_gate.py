"""시범 측정 판정(사전 고정): TC/runs/pilot (40예시, 1 epoch = 10 step). 첫 step(준비 지연) 제외 중앙값 s/예시 ≤ 2.1(추정 상한 1.4의 1.5배),
최대 예약 메모리 ≤ 10.5 GiB 이면 통과. 실패 시 종료 코드 3 → 연쇄 중단, 원인 보고(설계 임의 변경 없음)."""
import json, statistics as st, sys
from pathlib import Path
E = Path(__file__).resolve().parents[1]; run = E / 'TC/runs/pilot'
rep = json.loads((run / 'training_report.json').read_text()); steps = [json.loads(l) for l in (run / 'steps.jsonl').read_text().splitlines()]
spe = [s['seconds'] / len(s['examples']) for s in steps[1:]]; peak = max(s['peak_reserved_gib'] for s in steps)
res = {'status': rep['status'], 'steps': len(steps), 'median_s_per_example': round(st.median(spe), 3), 'peak_reserved_gib': peak,
       'watchdog_max_reserved_gib': rep.get('watchdog_max_reserved_gib'), 'est_train_minutes_per_run': round(st.median(spe) * 898 * 2 / 60, 1)}
res['pass'] = rep['status'] == 'success' and res['median_s_per_example'] <= 2.1 and peak <= 10.5
(E / 'results').mkdir(exist_ok=True); (E / 'results/pilot_gate.json').write_text(json.dumps(res, indent=1)); print('PILOT', json.dumps(res))
sys.exit(0 if res['pass'] else 3)
