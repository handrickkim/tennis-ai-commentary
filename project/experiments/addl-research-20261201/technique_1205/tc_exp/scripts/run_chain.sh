#!/usr/bin/env bash
# GPU 연쇄(승인 12-05). 한 번에 하나씩, 실패 시 즉시 중단(재실행·설계 변경 없음).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
PY="taskset -c 16-19 nice -n 10 ${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-vlm-env/bin/python -I -B"
st() { echo "=== $(date '+%F %T') $*"; }
st probe TC;  $PY scripts/run_tc.py probe --root TC
st pilot;     $PY scripts/run_tc.py train --root TC --tag pilot --epochs 1 --limit 40
st gate;      $PY scripts/pilot_gate.py
st train TC;  $PY scripts/run_tc.py train --root TC --tag TC --epochs 2
st probe TS;  $PY scripts/run_tc.py probe --root TS
st train TS;  $PY scripts/run_tc.py train --root TS --tag TS --epochs 2
st eval;      $PY scripts/eval_tc.py
st analyze;   $PY scripts/analyze_tc.py
st CHAIN_DONE
