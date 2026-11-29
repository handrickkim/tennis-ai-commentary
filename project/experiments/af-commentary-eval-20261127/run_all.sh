#!/bin/bash
# 승인된 순서대로 실행(2026-11-27). 단계별 시간·종료 코드 기록, GPU 메모리 2초 간격 표본. 오류 시 즉시 중단(보완 없음)
cd "$(dirname "$0")"; PY=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-vlm-env/bin/python; L=logs; mkdir -p $L
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
( while true; do nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader >> $L/gpu_samples.csv; sleep 2; done ) & MON=$!
for st in scan conf names inputs generate score; do
  t0=$(date +%s); $PY -I -B pipeline_af.py $st > $L/$st.log 2>&1; rc=$?; t1=$(date +%s)
  echo "$st rc=$rc seconds=$((t1-t0))" | tee -a $L/stages.txt
  [ $rc -ne 0 ] && { kill $MON; echo "STOPPED at $st"; exit $rc; }
done
kill $MON; echo ALL_DONE
