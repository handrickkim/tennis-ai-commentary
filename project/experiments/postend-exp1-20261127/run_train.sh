#!/bin/bash
cd "$(dirname "$0")"; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in 42 43 44; do
  t0=$(date +%s); ${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-vlm-env/bin/python -I -B exp1.py train $s > logs/train_$s.log 2>&1; rc=$?; t1=$(date +%s)
  echo "seed $s rc=$rc seconds=$((t1-t0))" | tee -a logs/stages.txt
  [ $rc -ne 0 ] && { echo STOPPED; exit $rc; }
done
echo ALL_DONE
