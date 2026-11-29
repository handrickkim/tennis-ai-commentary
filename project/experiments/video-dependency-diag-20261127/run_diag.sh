#!/bin/bash
cd "$(dirname "$0")"; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; mkdir -p logs
for s in 42 43 44; do t0=$(date +%s); ${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-vlm-env/bin/python -I -B diag.py $s > logs/diag_$s.log 2>&1; rc=$?; echo "seed $s rc=$rc seconds=$(( $(date +%s)-t0 ))" | tee -a logs/stages.txt; [ $rc -ne 0 ] && exit $rc; done; echo ALL_DONE
