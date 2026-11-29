#!/bin/sh
# S2 학습·평가 종료 후에만 실행. GPU 가 비어 있지 않으면 evaluate.py 의 gpu_free_or_exit 가 중단시킴.
cd "$(dirname "$0")/.." || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-vlm-env/bin/python
$P -I -B scripts/run_eval.py uniform_check --limit 20 > logs/eval_uniform_check.log 2>&1 && \
$P -I -B scripts/run_eval.py e0 > logs/eval_e0.log 2>&1 && \
$P -I -B scripts/run_eval.py oracle > logs/eval_oracle.log 2>&1
