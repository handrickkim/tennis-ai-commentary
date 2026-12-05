# 승인(12-02): D s42 학습·val-B 평가 완료 → GPU 비었는지 확인 → 8B 추론 시험 → (성공 시) 별도 프로세스 단기 QLoRA 시험 → GPU 반환 확인 → B s43 체인.
# 8B 시험 전체 ≤ 30분(초과 시 timeout 으로 자기 프로세스만 종료). 8B 시험 실패해도 GPU 가 비면 B s43 은 진행(일정 우선).
set -u
A=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-commentary/experiments/addl-research-20261201; Q=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-commentary/experiments/qwen8b-prep-20261202; VPY=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-vlm-env/bin/python
DLOG=$A/logs/chain_D_s42_1202_0429.log
gpu_free() { [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
wait_free() { for i in $(seq 60); do gpu_free && return 0; sleep 1; done; return 1; }
sampler() { (while :; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"; sleep 1; done) > "$1" 2>&1 & echo $!; }
until grep -q "^exit " $DLOG; do sleep 60; done
if ! grep -q "EVAL_D_s42_DONE" $DLOG || ! grep -q "^exit 0" $DLOG; then echo "D_CHAIN_FAILED $(date +%T) — 8B 시험·B s43 시작 안 함"; exit 1; fi
echo "D_CHAIN_OK $(date +%T)"; sleep 20; gpu_free || { echo "GPU_BUSY_AFTER_D $(date +%T)"; nvidia-smi; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
cd $Q; T0=$(date +%s); BUDGET=1800; echo "FEAS_START $(date +%T)"; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
S=$(sampler logs/gpu_mem_infer_8b.txt)
timeout --kill-after=30 600 taskset -c 16-19 nice -n 10 $VPY -I -B scripts/feasibility_8b.py infer --model 8b > logs/infer_8b.log 2>&1; R1=$?
kill $S 2>/dev/null; echo "INFER_8B_RC $R1 $(date +%T)"; tail -2 logs/infer_8b.log
wait_free && echo "GPU_RELEASED_AFTER_INFER $(date +%T)" || { echo "GPU_NOT_RELEASED_AFTER_INFER — 중단"; nvidia-smi; exit 1; }
R2=skip
if [ $R1 -eq 0 ] && grep -q "FEAS_INFER 8b OK" logs/infer_8b.log; then
  REM=$(( BUDGET - ($(date +%s) - T0) - 90 ))
  if [ $REM -gt 300 ]; then
    S=$(sampler logs/gpu_mem_train_8b.txt)
    timeout --kill-after=30 $REM taskset -c 16-19 nice -n 10 $VPY -I -B scripts/feasibility_8b.py train-probe > logs/train_probe_8b.log 2>&1; R2=$?
    kill $S 2>/dev/null; tail -2 logs/train_probe_8b.log
  else R2=no_time; fi
fi
echo "TRAIN_PROBE_8B_RC $R2 $(date +%T)"
wait_free && echo "GPU_RELEASED $(date +%T)" || { echo "GPU_NOT_RELEASED — B s43 시작 안 함"; nvidia-smi; exit 1; }
echo "FEAS_WINDOW_DONE $(( $(date +%s) - T0 ))s infer=$R1 train=$R2"
taskset -c 2-3 nice -n 10 $VPY -I -B scripts/summarize_feasibility.py > logs/summarize.log 2>&1; echo "SUMMARY_RC $?"
cd $A; TS=$(date +%m%d_%H%M); cp logs/chain_B_s43_prepared.sh logs/chain_B_s43_$TS.sh
bash logs/chain_B_s43_$TS.sh > logs/chain_B_s43_$TS.log 2>&1; echo "exit $? $(date '+%F %T')" >> logs/chain_B_s43_$TS.log; echo "B_s43_CHAIN_EXIT $(tail -1 logs/chain_B_s43_$TS.log)"
