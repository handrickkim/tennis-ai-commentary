#!/bin/bash
# 복구 순차 실행(12-03 승인): B s43 val-B 평가(새 로그) → 정상 종료 시 D s43 체인 → 정상 종료 시 L1 체인. setsid nohup 으로 세션과 분리해 실행.
# 후속 시작 기준 = 이 스크립트가 직접 실행한 앞 단계의 종료 코드 0 + 완료 표시. 체인 내용(학습·평가 설정)은 기존 prepared 스크립트 그대로.
set -u
A=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-commentary/experiments/addl-research-20261201; cd $A
S=$A/logs/recover_1203_status.log
st() { echo "$(date '+%F %T') $*" >> $S; }
exec 9>$A/logs/recover_1203_chain.lock; flock -n 9 || { st "MASTER_DUPLICATE pid=$$ — 이미 실행 중, 종료"; exit 1; }
gpu_free() { [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
wait_free() { for i in $(seq 120); do gpu_free && return 0; sleep 1; done; return 1; }
step() {   # name script mark
  local name=$1 src=$2 mark=$3 TS log p rc
  wait_free || { st "$name GPU_BUSY — 시작 안 함"; nvidia-smi >> $S; return 1; }
  TS=$(date +%m%d_%H%M); cp $src logs/${name}_$TS.sh; log=logs/${name}_$TS.log
  bash logs/${name}_$TS.sh > $log 2>&1 & p=$!
  st "$name START pid=$p log=$log"
  wait $p; rc=$?; echo "exit $rc $(date '+%F %T')" >> $log
  st "$name EXIT rc=$rc"
  [ $rc -eq 0 ] && grep -q "$mark" $log || { st "$name FAILED — 후속 단계 시작 안 함"; return 1; }
}
st "MASTER_START pid=$$ sid=$(ps -o sid= -p $$) ppid=$PPID"
step chain_B_s43_eval logs/chain_B_s43_eval_recover.sh EVAL_B_s43_DONE || exit 1
sleep 30
step chain_D_s43 logs/chain_D_s43_prepared.sh EVAL_D_s43_DONE || exit 1
sleep 30
step chain_L1 logs/chain_L1_prepared.sh EVAL_L1_DONE || exit 1
st "MASTER_DONE"
