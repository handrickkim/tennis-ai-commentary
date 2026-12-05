#!/bin/bash
# 승인(12-02 22시) 순차 예약: B s43 체인(학습+val-B 평가) 정상 종료 → D s43 체인 → 정상 종료 시 L1 체인. L2·G0 는 포함하지 않음(별도 승인).
# 각 단계 전 GPU 비어 있음 확인. 앞 단계가 실패하면 다음 단계는 시작하지 않는다. 진행 중 작업은 건드리지 않는다(로그 읽기만).
set -u
A=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-commentary/experiments/addl-research-20261201; cd $A
gpu_free() { [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
wait_free() { for i in $(seq 120); do gpu_free && return 0; sleep 1; done; return 1; }
BLOG=logs/chain_B_s43_1202_1734.log
echo "WAIT_B_s43 $(date '+%F %T')"
until grep -q "^exit " $BLOG; do sleep 60; done
if ! grep -q "EVAL_B_s43_DONE" $BLOG || ! grep -q "^exit 0" $BLOG; then echo "B_s43_CHAIN_FAILED $(date '+%F %T') — D s43·L1 시작 안 함"; exit 1; fi
echo "B_s43_OK $(date '+%F %T')"; sleep 30
wait_free || { echo "GPU_BUSY_BEFORE_D_s43 $(date '+%F %T') — 중단"; nvidia-smi; exit 1; }
TS=$(date +%m%d_%H%M); cp logs/chain_D_s43_prepared.sh logs/chain_D_s43_$TS.sh; DLOG=logs/chain_D_s43_$TS.log
echo "D_s43_START $(date '+%F %T') $DLOG"
bash logs/chain_D_s43_$TS.sh > $DLOG 2>&1; echo "exit $? $(date '+%F %T')" >> $DLOG; echo "D_s43_CHAIN_EXIT $(tail -1 $DLOG)"
if ! grep -q "EVAL_D_s43_DONE" $DLOG || ! grep -q "^exit 0" $DLOG; then echo "D_s43_CHAIN_FAILED $(date '+%F %T') — L1 시작 안 함"; exit 1; fi
sleep 30; wait_free || { echo "GPU_BUSY_BEFORE_L1 $(date '+%F %T') — 중단"; nvidia-smi; exit 1; }
TS=$(date +%m%d_%H%M); cp logs/chain_L1_prepared.sh logs/chain_L1_$TS.sh; LLOG=logs/chain_L1_$TS.log
echo "L1_START $(date '+%F %T') $LLOG"
bash logs/chain_L1_$TS.sh > $LLOG 2>&1; echo "exit $? $(date '+%F %T')" >> $LLOG; echo "L1_CHAIN_EXIT $(tail -1 $LLOG)"
