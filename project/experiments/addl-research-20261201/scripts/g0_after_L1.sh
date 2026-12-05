#!/bin/bash
# 12-03 승인: L1 체인 정상 완료(MASTER_DONE, ANALYZE_L1_DONE) + GPU 반환 확인 후 G0 실행. 기존 사전 고정 실행 파일(logs/g0_run_prepared.sh) 그대로:
# GPU 빈지·FREEZE_g0.sha256 해시 검증 → normal(20)·black(204)·swap(204) × 고정 3모델 = 1,284회 추론 → g0_analyze.py. 모델·조건 추가 없음, test-B 미사용.
set -u
A=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-commentary/experiments/addl-research-20261201; cd $A; S=logs/recover_1203_status.log
st() { echo "$(date '+%F %T') $*" >> $S; }
exec 9>logs/g0_after_L1.lock; flock -n 9 || { st "G0_WAIT_DUPLICATE pid=$$"; exit 1; }
st "G0_WAIT_START pid=$$ sid=$(ps -o sid= -p $$) ppid=$PPID"
end=$(date -d '2026-12-09 00:00' +%s)
until grep -q "MASTER_DONE" $S; do
  grep -q "chain_D_s43 FAILED\|chain_L1 FAILED\|chain_D_s43 GPU_BUSY\|chain_L1 GPU_BUSY" $S && { st "G0_NOT_STARTED (선행 체인 실패 — 수동 판단 필요)"; exit 1; }
  [ $(date +%s) -gt $end ] && { st "G0_TIMEOUT"; exit 1; }; sleep 120; done
L1LOG=$(grep "chain_L1 START" $S | tail -1 | sed 's/.*log=//')
grep -q "ANALYZE_L1_DONE" "$L1LOG" || { st "G0_NOT_STARTED (L1 분석 완료 표시 없음: $L1LOG)"; exit 1; }
ok=0; for i in $(seq 600); do
  if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then ok=$((ok+1)); else ok=0; fi
  [ $ok -ge 60 ] && break; sleep 1; done
[ $ok -ge 60 ] || { st "G0_NOT_STARTED GPU_BUSY"; nvidia-smi >> $S; exit 1; }
st "G0 GPU 반환 확인($(nvidia-smi --query-gpu=memory.used --format=csv,noheader) 사용, 60초 연속 비어 있음)"
TS=$(date +%m%d_%H%M); cp logs/g0_run_prepared.sh logs/g0_run_$TS.sh; log=logs/g0_run_$TS.log
bash logs/g0_run_$TS.sh > $log 2>&1 & p=$!; st "G0 START pid=$p log=$log"
wait $p; rc=$?; echo "exit $rc $(date '+%F %T')" >> $log; st "G0 EXIT rc=$rc"
[ $rc -eq 0 ] && grep -q G0_ANALYZE_DONE $log && st "G0_DONE (g0/results/G0_REPORT.md)" || st "G0_FAILED — 재시도 없음"
