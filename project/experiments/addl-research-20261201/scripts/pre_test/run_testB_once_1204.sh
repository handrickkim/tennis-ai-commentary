#!/bin/bash
# 12-04 사용자 승인: B_s42_e2 공식 최종 모델 승인 + test-B 1회 실행(B_s42/epoch2,r1/epoch2) + P0·P1 해설 정책 평가.
# 재시도 없음. 실패 시 기록만 남기고 멈춘다. test-B 결과로 재선정·추가 학습·프롬프트 수정 금지.
set -u
A=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-commentary/experiments/addl-research-20261201; cd $A; S=logs/final_1204_status.log
st() { echo "$(date '+%F %T') $*" >> $S; }
exec 9>logs/testB_once_1204.lock; flock -n 9 || { st "TESTB_DUPLICATE pid=$$"; exit 1; }
st "TESTB_WAIT pid=$$ sid=$(ps -o sid= -p $$)"
X=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-commentary/experiments
(cd $X && sha256sum -c $A/results/pre_test/FINAL_SELECTION.approved.sha256) >> $S 2>&1 || { st "TESTB_NOT_STARTED (고정 해시 불일치)"; exit 1; }
gpu_wait() { ok=0; for i in $(seq 900); do
  if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then ok=$((ok+1)); else ok=0; fi
  [ $ok -ge 60 ] && return 0; sleep 1; done; return 1; }
gpu_wait || { st "TESTB_NOT_STARTED GPU_BUSY"; nvidia-smi >> $S; exit 1; }
st "TESTB GPU 반환 확인($(nvidia-smi --query-gpu=memory.used --format=csv,noheader), 60초 연속 비어 있음)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
GPY="taskset -c 16-19 nice -n 10 ${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-vlm-env/bin/python -I -B"
CPY="env OMP_NUM_THREADS=2 taskset -c 2-3 nice -n 10 ${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-vlm-env/bin/python -I -B"
TS=$(date +%m%d_%H%M); L=logs/testB_final_$TS.log; LP=logs/testB_post_$TS.log
st "TESTB START log=$L"; $GPY scripts/pre_test/run_testB_final.py --run --systems B_s42/epoch2,r1/epoch2 > $L 2>&1; rc=$?; st "TESTB EXIT rc=$rc"
[ $rc -eq 0 ] || { st "TESTB_FAILED (재시도 없음 — 수동 판단)"; exit 1; }
E=testB/results/eval; FB=$(ls $E/*B_s42-epoch2.jsonl | head -1); FR=$(ls $E/*r1-epoch2.jsonl | head -1)
{ $CPY scripts/compare_models.py testB_final r1_e2 r1_e2=$FR B_s42_e2=$FB > /dev/null && echo COMPARE_OK
  $CPY scripts/pre_test/commentary_policy_eval.py $FB results/pre_test/policy_testB_B_s42_e2.json > /dev/null && echo POLICY_FINAL_OK
  $CPY scripts/pre_test/commentary_policy_eval.py $FR results/pre_test/policy_testB_r1_e2.json > /dev/null && echo POLICY_R1_OK; } > $LP 2>&1
st "TESTB_POST $(tr '\n' ' ' < $LP)"
sleep 30; [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && st "TESTB_DONE GPU 반환 확인($(nvidia-smi --query-gpu=memory.used --format=csv,noheader))" || { st "TESTB_DONE 그러나 GPU 사용 중"; nvidia-smi >> $S; }
