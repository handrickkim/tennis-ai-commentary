#!/bin/bash
# 12-04 사용자 승인: test-B 실행 → GPU 반환 확인 → M1 메모리 시험 → M1 학습 → val-B 평가 → G2 동일 질문 재평가 → GPU 반환 확인.
# GPU 작업 중복 금지(단계마다 60초 연속 비어 있음 확인). 11 GiB 감시(train.py watchdog). 실패 시 재시도·설정 변경 없음(기록 후 정지).
# 50 step 점검: 실측 평균 step 시간 × 1,557 > 6.0 h 이면 학습 PID 종료(사전 등록 M1_PREREG.md §1).
set -u
A=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-commentary/experiments/addl-research-20261201; cd $A; S=logs/final_1204_status.log
st() { echo "$(date '+%F %T') $*" >> $S; }
exec 9>logs/m1_chain.lock; flock -n 9 || { st "M1_DUPLICATE pid=$$"; exit 1; }
st "M1_WAIT pid=$$ sid=$(ps -o sid= -p $$)"
end=$(date -d '2026-12-05 12:00' +%s)
until grep -q "TESTB_DONE" $S; do
  grep -q "TESTB_FAILED\|TESTB_NOT_STARTED" $S && { st "M1_NOT_STARTED (test-B 미완료 — 수동 판단)"; exit 1; }
  [ $(date +%s) -gt $end ] && { st "M1_TIMEOUT"; exit 1; }; sleep 60; done
sha256sum -c multitask_1203/M1_PREREG.sha256 >> $S 2>&1 || { st "M1_NOT_STARTED (사전 등록 해시 불일치)"; exit 1; }
gpu_wait() { ok=0; for i in $(seq 900); do
  if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then ok=$((ok+1)); else ok=0; fi
  [ $ok -ge 60 ] && return 0; sleep 1; done; return 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
GPY="taskset -c 16-19 nice -n 10 ${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-vlm-env/bin/python -I -B"
CPY="env OMP_NUM_THREADS=2 taskset -c 2-3 nice -n 10 ${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-vlm-env/bin/python -I -B"
TS=$(date +%m%d_%H%M)
step() {  # name logfile cmd...
  local n=$1 l=$2; shift 2
  gpu_wait || { st "M1_STOP $n GPU_BUSY"; nvidia-smi >> $S; exit 1; }
  st "M1 $n GPU 반환 확인($(nvidia-smi --query-gpu=memory.used --format=csv,noheader)) START log=$l"
  "$@" > $l 2>&1; local rc=$?; st "M1 $n EXIT rc=$rc"
  [ $rc -eq 0 ] || { st "M1_STOP ($n 실패 — 재시도 없음, 수동 판단)"; exit 1; }; }
step PROBE logs/m1_probe_$TS.log $GPY scripts/m1/run_m1.py probe
st "M1 PROBE $(python3 -c "import json;d=json.load(open('M1/results/memory_probe.json'));print('ok',d['ok'],'max_reserved',d['max_peak_reserved_gib'],'max_alloc',d['max_peak_allocated_gib'])")"
# 학습(50 step 점검 포함)
gpu_wait || { st "M1_STOP TRAIN GPU_BUSY"; exit 1; }
LT=logs/m1_train_$TS.log; st "M1 TRAIN GPU 반환 확인 START log=$LT"
$GPY scripts/m1/run_m1.py train > $LT 2>&1 & TP=$!; st "M1 TRAIN pid=$TP"
SJ=M1/runs/M1_s42/steps.jsonl; checked=0
while kill -0 $TP 2>/dev/null; do
  if [ $checked -eq 0 ] && [ -f $SJ ] && [ $(wc -l < $SJ) -ge 50 ]; then
    R=$(python3 -c "
import json
s=[json.loads(l) for l in open('$SJ')][:50]; m=sum(x['seconds'] for x in s)/50; proj=m*1557/3600
print(f'{m:.2f} {proj:.2f} {max(x[\"peak_reserved_gib\"] for x in s):.3f} {max(x[\"peak_allocated_gib\"] for x in s):.3f}')")
    set -- $R; st "M1 50STEP 평균 ${1}s/step, 예상 학습 ${2} h, 최대 reserved ${3} GiB, allocated ${4} GiB"; checked=1
    if python3 -c "import sys; sys.exit(0 if float('$2') > 6.0 else 1)"; then st "M1_ABORT_TIME (예상 ${2} h > 6.0 h) — pid $TP 종료"; kill -TERM $TP; fi
  fi
  sleep 30; done
wait $TP; rc=$?; st "M1 TRAIN EXIT rc=$rc"
[ $rc -eq 0 ] && grep -q M1_TRAIN_OK $LT || { st "M1_STOP (학습 실패·중단 — 재시도 없음)"; exit 1; }
st "M1 TRAIN $(python3 -c "import json;r=json.load(open('M1/runs/M1_s42/training_report.json'));print('steps',r.get('optimizer_steps'),'sec',r.get('training_seconds'),'watchdog_max',r.get('watchdog_max_reserved_gib'),'reload',r.get('reload'))")"
step EVALJ logs/m1_evalj_$TS.log $GPY scripts/m1/run_m1.py evalj
step GEN logs/m1_gen_$TS.log $GPY scripts/m1/run_m1.py gen
LP=logs/m1_post_$TS.log
{ $CPY scripts/m1/m1_analyze.py > /dev/null && echo ANALYZE_OK
  $CPY presentation_1203/scripts/rating_tools.py build-m1 M1/results/qa_outputs_m1.jsonl presentation_1203/qa/report_m1 && echo RATING_SHEET_OK; } > $LP 2>&1
st "M1_POST $(grep -h '_OK' $LP | tr '\n' ' ')"
sleep 30; [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && st "M1_DONE GPU 반환 확인($(nvidia-smi --query-gpu=memory.used --format=csv,noheader))" || { st "M1_DONE 그러나 GPU 사용 중"; nvidia-smi >> $S; }
