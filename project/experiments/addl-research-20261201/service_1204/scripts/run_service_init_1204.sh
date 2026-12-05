#!/bin/bash
# 12-04 사용자 승인: 공식 최종 모델 B_s42_e2 실제 탑재 초기 통합 검증(SERVICE_EVAL_PLAN §5, INTEGRATION_TEST_PLAN 절차 재사용).
# 기존 서비스·포트(8765, 8770–8777, 8780, 8781)·코드 무변경. 별도 설정 config_final_test.json(8783, 별도 jobs·upload_sessions). 해설 P0(v2) 그대로.
# 순서: 해시 확인 → GPU 60초 비어 있음 → 8783 실제 모델 서버 → 통합 시험 3클립 → 서버 PID 종료 → GPU 반환 → 평가 코드 경로 일관성(단독) → GPU 반환.
# 11 GiB 감시: nvidia-smi 1초 샘플, GPU 사용 > 11,264 MiB 이면 해당 PID 종료. 실패 시 원인 기록 후 정지(재시도 없음).
set -u
A=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-commentary/experiments/addl-research-20261201; W=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-commentary/inference-web-20261201
cd $A; S=$A/service_1204/logs/status.log; L=$A/service_1204/logs; R=$A/service_1204/results
st() { echo "$(date '+%F %T') $*" >> $S; }
exec 9>$L/chain.lock; flock -n 9 || { st "SVC_DUPLICATE"; exit 1; }
PY=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-vlm-env/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SPID=""; MPID=""
cleanup() { [ -n "$SPID" ] && kill -0 $SPID 2>/dev/null && { kill -TERM $SPID; sleep 5; kill -0 $SPID 2>/dev/null && kill -KILL $SPID; st "SVC server pid=$SPID 종료"; }
            [ -n "$MPID" ] && kill $MPID 2>/dev/null; }
fail() { st "SVC_STOP $* — 재시도 없음"; cleanup; nvidia-smi >> $S 2>&1; exit 1; }
gpu_wait() { ok=0; for i in $(seq 600); do
  if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then ok=$((ok+1)); else ok=0; fi
  [ $ok -ge 60 ] && return 0; sleep 1; done; return 1; }
watch_gpu() {  # $1 = 감시 PID, $2 = 기록 파일
  while kill -0 $1 2>/dev/null; do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); echo "$(date +%T) $u" >> $2
    [ "$u" -gt 11264 ] && { echo "$(date +%T) WATCHDOG $u MiB > 11264 — kill $1" >> $2; kill -TERM $1; }
    sleep 1; done; }
st "SVC_START pid=$$"
OMP_NUM_THREADS=2 taskset -c 2-3 $PY -I -B service_1204/scripts/check_hashes.py >> $S 2>&1 || fail "해시 불일치"
gpu_wait || fail "GPU_BUSY(서버 시작 전)"
st "SVC GPU 반환 확인($(nvidia-smi --query-gpu=memory.used --format=csv,noheader)) — 8783 서버 시작"
cd $W
CUDA_VISIBLE_DEVICES=0 taskset -c 16-19 nice -n 10 $PY -I -B infer_server.py --config config_final_test.json > $L/server_8783.log 2>&1 & SPID=$!
watch_gpu $SPID $L/gpu_mem_server.txt & MPID=$!
st "SVC server pid=$SPID"
for i in $(seq 120); do python3 -c "import urllib.request,sys;sys.stdout.write(urllib.request.urlopen('http://127.0.0.1:8783/api/config',timeout=2).read().decode())" > $R/server_config.json 2>/dev/null && break; kill -0 $SPID 2>/dev/null || fail "서버 시작 실패(log 참조)"; sleep 1; done
python3 -c "import json,sys;c=json.load(open('$R/server_config.json'));sys.exit(0 if c.get('mock') is False and c.get('backend')=='qwen' and c.get('adapter','').endswith('B_s42/adapters/epoch2') else 1)" || fail "서버 설정 응답 이상(실제 모델·B_s42_e2 확인 실패)"
st "SVC server_config $(cat $R/server_config.json | tr -d '\n' | cut -c1-300)"
OMP_NUM_THREADS=2 taskset -c 2-3 $PY -I -B tests/run_qwen_integration.py http://127.0.0.1:8783 $R/integration_result.json > $L/integration.log 2>&1; rc=$?
st "SVC INTEGRATION rc=$rc $(tail -1 $L/integration.log)"
cp $L/server_8783.log $R/server_8783_stats.log
cleanup; SPID=""; MPID=""
[ $rc -eq 0 ] || fail "통합 시험 실패"
cd $A
gpu_wait || fail "GPU 미반환(서버 종료 후)"
st "SVC GPU 반환 확인($(nvidia-smi --query-gpu=memory.used --format=csv,noheader)) — 평가 코드 경로 일관성 시작"
CUDA_VISIBLE_DEVICES=0 taskset -c 16-19 nice -n 10 $PY -I -B service_1204/scripts/parity_final_3clips.py $R/integration_result.json $R/parity_result.json > $L/parity.log 2>&1 & PP=$!
watch_gpu $PP $L/gpu_mem_parity.txt & MPID=$!
wait $PP; rc=$?; kill $MPID 2>/dev/null; MPID=""
st "SVC PARITY rc=$rc $(tail -1 $L/parity.log)"
[ $rc -eq 0 ] || fail "평가 코드와 서비스 결과 불일치 또는 실행 실패"
sleep 30; [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && st "SVC_DONE GPU 반환 확인($(nvidia-smi --query-gpu=memory.used --format=csv,noheader))" || { st "SVC_DONE 그러나 GPU 사용 중"; nvidia-smi >> $S; }
