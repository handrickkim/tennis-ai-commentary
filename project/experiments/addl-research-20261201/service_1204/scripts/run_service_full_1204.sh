#!/bin/bash
# 12-04 사용자 일괄 승인: ① ZA 1세트 웹 리허설(8783 실제 모델 서버, 서버 영상 선택, auto 분할) → 서버 PID 종료 → GPU 반환
#                       ② AF 외부 보조 평가 1회(오프라인, 같은 함수) → GPU 반환.  P0 유지, mock 대체 금지, 설정 변경·재시도 없음.
# 11 GiB 감시(nvidia-smi 1초, >11,264 MiB 이면 해당 PID 종료). 단계 실패 시 그 단계와 의존 단계 중단(①과 ②는 독립: ① 실패해도 ② 진행).
set -u
A=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-commentary/experiments/addl-research-20261201; W=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-commentary/inference-web-20261201
S=$A/service_1204/logs/status2.log; L=$A/service_1204/logs; R=$A/service_1204/results
st() { echo "$(date '+%F %T') $*" >> $S; }
exec 9>$L/chain2.lock; flock -n 9 || { st "SVC2_DUPLICATE"; exit 1; }
PY=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-vlm-env/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
gpu_wait() { ok=0; for i in $(seq 900); do
  if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then ok=$((ok+1)); else ok=0; fi
  [ $ok -ge 60 ] && return 0; sleep 1; done; return 1; }
watch_gpu() { while kill -0 $1 2>/dev/null; do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); echo "$(date +%T) $u" >> $2
    [ "$u" -gt 11264 ] && { echo "$(date +%T) WATCHDOG $u MiB > 11264 — kill $1" >> $2; kill -TERM $1; }
    sleep 1; done; }
st "SVC2_START pid=$$ sid=$(ps -o sid= -p $$)"
cd $A; OMP_NUM_THREADS=2 taskset -c 2-3 $PY -I -B service_1204/scripts/check_hashes.py >> $S 2>&1 || { st "SVC2_STOP 해시 불일치 — 전체 중단"; exit 1; }

# ① ZA 웹 리허설
ZA_OK=0
if gpu_wait; then
  st "SVC2 ZA GPU 반환 확인($(nvidia-smi --query-gpu=memory.used --format=csv,noheader)) — 8783 서버 시작"
  cd $W; CUDA_VISIBLE_DEVICES=0 taskset -c 16-19 nice -n 10 $PY -I -B infer_server.py --config config_final_test.json > $L/server_8783_za.log 2>&1 & SPID=$!
  watch_gpu $SPID $L/gpu_mem_za.txt & MPID=$!; st "SVC2 ZA server pid=$SPID"
  for i in $(seq 120); do $PY -I -B -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8783/api/config',timeout=2)" 2>/dev/null && break; kill -0 $SPID 2>/dev/null || break; sleep 1; done
  OMP_NUM_THREADS=2 taskset -c 2-3 $PY -I -B $A/service_1204/scripts/za_web_rehearsal.py http://127.0.0.1:8783 $R/za_rehearsal > $L/za_rehearsal.log 2>&1; rc=$?
  st "SVC2 ZA REHEARSAL rc=$rc $(tail -1 $L/za_rehearsal.log)"; [ $rc -eq 0 ] && ZA_OK=1
  # 실제 서버 화면 캡처(가능하면, 실패해도 다음 단계 진행): firefox 헤드리스, 별도 프로필
  mkdir -p $R/screens $L/ffprof; timeout 90 taskset -c 2-3 firefox --headless --no-remote -profile $L/ffprof --window-size 1400,1000 --screenshot $R/screens/live_8783_index.png http://127.0.0.1:8783/ > $L/firefox.log 2>&1
  st "SVC2 ZA screenshot rc=$? $(ls $R/screens/live_8783_index.png 2>/dev/null)"
  kill -TERM $SPID 2>/dev/null; sleep 5; kill -0 $SPID 2>/dev/null && kill -KILL $SPID; kill $MPID 2>/dev/null; st "SVC2 ZA server pid=$SPID 종료"
else st "SVC2_STOP ZA GPU_BUSY — ZA 단계 건너뜀"; nvidia-smi >> $S; fi

# ② AF 오프라인 1회
cd $A
if gpu_wait; then
  st "SVC2 AF GPU 반환 확인($(nvidia-smi --query-gpu=memory.used --format=csv,noheader)) — AF 오프라인 시작"
  CUDA_VISIBLE_DEVICES=0 taskset -c 16-19 nice -n 10 $PY -I -B service_1204/scripts/af_offline_1204.py > $L/af_offline.log 2>&1 & AP=$!
  watch_gpu $AP $L/gpu_mem_af.txt & MPID=$!; st "SVC2 AF pid=$AP"
  wait $AP; rc=$?; kill $MPID 2>/dev/null; st "SVC2 AF rc=$rc $(tail -1 $L/af_offline.log)"
else st "SVC2_STOP AF GPU_BUSY — AF 단계 건너뜀"; nvidia-smi >> $S; fi
sleep 30
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && st "SVC2_DONE ZA_OK=$ZA_OK GPU 반환 확인($(nvidia-smi --query-gpu=memory.used --format=csv,noheader))" || { st "SVC2_DONE ZA_OK=$ZA_OK 그러나 GPU 사용 중"; nvidia-smi >> $S; }
