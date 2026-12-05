#!/usr/bin/env bash
# 8783 실제 모델 서비스 재실행(B_s42_e2 + v2 해설). 해시 확인 → GPU 비었는지 확인 → setsid 실행 → /api/config 응답 확인.
# 종료: kill <PID>(logs/server_8783.pid), 그 뒤 nvidia-smi 로 GPU 반환 확인. pkill -f 금지.
set -euo pipefail
S=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-commentary/experiments/addl-research-20261201/service_1205; W=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-commentary/inference-web-20261201
PY=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-vlm-env/bin/python
cd $S
sha256sum -c ../results/pre_test/FINAL_SELECTION.approved.sha256 > logs/hash_check_$(date +%H%M%S).txt || { echo "해시 불일치 — 중단"; exit 1; }
echo "FINAL_SELECTION 해시 $(grep -c ': OK$' logs/hash_check_*.txt | tail -1 | cut -d: -f2) OK"
if ss -ltn | grep -q ':8783 '; then echo "8783 이미 사용 중 — 중단"; exit 1; fi
q=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader); [ -z "$q" ] || { echo "GPU 사용 중: $q — 중단"; exit 1; }
cd $W
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup taskset -c 16-19 nice -n 10 $PY -I -B infer_server.py --config $S/config_final_demo_1205.json > $S/logs/server_8783.log 2>&1 < /dev/null &
echo $! > $S/logs/server_8783.pid
for i in $(seq 60); do $PY -I -c "import urllib.request,json;print(json.load(urllib.request.urlopen('http://127.0.0.1:8783/api/config',timeout=2)))" 2>/dev/null && break; sleep 1; done
echo "PID $(cat $S/logs/server_8783.pid) — http://127.0.0.1:8783/ (모델은 첫 분석 때 GPU에 올라감)"
