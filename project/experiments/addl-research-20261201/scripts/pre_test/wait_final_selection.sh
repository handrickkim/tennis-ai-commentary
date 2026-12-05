#!/bin/bash
# 12-03 승인: D s43 평가 완료 → 서비스 적합성 자동 갱신(service_fit.json final=true) 후 make_final_selection.py 1회(CPU). approved_by_user=false 로 작성(test-B 차단 유지).
set -u
A=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-commentary/experiments/addl-research-20261201; cd $A; S=logs/recover_1203_status.log
st() { echo "$(date '+%F %T') $*" >> $S; }
exec 9>logs/wait_final_selection.lock; flock -n 9 || { st "FINAL_SEL_WAIT_DUPLICATE pid=$$"; exit 1; }
st "FINAL_SEL_WAIT_START pid=$$ sid=$(ps -o sid= -p $$) ppid=$PPID"
end=$(date -d '2026-12-09 00:00' +%s)
fin() { ${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-vlm-env/bin/python -I -c "import json;d=json.load(open('results/service_fit/valB/service_fit.json'));print(int(bool(d['final']) and not d['missing_required']))" 2>/dev/null; }
until grep -q "chain_D_s43 EXIT rc=0" $S && [ "$(fin)" = 1 ]; do
  grep -q "chain_D_s43 FAILED\|chain_D_s43 EXIT rc=[1-9]" $S && { st "FINAL_SEL_NOT_RUN (D s43 체인 실패)"; exit 1; }
  [ $(date +%s) -gt $end ] && { st "FINAL_SEL_TIMEOUT"; exit 1; }; sleep 300; done
sleep 120   # 서비스 갱신 파일 기록 완료 대기
taskset -c 2-3 nice -n 15 ${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-vlm-env/bin/python -I -B scripts/pre_test/make_final_selection.py > logs/final_selection.log 2>&1; rc=$?
st "FINAL_SELECTION EXIT rc=$rc (results/pre_test/FINAL_SELECTION.md, approved_by_user=false)"
