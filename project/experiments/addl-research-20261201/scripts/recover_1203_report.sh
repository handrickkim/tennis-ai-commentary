#!/bin/bash
# 복구: B s43 새 평가 정상 종료 → 서비스 적합성 갱신에 B_s43_e2 '완료' 반영 → report_B_s43.py(CPU). 세션과 분리 실행.
set -u
A=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-commentary/experiments/addl-research-20261201; cd $A; S=logs/recover_1203_status.log
st() { echo "$(date '+%F %T') $*" >> $S; }
exec 9>logs/recover_1203_report.lock; flock -n 9 || { st "REPORT_DUPLICATE pid=$$"; exit 1; }
st "REPORT_WAIT_START pid=$$"
until grep -q "chain_B_s43_eval EXIT" $S; do sleep 120; done
grep -q "chain_B_s43_eval EXIT rc=0" $S && ! grep -q "chain_B_s43_eval FAILED" $S || { st "REPORT_SKIP — B s43 평가 실패"; exit 1; }
until grep -q "^B_s43_e2,완료" results/service_fit/valB/multi_metric.csv; do sleep 60; done
sleep 30; taskset -c 2-3 nice -n 10 python3 -I -B scripts/pre_test/report_B_s43.py > logs/report_B_s43.log 2>&1; rc=$?
st "REPORT_B_s43 EXIT rc=$rc (results/pre_test/B_s43_REPORT.md)"
