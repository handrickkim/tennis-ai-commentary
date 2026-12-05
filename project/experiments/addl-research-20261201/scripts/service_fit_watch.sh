#!/bin/bash
# 서비스 적합성 분석 자동 갱신(읽기 전용 감시). 평가가 끝나면 생기는 valB/results/eval/tvl_val__summary__*.json 목록만 10분마다 확인하고,
# 새 요약 파일이 생기면 scripts/service_fit_analysis.py 를 CPU 2~4코어(taskset 2-5, nice 10)로 다시 실행한다. 학습·평가·자동 실행 스크립트는 건드리지 않는다.
# 종료: 12-09 00:00 이 지나면 스스로 끝남. 로그: logs/service_fit_watch.log
set -u
A=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-commentary/experiments/addl-research-20261201; VPY=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-vlm-env/bin/python; cd $A
last=""; end=$(date -d '2026-12-09 00:00' +%s)
while [ $(date +%s) -lt $end ]; do
  cur=$(ls valB/results/eval/tvl_val__summary__*.json 2>/dev/null | sort | md5sum)
  if [ "$cur" != "$last" ]; then
    [ -n "$last" ] && sleep 120   # 요약 파일 기록이 끝나도록 잠시 대기
    echo "$(date '+%F %T') 갱신 시작" 
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 taskset -c 2-5 nice -n 10 $VPY -I -B scripts/service_fit_analysis.py 2>&1 | tail -c 400; echo " rc=${PIPESTATUS[0]}"
    last=$cur
  fi
  sleep 600
done
echo "$(date '+%F %T') 감시 종료"
