#!/usr/bin/env bash
# 시연용 서버 관리: start | status | stop | restart
# - 127.0.0.1:8765 고정, 기존 Python 환경(tennis-vlm-env) 사용
# - 기존 artifacts/server.log는 건드리지 않고 run/server.log에 기록
# - 이미 8765가 사용 중이면 새로 띄우지 않음(중복 실행 방지)
set -u
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}/tennis-vlm-env/bin/python
PORT="${DEMO_PORT:-8765}"   # 시연은 기본 8765 그대로 사용 (DEMO_PORT는 점검용)
RUN_DIR="$APP_DIR/run"
LOG="$RUN_DIR/server-$PORT.log"
LOCK="$RUN_DIR/demo_server-$PORT.lock"

mkdir -p "$RUN_DIR"

listening_pid() {
  ss -ltnpH "sport = :$PORT" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2
}

is_our_server() {  # $1=pid : 이 앱의 server.py인지 확인
  local pid=$1 cmd cwd
  cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null) || return 1
  cwd=$(readlink "/proc/$pid/cwd" 2>/dev/null)
  [[ "$cmd" == *server.py* ]] && { [[ "$cmd" == *"$APP_DIR/server.py"* ]] || [[ "$cwd" == "$APP_DIR" ]]; }
}

check_http() {
  "$PY" -I -B - "$PORT" <<'EOF'
import json, sys, urllib.request
base = f'http://127.0.0.1:{sys.argv[1]}'
ok = True
try:
    with urllib.request.urlopen(base + '/api/health', timeout=5) as r:
        h = json.load(r)
    print(f"  /api/health  : {r.status} status={h.get('status')} total={h.get('total')} "
          f"reviewed={h.get('reviewed')} draft={h.get('draft')} previews={h.get('preview_videos')}")
    ok &= r.status == 200 and h.get('status') == 'ok'
except Exception as e:
    print('  /api/health  : 실패', e); ok = False
try:
    req = urllib.request.Request(base + '/video/M03_P04', headers={'Range': 'bytes=0-1023'})
    with urllib.request.urlopen(req, timeout=5) as r:
        n = len(r.read())
    print(f"  영상 Range   : {r.status} {r.headers.get('Content-Type')} {r.headers.get('Content-Range')} ({n} bytes)")
    ok &= r.status == 206 and n == 1024
except Exception as e:
    print('  영상 Range   : 실패', e); ok = False
add = h.get('additional_progress') if ok else None
if add:  # 추가 영상 기능이 있는 서버일 때만 확인(없는 구버전 서버는 기존 결과 그대로)
    try:
        req = urllib.request.Request(base + '/video/ADD_01', headers={'Range': 'bytes=0-1023'})
        with urllib.request.urlopen(req, timeout=5) as r:
            n = len(r.read())
        print(f"  추가 영상    : {add['total']}개 (검수 완료 {add['completed']} · 입력 중 {add['in_progress']} · 미입력 {add['not_started']}) "
              f"/video/ADD_01 {r.status} {r.headers.get('Content-Type')} ({n} bytes)")
        ok &= r.status == 206 and n == 1024
    except Exception as e:
        print('  추가 영상    : 실패', e); ok = False
print('  결과        :', '정상' if ok else '이상')
sys.exit(0 if ok else 1)
EOF
}

do_status() {
  local pid; pid=$(listening_pid)
  if [[ -z "$pid" ]]; then echo "중지됨: 127.0.0.1:$PORT 에서 실행 중인 서버가 없습니다."; return 3; fi
  if is_our_server "$pid"; then
    echo "실행 중: PID $pid  http://127.0.0.1:$PORT/"
    ps -o pid,etime,cmd -p "$pid" | tail -1 | sed 's/^/  /'
    check_http
  else
    echo "경고: 포트 $PORT 를 다른 프로세스(PID $pid)가 사용 중입니다."; ps -o pid,cmd -p "$pid" | tail -1; return 2
  fi
}

do_start() {
  exec 9>"$LOCK"
  flock -n 9 || { echo "다른 start/stop 작업이 진행 중입니다."; return 1; }
  local pid; pid=$(listening_pid)
  if [[ -n "$pid" ]]; then
    echo "이미 실행 중이므로 새로 시작하지 않습니다."; do_status; return $?
  fi
  echo "시작: $(date '+%F %T')" >> "$LOG"
  cd "$APP_DIR" || return 1
  setsid nohup "$PY" -I -B "$APP_DIR/server.py" --port "$PORT" >> "$LOG" 2>&1 < /dev/null 9>&- &   # 9>&-: 서버가 잠금 fd를 상속하지 않도록
  for _ in $(seq 1 40); do   # 시작 시 미리보기 해시 검증으로 수 초 걸릴 수 있음
    sleep 0.5; pid=$(listening_pid); [[ -n "$pid" ]] && break
  done
  if [[ -z "$pid" ]]; then echo "시작 실패. 로그 확인: $LOG"; tail -5 "$LOG"; return 1; fi
  echo "시작됨 (로그: $LOG)"; do_status
}

do_stop() {
  exec 9>"$LOCK"
  flock -n 9 || { echo "다른 start/stop 작업이 진행 중입니다."; return 1; }
  local pid; pid=$(listening_pid)
  if [[ -z "$pid" ]]; then echo "이미 중지되어 있습니다."; return 0; fi
  if ! is_our_server "$pid"; then echo "PID $pid 는 이 앱 서버가 아니므로 종료하지 않습니다."; return 2; fi
  kill -INT "$pid"
  for _ in $(seq 1 20); do sleep 0.5; kill -0 "$pid" 2>/dev/null || break; done
  if kill -0 "$pid" 2>/dev/null; then kill -TERM "$pid"; sleep 1; fi
  if kill -0 "$pid" 2>/dev/null; then echo "종료 실패: PID $pid"; return 1; fi
  echo "종료됨: PID $pid"; echo "종료: $(date '+%F %T') PID $pid" >> "$LOG"
}

case "${1:-status}" in
  start) do_start ;;
  status) do_status ;;
  stop) do_stop ;;
  restart) do_stop && do_start ;;
  *) echo "사용법: $0 {start|status|stop|restart}"; exit 64 ;;
esac
