#!/bin/sh
# 사용: start_firefox.sh <profile_dir> <log>  → PID 를 <profile_dir>/ff.pid 에 기록
F=/snap/firefox/current/usr/lib/firefox
LD_LIBRARY_PATH=$F:/snap/firefox/current/usr/lib/x86_64-linux-gnu:/snap/gnome-46-2404/current/usr/lib/x86_64-linux-gnu \
MOZ_DISABLE_RDD_SANDBOX=1 MOZ_DISABLE_CONTENT_SANDBOX=1 MOZ_HEADLESS_WIDTH=1440 MOZ_HEADLESS_HEIGHT=1000 \
taskset -c 16-19 nice -n 10 $F/firefox --headless --marionette --no-remote -profile "$1" > "$2" 2>&1 &
echo $! > "$1/ff.pid"
