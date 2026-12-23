#!/bin/sh
# Print the sketch's Serial output (the board's arduino-router serves it on its
# local port 7500) for up to N seconds, or until a line starts with stop_text.
# usage: tools/monitor.sh [seconds] [stop_text]
cd "$(dirname "$0")/.."
ADB=$(find third_party/wintools -name adb.exe | head -1)
# the time limit and stop test run on the board: adb.exe does not notice a closed pipe
timeout $((${1:-10} + 10)) "$ADB" exec-out "python3 -u -c '
import socket,sys,time
end=time.time()+float(sys.argv[1]); stop=(\"\n\"+sys.argv[2]).encode() if len(sys.argv)>2 and sys.argv[2] else None
s=socket.create_connection((\"127.0.0.1\",7500)); seen=b\"\n\"
while time.time()<end:
    s.settimeout(max(0.1,end-time.time()))
    try: d=s.recv(4096)
    except OSError: break
    if not d: break
    sys.stdout.buffer.write(d); sys.stdout.buffer.flush()
    seen=(seen+d)[-8192:]
    if stop and stop in seen and b\"\n\" in seen[seen.index(stop)+len(stop):]: break
' ${1:-10} '${2:-}'" </dev/null | stdbuf -o0 tr -d '\r'
