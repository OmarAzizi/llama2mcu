#!/bin/bash
# Flash a benchmark build, capture one run, and check its tokens against ref_dir.
# The run is rejected unless the firmware reports the build name of <build_dir>.
# usage: tools/bench.sh <build_dir> [ref_dir] [seconds]
set -uo pipefail
cd "$(dirname "$0")/.."
NAME=$(basename "$1")
mkdir -p build/log results
exec 9> build/board.lock && flock 9   # one job on the board at a time
tools/flash.sh "$1" > "build/log/flash_$NAME.log" 2>&1 || { echo "UPLOAD FAILED: $NAME"; tail -3 "build/log/flash_$NAME.log"; exit 1; }
tools/monitor.sh "${3:-75}" END > "results/$NAME.txt.tmp"
if ! grep -q "^BEGIN .*build=$NAME\b" "results/$NAME.txt.tmp"; then
    echo "WRONG BUILD ON BOARD for $NAME: $(grep -m1 '^BEGIN' "results/$NAME.txt.tmp")"; exit 1
fi
mv "results/$NAME.txt.tmp" "results/$NAME.txt"
grep -E "HASH|PROF " "results/$NAME.txt"
python3 tools/check_board.py "results/$NAME.txt" "${2:-ref}"
