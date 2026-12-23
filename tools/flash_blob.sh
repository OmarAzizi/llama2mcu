#!/bin/bash
# Write raw files into the STM32's spare flash with the OpenOCD on the board's
# Linux side, then verify them.
#
# usage: tools/flash_blob.sh [--verify] <file> <address> [<file> <address> ...]
#        --verify  compare only, write nothing
#
# Accepts only addresses outside Arduino's loader and sketch slot:
#   0x08042000..0x08100000  behind the loader, and the boot animation area
#   0x081C0000..0x08200000  the storage area
# Runs detached on the board (log: /tmp/spare/log.txt) so a dropped USB
# connection cannot stop a write halfway.
set -euo pipefail
cd "$(dirname "$0")/.."
ADB=$(find third_party/wintools -name adb.exe | head -1)
WRITE=1
if [ "${1:-}" = "--verify" ]; then WRITE=0; shift; fi
[ $# -ge 2 ] && [ $(($# % 2)) -eq 0 ] || { sed -n '2,12p' "$0"; exit 2; }
exec 9> build/board.lock && flock 9
CMDS="reset_config srst_only srst_nogate srst_push_pull connect_assert_srst; init; reset halt"
"$ADB" shell 'rm -rf /tmp/spare && mkdir -p /tmp/spare' < /dev/null
while [ $# -gt 0 ]; do
    f=$1; a=$(($2)); size=$(stat -c %s "$f"); end=$((a + size)); shift 2
    if ! { [ $a -ge $((0x08042000)) ] && [ $end -le $((0x08100000)) ]; } &&
       ! { [ $a -ge $((0x081C0000)) ] && [ $end -le $((0x08200000)) ]; }; then
        printf 'refusing %s: 0x%08X..0x%08X is not inside a spare area\n' "$f" $a $end; exit 1
    fi
    [ $((a % 8192)) -eq 0 ] || { echo "refusing $f: address must start on an 8 KB flash page"; exit 1; }
    "$ADB" push "$(wslpath -w "$f")" "/tmp/spare/$(basename "$f")" < /dev/null | tr -d '\r' | tail -1
    [ $WRITE -eq 0 ] || CMDS="$CMDS; flash write_image erase /tmp/spare/$(basename "$f") $(printf 0x%08X $a) bin"
    CMDS="$CMDS; verify_image /tmp/spare/$(basename "$f") $(printf 0x%08X $a) bin"
done
# same ending as the core's flash_sketch.cfg: restart the sketch and release the debugger
CMDS="$CMDS; reset halt; resume; sleep 100; mww 0x40036400 0xCAFFEEEE; mww 0xE000EDF0 0xA05F0000; shutdown"
"$ADB" shell "cd /opt/openocd && (nohup sh -c './bin/openocd -d2 -s . -s share/openocd/scripts -f openocd_gpiod.cfg -c \"$CMDS\"; echo BLOB_EXIT=\$?' > /tmp/spare/log.txt 2>&1 &)" < /dev/null
for i in $(seq 1 120); do
    sleep 3
    if "$ADB" shell 'grep -q BLOB_EXIT /tmp/spare/log.txt' < /dev/null; then break; fi
done
"$ADB" shell 'grep -E "wrote|verified|rror|fail|mismatch|BLOB_EXIT" /tmp/spare/log.txt' < /dev/null | tr -d '\r'
"$ADB" shell 'grep -q "BLOB_EXIT=0" /tmp/spare/log.txt' < /dev/null
