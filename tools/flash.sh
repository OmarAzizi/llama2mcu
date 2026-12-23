#!/bin/bash
# Flash a built sketch to the UNO Q from WSL with Arduino's Windows upload tools
# (adb.exe and remoteocd.exe), as the arduino:zephyr core's upload recipe does.
# Retries a stalled upload once.
# usage: tools/flash.sh <build_dir>
set -euo pipefail
cd "$(dirname "$0")/.."
CORE=$HOME/.arduino15/packages/arduino/hardware/zephyr/1.1.0
VARIANT=arduino_uno_q_stm32u585xx
ADB=$(find third_party/wintools -name adb.exe | head -1)
OCD=$(find third_party/wintools -name remoteocd.exe | head -1)
# static builds upload the raw image, dynamic ones the ELF; the loader rejects the wrong one
case "$1" in
  *static*) SKETCH=$(ls "$1"/*.bin-zsk.bin | head -1) ;;
  *)        SKETCH=$(ls "$1"/*.elf-zsk.bin | head -1) ;;
esac
SERIAL=${SERIAL:-$("$ADB" devices | tr -d '\r' | awk '$2=="device"{print $1; exit}')}
[ -n "$SERIAL" ] || { echo "no board found by adb"; exit 1; }
echo "flashing $SKETCH to $SERIAL"
for attempt in 1 2; do
    if timeout 100 "$OCD" upload --adb-path "$(wslpath -w "$ADB")" -s "$SERIAL" \
        -f "$(wslpath -w "$CORE/variants/$VARIANT/flash_sketch.cfg")" \
        "$(wslpath -w "$CORE/firmwares/zephyr-$VARIANT.elf")" "$(wslpath -w "$SKETCH")" 2>&1 | tr -d '\r' \
        | tee /dev/stderr | grep -q "shutdown command invoked"; then
        exit 0
    fi
    echo "upload attempt $attempt did not finish"
    (cd /mnt/c && taskkill.exe /IM remoteocd.exe /F > /dev/null 2>&1) || true
    sleep 3
done
exit 1
