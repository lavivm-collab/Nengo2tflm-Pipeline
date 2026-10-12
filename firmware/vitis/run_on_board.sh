#!/bin/bash
# Runs one of the accelerator apps on the board and keeps its UART output.
#
#   source claude/vitis_test/env.sh          # xsct environment, NENGO_WS etc.
#   ./run_on_board.sh nengo_run_tflm_app.tcl  uart_tflm.log  [timeout_seconds]
#   ./run_on_board.sh nengo_run_board_test.tcl uart_board_test.log 300
#
# Needs the board in JTAG boot mode (SW3 both ON) and powered, the JTAG/UART pod attached to the VM. Starts its own
# hw_server and UART capture and stops them again when the program prints its RESULT: PASS / RESULT: FAIL line,
# or after the timeout; the user own Vitis can then start its hw_server on :3121.
RUN_TCL=${1:?run script (nengo_run_*.tcl)}
LOG=${2:?uart log file}
TIMEOUT=${3:-900}
HERE=$(cd "$(dirname "$0")" && pwd)
TTY=${TTY:-/dev/ttyUSB1}
[ -e "$TTY" ] || { echo "no $TTY: the JTAG/UART pod is not attached to the VM"; exit 2; }

stty -F "$TTY" 115200 cs8 -cstopb -parenb raw -echo
: > "$LOG"
cat "$TTY" >> "$LOG" &
CAT=$!
if ! pgrep -x hw_server >/dev/null; then
  setsid nohup hw_server -s tcp::3121 >/tmp/hw_server_claude.log 2>&1 &
  HWS=$!
  sleep 3
fi
xsct "$HERE/$RUN_TCL"
echo "program started, waiting for the result on the UART (up to ${TIMEOUT}s)..."
for ((t = 0; t < TIMEOUT; t += 5)); do
  if grep -qE "^RESULT: (PASS|FAIL)" "$LOG" 2>/dev/null; then break; fi
  sleep 5
done
sleep 3
kill "$CAT" 2>/dev/null
[ -n "$HWS" ] && kill "$HWS" 2>/dev/null
echo "UART log: $LOG"
grep -E "^RESULT:" "$LOG" || echo "no result line yet (timeout?)"
