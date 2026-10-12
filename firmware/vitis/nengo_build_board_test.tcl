# Builds the board-test app in the workspace created by nengo_setup_workspace.tcl, headless:
#
#   export NENGO_WS=<workspace dir>
#   xsct nengo_build_board_test.tcl
#
# Serial on purpose (no MAKEFLAGS=-j): see build_snn_verify_mb.tcl. Result: <workspace>/accel_board_test/Debug/accel_board_test.elf
setws $::env(NENGO_WS)
app build -name accel_board_test
