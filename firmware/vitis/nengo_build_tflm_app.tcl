# Builds the TFLM verification app in the workspace created by nengo_setup_workspace.tcl, headless:
#
#   export NENGO_WS=<workspace dir>
#   xsct nengo_build_tflm_app.tcl
#
# Serial on purpose (no MAKEFLAGS=-j): see build_snn_verify_mb.tcl. Result: <workspace>/accel_tflm_verify/Debug/accel_tflm_verify.elf
setws $::env(NENGO_WS)
app build -name accel_tflm_verify
