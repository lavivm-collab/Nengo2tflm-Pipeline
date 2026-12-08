# Builds the loop verification app created by nengo_setup_loop_app.tcl, headless:
#
#   export NENGO_WS=<workspace dir>
#   xsct nengo_build_loop_app.tcl
#
# Result: <workspace>/accel_loop_verify/Debug/accel_loop_verify.elf
setws $::env(NENGO_WS)
app build -name accel_loop_verify
