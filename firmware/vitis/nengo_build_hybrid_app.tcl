# Builds the hybrid verification app created by nengo_setup_hybrid_app.tcl, headless:
#
#   export NENGO_WS=<workspace dir>
#   xsct nengo_build_hybrid_app.tcl
#
# Result: <workspace>/accel_hybrid_verify/Debug/accel_hybrid_verify.elf
setws $::env(NENGO_WS)
app build -name accel_hybrid_verify
