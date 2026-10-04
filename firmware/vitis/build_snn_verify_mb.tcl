# Phase 2: build the app created by setup_mb_workspace.tcl. The app's own makefile is
# dependency-correct, so this one can run in parallel:
#
#   source /xilinx/Vitis/2022.2/settings64.sh
#   export DISPLAY=:0 XAUTHORITY=...
#   MAKEFLAGS=-j8 xsct build_snn_verify_mb.tcl
#
# Result: <workspace>/snn_verify_mb/Debug/snn_verify_mb.elf
set vitis $env(HOME)/Desktop/LiteRT/Vitis

setws $vitis/vitis_workspace_mb
app build -name snn_verify_mb
