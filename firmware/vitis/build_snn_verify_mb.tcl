# Build the app created by setup_mb_workspace.tcl, headless:
#
#   source /xilinx/Vitis/2022.2/settings64.sh
#   export DISPLAY=:0 XAUTHORITY=...
#   xsct build_snn_verify_mb.tcl
#
# Do NOT set MAKEFLAGS=-j: opening a workspace makes Eclipse rebuild any out-of-date platform, and
# Xilinx's BSP library makefiles race under parallel make (ar runs before the object it archives
# exists). The app builds fine serially; inside the IDE you can enable parallel build for the app
# project only (Properties > C/C++ Build > Behavior).
#
# Result: <workspace>/snn_verify_mb/Debug/snn_verify_mb.elf
set vitis $env(HOME)/Desktop/LiteRT/Vitis

setws $vitis/vitis_workspace
app build -name snn_verify_mb
