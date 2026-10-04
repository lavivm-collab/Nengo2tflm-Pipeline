# Phase 1 (serial): create a workspace with the MicroBlaze platform and the verification app,
# without a running Vitis IDE having to share it:
#
#   source /xilinx/Vitis/2022.2/settings64.sh
#   export DISPLAY=:0 XAUTHORITY=...    # xsct needs an X display; Xvfb is not installed on the VM
#   xsct setup_mb_workspace.tcl         # do NOT set MAKEFLAGS=-j here
#
# Platform generation also builds the FSBL's BSP, whose library makefiles are not safe under
# parallel make (ar runs before the object it archives exists). Parallelism is only for phase 2.
set vitis $env(HOME)/Desktop/LiteRT/Vitis

setws $vitis/vitis_workspace_mb
cd $vitis/vitis_scripts

source ./create_platform.tcl
source ./create_snn_verify_mb_app.tcl
