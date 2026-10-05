# Add the MicroBlaze platform and the verification app to the main workspace, headless:
#
#   source /xilinx/Vitis/2022.2/settings64.sh
#   export DISPLAY=:0 XAUTHORITY=...    # xsct needs an X display; Xvfb is not installed on the VM
#   xsct setup_mb_workspace.tcl         # close the Vitis IDE first: it locks the workspace
#
# Inside a running Vitis IDE the same thing is, in its XSCT console:
#   cd <Vitis>/vitis_scripts
#   source ./create_platform.tcl
#   source ./create_snn_verify_mb_app.tcl
#
# Serial on purpose, see build_snn_verify_mb.tcl.
set vitis $env(HOME)/Desktop/LiteRT/Vitis

setws $vitis/vitis_workspace
cd $vitis/vitis_scripts

source ./create_platform.tcl
source ./create_snn_verify_mb_app.tcl
