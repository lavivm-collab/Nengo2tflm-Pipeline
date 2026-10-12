# Creates the Vitis workspace for the LIF accelerator work: a MicroBlaze platform from the exported hardware (XSA)
# and the board-test app that drives the core. Headless:
#
#   source /xilinx/Vitis/2022.2/settings64.sh
#   export DISPLAY=:0 XAUTHORITY=...             # xsct needs an X display, see the notes in setup_mb_workspace.tcl
#   export NENGO_XSA=<exported .xsa>             # e.g. .../vivado_project_nengo/tflmAccel_nengo_rehearsal.xsa
#   export NENGO_WS=<new workspace dir>          # e.g. ~/Desktop/LiteRT_nengo/vitis_workspace
#   export NENGO_FW=<copy of this repo's firmware/ on the VM>
#   export NENGO_LSCRIPT=<linker script that places the program in DDR>   # the tflm_sine one from the LiteRT repo
#   export NENGO_TFLM_SRC=<.../LiteRT/Vitis/app_sources>   # platform_files (platform.c/.h: UART init) of the original project
#   xsct nengo_setup_workspace.tcl               # close any Vitis IDE on that workspace first: it locks it
#
# The linker script is needed because the MicroBlaze's local memory is only a few KB; this one puts code and data in
# the PS DDR, as the other apps of the original project do.
set ws $::env(NENGO_WS)
set xsa $::env(NENGO_XSA)
set fw $::env(NENGO_FW)
set lscript $::env(NENGO_LSCRIPT)
set src $::env(NENGO_TFLM_SRC)

file mkdir $ws
setws $ws

# the platform: BSP for the soft MicroBlaze, plus the FSBL that the A53 runs once to initialise clocks and DDR
platform create -name {lif_platform} -hw $xsa -proc {microblaze_0} -os {standalone} -fsbl-target {psu_cortexa53_0}
bsp config stdin "psu_uart_1"
bsp config stdout "psu_uart_1"
bsp regenerate
platform generate

# the app: sources are soft-linked from the firmware copy, so editing them there is enough before a rebuild
app create -name {accel_board_test} -platform {lif_platform} -proc {microblaze_0} -os {standalone} -template {Empty Application (C++)} -lang {C++}
importsources -name {accel_board_test} -path $fw/accel/board_test -soft-link
importsources -name {accel_board_test} -path $lscript -linker-script
importsources -name {accel_board_test} -path $src/platform_files -soft-link
app config -name {accel_board_test} -add include-path $src/platform_files
# generated headers (accel_cases.h, lif_accel_regs.h) are only #included
app config -name {accel_board_test} -add include-path $fw/generated
