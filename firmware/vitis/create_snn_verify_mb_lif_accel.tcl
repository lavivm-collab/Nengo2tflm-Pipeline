# Creates the MicroBlaze software project `snn_verify_mb_lif_accel` in ~/Desktop/LiteRT_nengo/vitis_workspace.
#
# The app checks the fused LIFEnsembleAccel op on the board: for every network in fused_cases.h it replays Nengo's input through
# the software kernel and through the accelerator core (hardware backend) and compares both with Nengo (firmware/accel_verify_app).
#
# Run it headless (close any Vitis IDE that has this workspace open, it locks it):
#
#   source /xilinx/Vitis/2022.2/settings64.sh
#   export DISPLAY=:0 XAUTHORITY=$(ls /run/user/1000/.mutter-Xwaylandauth.* | head -1)
#   xsct ~/Desktop/LiteRT_nengo/vitis_scripts/create_snn_verify_mb_lif_accel.tcl
#
# or inside a running Vitis IDE, in its XSCT console:   source ~/Desktop/LiteRT_nengo/vitis_scripts/create_snn_verify_mb_lif_accel.tcl
#
# Then build with   xsct build_snn_verify_mb_lif_accel.tcl   (or Build in the IDE; do NOT use make -j, see build_snn_verify_mb.tcl).
# Result: <workspace>/snn_verify_mb_lif_accel/Debug/snn_verify_mb_lif_accel.elf
#
# Everything is a soft link to the source folders, so editing the firmware and pressing Build is enough. The paths below can be
# overridden with environment variables (SNN_WS, SNN_XSA, SNN_FW, SNN_APP_SOURCES).
set home $env(HOME)
set nengo $home/Desktop/LiteRT_nengo

proc env_or {name default} {
    if {[info exists ::env($name)]} { return $::env($name) }
    return $default
}

# the workspace and the hardware: our own folder, and the XSA exported from the Vivado project that has the lif_accel core
set ws   [env_or SNN_WS  $nengo/vitis_workspace]
set xsa  [env_or SNN_XSA $nengo/vivado_project_nengo/tflm_vivado/microblaze_w_litertaccel_lifaccel.xsa]
# our firmware sources (a copy of this repo's firmware/ folder) and the original project's TFLM tree + board support files
set fw   [env_or SNN_FW  $nengo/claude/firmware]
set src  [env_or SNN_APP_SOURCES $home/Desktop/LiteRT/Vitis/app_sources]
# linker script that puts code and data in the PS DDR (the MicroBlaze's local memory is only a few KB)
set lscript $src/tflm_sine/lscript.ld

set plat snn_lif_accel_platform
set app  snn_verify_mb_lif_accel

foreach f [list $xsa $fw/accel_verify_app/main.cc $fw/snn_kernels $fw/generated/fused_cases.h $fw/generated/lif_accel_regs.h \
                $src/tensorflow_lite_v2_12 $src/timer_files $src/platform_files $lscript] {
    if {![file exists $f]} { error "missing: $f" }
}

file mkdir $ws
setws $ws

# --- platform: BSP for the soft MicroBlaze from the exported hardware, plus the FSBL the A53 runs once to set up clocks and DDR
if {[catch {platform active $plat}]} {
    platform create -name $plat -hw $xsa -proc {microblaze_0} -os {standalone} -fsbl-target {psu_cortexa53_0}
    bsp config stdin  "psu_uart_1"
    bsp config stdout "psu_uart_1"
    bsp regenerate
    platform generate
} else {
    puts "platform $plat already exists in $ws, reusing it"
}
platform active $plat

# --- the application
app create -name $app -platform $plat -proc {microblaze_0} -os {standalone} -template {Empty Application (C++)} -lang {C++}

importsources -name $app -path $src/tensorflow_lite_v2_12 -target-path tensorflow_lite_v2_12 -soft-link
importsources -name $app -path $lscript -linker-script
importsources -name $app -path $fw/accel_verify_app -soft-link        ;# main.cc
importsources -name $app -path $fw/snn_kernels      -soft-link        ;# snn_math.h, LIF/synapse kernels, lif_ensemble_accel.cc, accel_bus.h
importsources -name $app -path $src/timer_files     -soft-link        ;# hardware timer driver (timer_rst/start/stop/report)
importsources -name $app -path $src/platform_files  -soft-link        ;# platform.c/.h: UART init
importsources -name $app -path $fw/vitis/stubs      -soft-link        ;# LSTMAccel.h: this design has no LSTM accelerator

# generated/ (fused_cases.h, lif_accel_regs.h) is only #included, so it is not imported into the project
app config -name $app -add include-path $fw/snn_kernels
app config -name $app -add include-path $fw/generated
app config -name $app -add include-path $fw/vitis/stubs
app config -name $app -add include-path $src/timer_files
app config -name $app -add include-path $src/platform_files
app config -name $app -add include-path $src/tensorflow_lite_v2_12
app config -name $app -add include-path $src/tensorflow_lite_v2_12/third_party/flatbuffers/include
app config -name $app -add include-path $src/tensorflow_lite_v2_12/third_party/gemmlowp
app config -name $app -add include-path $src/tensorflow_lite_v2_12/third_party/ruy
app config -name $app -add include-path $src/tensorflow_lite_v2_12/third_party/kissfft
# compile in the hardware backend of the kernel (the one that drives the accelerator core over AXI-Lite)
app config -name $app -add define-compiler-symbols SNN_WITH_ACCEL_HW

puts "created $app in $ws (platform $plat from [file tail $xsa])"
