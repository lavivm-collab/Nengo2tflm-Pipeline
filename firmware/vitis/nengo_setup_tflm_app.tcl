# Adds the TFLM verification app (accel_verify_app: LIFEnsembleAccel, software vs accelerator core vs Nengo) to the
# workspace made by nengo_setup_workspace.tcl. Headless, same environment variables as that script, plus
#
#   export NENGO_TFLM_SRC=<.../LiteRT/Vitis/app_sources>   # TFLM tree + timer/platform files of the original project
#
#   xsct nengo_setup_tflm_app.tcl     # close any Vitis IDE on the workspace first
#
# Like the original snn_verify_mb app, but for the platform made from our hardware, and without the LSTM accelerator
# driver (stub in stubs/LSTMAccel.h): the LIF-accelerator design has no LSTM core.
set ws $::env(NENGO_WS)
set fw $::env(NENGO_FW)
set lscript $::env(NENGO_LSCRIPT)
set src $::env(NENGO_TFLM_SRC)
set app accel_tflm_verify

setws $ws
platform active {lif_platform}
app create -name $app -platform {lif_platform} -proc {microblaze_0} -os {standalone} -template {Empty Application (C++)} -lang {C++}

importsources -name $app -path $src/tensorflow_lite_v2_12 -target-path tensorflow_lite_v2_12 -soft-link
importsources -name $app -path $lscript -linker-script
importsources -name $app -path $fw/accel_verify_app -soft-link
importsources -name $app -path $fw/snn_kernels -soft-link
importsources -name $app -path $src/timer_files -soft-link
importsources -name $app -path $src/platform_files -soft-link
importsources -name $app -path $fw/vitis/stubs -soft-link

# generated/ holds fused_cases.h and lif_accel_regs.h; they are only #included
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
# the kernel's hardware backend (accelerator core) is compiled in only for the board
app config -name $app -add define-compiler-symbols SNN_WITH_ACCEL_HW
