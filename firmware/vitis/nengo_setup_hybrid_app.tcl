# Adds the hybrid verification app (firmware/hybrid_verify_app) to the workspace made by nengo_setup_workspace.tcl and
# builds it, headless. Same environment variables as nengo_setup_tflm_app.tcl. firmware/generated must hold
# hybrid_cases.h (src/make_hybrid_reference_data.py --board) and lif_accel_regs.h.
#
#   xsct nengo_setup_hybrid_app.tcl     # close any Vitis IDE on the workspace first
set ws $::env(NENGO_WS)
set fw $::env(NENGO_FW)
set lscript $::env(NENGO_LSCRIPT)
set src $::env(NENGO_TFLM_SRC)
set app accel_hybrid_verify

setws $ws
platform active {lif_platform}
app create -name $app -platform {lif_platform} -proc {microblaze_0} -os {standalone} -template {Empty Application (C++)} -lang {C++}

importsources -name $app -path $src/tensorflow_lite_v2_12 -target-path tensorflow_lite_v2_12 -soft-link
importsources -name $app -path $lscript -linker-script
importsources -name $app -path $fw/hybrid_verify_app -soft-link
importsources -name $app -path $fw/snn_kernels -soft-link
importsources -name $app -path $src/timer_files -soft-link
importsources -name $app -path $src/platform_files -soft-link
importsources -name $app -path $fw/vitis/stubs -soft-link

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
app config -name $app -add define-compiler-symbols SNN_WITH_ACCEL_HW
# build it with nengo_build_hybrid_app.tcl, in a separate xsct session (a build in this one finds the workspace locked)
