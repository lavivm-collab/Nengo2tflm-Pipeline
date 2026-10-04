# Creates the MicroBlaze app that checks the custom-op kernels against Nengo.
#
# Run from vitis_scripts, in a workspace where the MicroBlaze platform `tfliteAccel` already exists
# (create_platform.tcl). Modeled on create_tflm_sine_app.tcl: MicroBlaze is the CPU the other apps
# in this repo are built for, so the real lstm_accel / platform_files sources (which call
# microblaze_flush_dcache) are used as they are - no stubs or guards are needed here.
set AppSrcDir [file join [file dirname [pwd]] app_sources]
set FwDir $AppSrcDir/snn_firmware

platform active {tfliteAccel}

app create -name {snn_verify_mb} -platform {tfliteAccel} -proc {microblaze_0} -os {standalone} -template {Empty Application (C++)} -lang {C++}

importsources -name {snn_verify_mb} -path $AppSrcDir/tensorflow_lite_v2_12 -target-path tensorflow_lite_v2_12 -soft-link
importsources -name {snn_verify_mb} -path $AppSrcDir/tflm_sine/lscript.ld -linker-script
importsources -name {snn_verify_mb} -path $FwDir/verify_app -soft-link
importsources -name {snn_verify_mb} -path $FwDir/snn_kernels -soft-link
importsources -name {snn_verify_mb} -path $AppSrcDir/timer_files -soft-link
importsources -name {snn_verify_mb} -path $AppSrcDir/platform_files -soft-link
importsources -name {snn_verify_mb} -path $AppSrcDir/lstm_accel -soft-link

# generated/ holds two_neurons_ref_data.h; it is only #included, so it is not imported into the project
app config -name {snn_verify_mb} -add include-path $FwDir/snn_kernels
app config -name {snn_verify_mb} -add include-path $FwDir/generated
app config -name {snn_verify_mb} -add include-path $AppSrcDir/timer_files
app config -name {snn_verify_mb} -add include-path $AppSrcDir/platform_files
app config -name {snn_verify_mb} -add include-path $AppSrcDir/lstm_accel
app config -name {snn_verify_mb} -add include-path $AppSrcDir/tensorflow_lite_v2_12
app config -name {snn_verify_mb} -add include-path $AppSrcDir/tensorflow_lite_v2_12/third_party/flatbuffers/include
app config -name {snn_verify_mb} -add include-path $AppSrcDir/tensorflow_lite_v2_12/third_party/gemmlowp
app config -name {snn_verify_mb} -add include-path $AppSrcDir/tensorflow_lite_v2_12/third_party/ruy
app config -name {snn_verify_mb} -add include-path $AppSrcDir/tensorflow_lite_v2_12/third_party/kissfft
