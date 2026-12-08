# C synthesis + RTL co-simulation of the core's recurrent (feedback) path against Nengo, headless:
#
#   source /xilinx/Vitis_HLS/2022.2/settings64.sh
#   cd <dir with lif_accel.cpp, lif_accel_fb_tb.cpp, accel_cases.h and accel_cases_f32.h>
#   ACCEL_STEPS=200 vitis_hls -f run_cosim_fb.tcl
#
# Runs the testbench's short mode (-DACCEL_FB_QUICK): the recurrent networks against Nengo, first ACCEL_STEPS steps.
set steps 200
if {[info exists ::env(ACCEL_STEPS)]} { set steps $::env(ACCEL_STEPS) }
set extra "-DACCEL_FB_QUICK -DACCEL_MAX_STEPS=$steps"
if {[info exists ::env(ACCEL_REF)] && $::env(ACCEL_REF) eq "f32"} { append extra " -DACCEL_FLOAT32_REF" }
open_project -reset cosim_fb_proj
set_top lif_accel
add_files lif_accel.cpp -cflags "-DENABLE_PES=0"
add_files -tb lif_accel_fb_tb.cpp -cflags "-DENABLE_PES=0 $extra -I[pwd]"
add_files -tb accel_cases.h
add_files -tb accel_cases_f32.h
open_solution -reset sol -flow_target vivado
set_part {xczu3eg-sbva484-1-e}
create_clock -period 10
csynth_design
cosim_design -rtl verilog -tool xsim
exit
