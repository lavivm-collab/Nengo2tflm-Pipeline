# C synthesis + RTL co-simulation of the accelerator core against Nengo, headless:
#
#   source /xilinx/Vitis_HLS/2022.2/settings64.sh
#   cd <dir with lif_accel.cpp, lif_accel_tb.cpp, accel_cases.h and accel_cases_f32.h>
#   vitis_hls -f run_cosim.tcl                     # reference: Nengo in float64
#   ACCEL_REF=f32 vitis_hls -f run_cosim.tcl       # reference: Nengo in float32
#
# Co-simulation runs the SYNTHESIZED RTL (the hardware floating-point cores, not the software
# expm1/log1p of the C simulation) under the same testbench, which decides pass or fail. It is slow:
# one RTL simulation call per timestep.
#   ACCEL_STEPS=150 vitis_hls -f run_cosim.tcl     # only the first 150 timesteps of each case (quick)
set extra ""
if {[info exists ::env(ACCEL_REF)] && $::env(ACCEL_REF) eq "f32"} { set extra "-DACCEL_FLOAT32_REF" }
if {[info exists ::env(ACCEL_STEPS)]} { append extra " -DACCEL_MAX_STEPS=$::env(ACCEL_STEPS)" }
# ACCEL_EXTRA passes extra testbench flags, e.g. "-DACCEL_DEBUG -DACCEL_MAX_CASES=1"
if {[info exists ::env(ACCEL_EXTRA)]} { append extra " $::env(ACCEL_EXTRA)" }
open_project -reset cosim_proj
set_top lif_accel
add_files lif_accel.cpp -cflags "-DENABLE_PES=0"
add_files -tb lif_accel_tb.cpp -cflags "-DENABLE_PES=0 $extra -I[pwd]"
add_files -tb accel_cases.h
add_files -tb accel_cases_f32.h
open_solution -reset sol -flow_target vivado
set_part {xczu3eg-sbva484-1-e}
create_clock -period 10
csynth_design
cosim_design -rtl verilog -tool xsim
exit
