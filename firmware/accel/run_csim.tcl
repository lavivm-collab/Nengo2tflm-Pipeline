# C-simulation of the accelerator core against Nengo, headless:
#
#   source /xilinx/Vitis_HLS/2022.2/settings64.sh
#   cd <dir with lif_accel.cpp, lif_accel_tb.cpp, accel_cases.h and accel_cases_f32.h>
#   vitis_hls -f run_csim.tcl                      # reference: Nengo in float64 (accel_cases.h)
#   ACCEL_REF=f32 vitis_hls -f run_csim.tcl        # reference: Nengo in float32 (accel_cases_f32.h)
#
# (PES is off, ENABLE_PES=0; the PES=1 build is not covered.) The same files can be added to a
# Vitis HLS GUI project (lif_accel.cpp as source, lif_accel_tb.cpp as testbench, the headers next to
# them; add -DACCEL_FLOAT32_REF to the testbench flags for the float32 reference).
set extra ""
if {[info exists ::env(ACCEL_REF)] && $::env(ACCEL_REF) eq "f32"} { set extra "-DACCEL_FLOAT32_REF" }
open_project -reset csim_proj
set_top lif_accel
add_files lif_accel.cpp -cflags "-DENABLE_PES=0"
add_files -tb lif_accel_tb.cpp -cflags "-DENABLE_PES=0 $extra -I[pwd]"
add_files -tb accel_cases.h
add_files -tb accel_cases_f32.h
open_solution -reset sol -flow_target vivado
set_part {xczu3eg-sbva484-1-e}
create_clock -period 10
csim_design
exit
