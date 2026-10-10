# C-simulation of the accelerator core against Nengo, headless:
#
#   source /xilinx/Vitis_HLS/2022.2/settings64.sh
#   cd <dir with network.cpp, network_tb.cpp and accel_cases.h>
#   vitis_hls -f run_csim.tcl                  (ENABLE_PES defaults to 0; PES=1 is not covered)
#
# The same files can be added to a Vitis HLS GUI project (network.cpp as source, network_tb.cpp as
# testbench, accel_cases.h next to them) and run with "Run C Simulation".
open_project -reset csim_proj
set_top my_network
add_files network.cpp -cflags "-DENABLE_PES=0"
add_files -tb network_tb.cpp -cflags "-DENABLE_PES=0 -I[pwd]"
add_files -tb accel_cases.h
open_solution -reset sol -flow_target vivado
set_part {xczu3eg-sbva484-1-e}
create_clock -period 10
csim_design
exit
