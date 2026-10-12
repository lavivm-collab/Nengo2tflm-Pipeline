# Creates the Vitis HLS project for the LIF accelerator core from a script, without the GUI wizard (which is very slow
# on the VM). Same choices as the wizard: project lif_accel, top function lif_accel, part xczu3eg-sbva484-1-e, 10 ns clock.
#
#   source /xilinx/Vitis_HLS/2022.2/settings64.sh
#   cd ~/Desktop/LiteRT_nengo/HLS_nengo        # the folder that holds sources/ ; the project is created here as lif_accel/
#   vitis_hls -f create_hls_project.tcl
#
# Afterwards open it in the GUI (File > Open Project, or `vitis_hls -p lif_accel`) and click through C Simulation,
# C Synthesis and Export RTL, or run run_csim.tcl / run_export.tcl for the same thing headless.
#
# The big generated headers (accel_cases.h, accel_cases_f32.h) are NOT added as project files: they are only #included
# by the testbench, found through -I. That keeps the GUI's code indexer from parsing two 1.2 MB files for nothing.
set src [file normalize [file join [pwd] sources]]
open_project -reset lif_accel
set_top lif_accel
add_files $src/lif_accel.cpp -cflags "-DENABLE_PES=0"
add_files -tb $src/lif_accel_tb.cpp -cflags "-DENABLE_PES=0 -I$src"
open_solution -reset "LifAccel" -flow_target vivado
set_part {xczu3eg-sbva484-1-e}
create_clock -period 10 -name default
exit
