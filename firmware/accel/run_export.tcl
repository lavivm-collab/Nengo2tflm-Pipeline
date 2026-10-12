# C synthesis + Export RTL (IP Catalog) of the accelerator core, headless:
#
#   source /xilinx/Vitis_HLS/2022.2/settings64.sh
#   cd <dir with lif_accel.cpp>
#   vitis_hls -f run_export.tcl        # writes ip_export/lif_accel_ip.zip (inference build, ENABLE_PES=0)
#
# The zip is what Vivado adds to its IP repository (unzip it into the project's IP folder).
open_project -reset export_proj
set_top lif_accel
add_files lif_accel.cpp -cflags "-DENABLE_PES=0"
open_solution -reset sol -flow_target vivado
set_part {xczu3eg-sbva484-1-e}
create_clock -period 10
csynth_design
file mkdir ip_export
export_design -rtl verilog -format ip_catalog -display_name "Nengo LIF ensemble core" -description "LIF ensemble (encode, LIF, decode, synapse) driven over AXI-Lite; inference build, ENABLE_PES=0" -version 1.0 -output [file join [pwd] ip_export lif_accel_ip.zip]
exit
