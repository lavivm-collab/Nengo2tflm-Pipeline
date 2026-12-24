# Runs the TFLM verification app on the Ultra96-V2 over JTAG. Same launch sequence as run_snn_verify_mb.tcl (which is the
# sequence Vitis itself generates for MicroBlaze apps in this design): program the FPGA, run the FSBL on A53 #0 so the
# PS (clocks, DDR) is up, then load the ELF on the MicroBlaze and start it.
#
# Needs: board in JTAG boot mode (SW3 both ON), the JTAG/UART pod attached to the VM, hw_server on :3121.
# The program prints on the PS UART (115200 8N1, /dev/ttyUSB1 on the VM): capture it with `cat /dev/ttyUSB1 > log`.
#
#   export NENGO_WS=<workspace dir>
#   xsct nengo_run_tflm_app.tcl
set ws $::env(NENGO_WS)
set plat $ws/lif_platform/export/lif_platform
set xsa [lindex [glob $plat/hw/*.xsa] 0]
set bit [lindex [glob $ws/accel_hybrid_verify/_ide/bitstream/*.bit] 0]
set elf $ws/accel_hybrid_verify/Debug/accel_hybrid_verify.elf
puts "XSA $xsa\nBIT $bit\nELF $elf"

connect -url tcp:127.0.0.1:3121
source /xilinx/Vitis/2022.2/scripts/vitis/util/zynqmp_utils.tcl

targets -set -nocase -filter {name =~ "APU*"}
rst -system
after 3000

# the JTAG chain itself, which is what `fpga` programs through (after the reset both the PS TAP
# and the PSU show up at level 0, so name the chain's root)
targets -set -filter {level==0 && name =~ "PS TAP"}
fpga -file $bit

targets -set -nocase -filter {name =~ "APU*"}
loadhw -hw $xsa -mem-ranges [list {0x80000000 0xbfffffff} {0x400000000 0x5ffffffff} {0x1000000000 0x7fffffffff}] -regs
configparams force-mem-access 1

# FSBL on A53 #0 initialises the PS; wait for it to reach its exit function
targets -set -nocase -filter {name =~ "*A53*#0"}
rst -processor
dow $plat/sw/lif_platform/boot/fsbl.elf
set fsbl_exit [bpadd -addr &XFsbl_Exit]
con -block -timeout 60
bpremove $fsbl_exit

# hand over to the MicroBlaze in the fabric
configparams mdm-detect-bscan-mask 2
targets -set -nocase -filter {name =~ "*microblaze*#0" && bscan=="USER2"}
rst -processor
dow $elf
configparams force-mem-access 0
targets -set -nocase -filter {name =~ "*microblaze*#0" && bscan=="USER2"}
con
