# Runs the verification app on the board over JTAG. This is the launch sequence Vitis itself
# generated for the other MicroBlaze apps in this design (their _ide/scripts/systemdebugger_*.tcl):
# program the FPGA, run the FSBL on the A53 so the PS (clocks, DDR) is initialised, then load the
# ELF onto the MicroBlaze and start it.
#
# Needs: board in JTAG boot mode (SW3 both ON), JTAG/UART pod connected, hw_server on :3121
# (Vitis starts one). Output appears on the PS UART (psu_uart_1, 115200 8N1); the device is
# /dev/ttyUSB1 on the VM when the pod is attached.
#
#   xsct% source run_snn_verify_mb.tcl
set vitis $env(HOME)/Desktop/LiteRT/Vitis
set ws $vitis/vitis_workspace
set plat $ws/tfliteAccel/export/tfliteAccel
set bit [lindex [glob $ws/snn_verify_mb/_ide/bitstream/*.bit] 0]
set elf $ws/snn_verify_mb/Debug/snn_verify_mb.elf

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
loadhw -hw $plat/hw/tflmAccel.xsa -mem-ranges [list {0x80000000 0xbfffffff} {0x400000000 0x5ffffffff} {0x1000000000 0x7fffffffff}] -regs
configparams force-mem-access 1

# FSBL on A53 #0 initialises the PS; wait for it to reach its exit function
targets -set -nocase -filter {name =~ "*A53*#0"}
rst -processor
dow $plat/sw/tfliteAccel/boot/fsbl.elf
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
