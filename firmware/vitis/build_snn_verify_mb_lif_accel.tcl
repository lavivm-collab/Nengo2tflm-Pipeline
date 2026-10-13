# Builds snn_verify_mb_lif_accel (created by create_snn_verify_mb_lif_accel.tcl), headless, serial (no make -j: see build_snn_verify_mb.tcl).
#   xsct build_snn_verify_mb_lif_accel.tcl
# Workspace: SNN_WS or ~/Desktop/LiteRT_nengo/vitis_workspace. Result: <workspace>/snn_verify_mb_lif_accel/Debug/snn_verify_mb_lif_accel.elf
if {[info exists ::env(SNN_WS)]} { set ws $::env(SNN_WS) } else { set ws $::env(HOME)/Desktop/LiteRT_nengo/vitis_workspace }
setws $ws
app build -name snn_verify_mb_lif_accel
