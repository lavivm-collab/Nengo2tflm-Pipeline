# Check of the Vivado project and the exported IP (read-only)

Done on 2026-10-13 on the project the user built by hand in `~/Desktop/LiteRT_nengo/vivado_project_nengo` and the IP they
exported from their own Vitis HLS project `~/Desktop/LiteRT_nengo/HLS_nengo`. Nothing in those folders was changed; the
checks only read them (script: `claude/scratch/check_user_ip.py` on the VM).

## The IP

| check | result |
|---|---|
| source their HLS project builds (`HLS_nengo/sources/lif_accel.cpp`) vs the core verified in C-sim and RTL co-sim | identical (md5 `ebec4f51…`) |
| top function in their project | `lif_accel` |
| their C synthesis (solution `LifAccel`) | BRAM18 64, DSP 66, FF 23,517, LUT 22,948 — same as my verified run |
| exported archive (`HLS_nengo/ip_export/export.zip`) vs the one inside the Vivado project (`proj_ips/LifAccel/export.zip`) | identical (md5 `2f687d23…`, 442,276 bytes) |
| RTL of their export vs my earlier export of the same core (renamed `my_network`→`lif_accel`) | 69 HDL files each; 60 byte-identical after the rename, 2 memory files (`.v`/`.dat` pairs) differ only in a truncated generated file name, and the other 7 have the same token count and differ only in compiler-numbered internal names (`tmp_11_reg` vs `tmp_64_reg`, truncated memory names) — i.e. the same design regenerated from a source that differs by names. (Not a formal equivalence proof; the proof is the identical source, the identical C-synthesis numbers, and the RTL co-simulation I ran on this source.) |
| IP identity | `xilinx.com:hls:lif_accel:1.0`; interfaces `s_axi_control` (slave, 64 KB), `m_axi_gmem` (master), `ap_clk`, `ap_rst_n`, `interrupt` |
| register map of their IP driver (`xlif_accel_hw.h`) vs the map the firmware was generated from | 40 registers each, 0 differences |

## The block design (`bd/design_1/hw_handoff/design_1.hwh`, written when the bitstream run started)

| view | address |
|---|---|
| MicroBlaze → `lif_accel_0` (`s_axi_control`) | `0xA0000000–0xA000FFFF` |
| MicroBlaze → PS DDR (`S_AXI_LPD`) | `0x00000000–0x7FFFFFFF` (the app's linker script uses `0x20000000…`) |
| core's master (`m_axi_gmem`) → PS DDR (`S_AXI_LPD`) | `0x00000000–0x7FFFFFFF` — the **same** addresses as the MicroBlaze sees, so a pointer the MicroBlaze writes into the core's `*_addr` registers is valid for the core |
| core's master → also | `lif_accel_0 0x80020000` (itself), `axi_bram_ctrl_0 0xA0040000`, `mdm_1`, timer, `tfliteAccel_0`, `intc` (not needed, harmless) |

## Implementation (`tflm_vivado.runs/impl_1`, bitstream written 01:36)

| | |
|---|---|
| timing | all constraints met: WNS **+1.376 ns**, TNS 0, WHS +0.010 ns, WPWS +2.000 ns |
| CLB LUTs | 49,379 of 70,560 (**69.98 %**; 46,747 as logic) |
| CLB registers | 47,010 of 141,120 (33.31 %) |
| Block RAM tiles | 44.5 of 216 (20.60 %) |
| DSPs | 241 of 360 (66.94 %) |
| bitstream | `design_1_wrapper.bit`, 5,568,788 bytes |
| the core alone (Vivado out-of-context synthesis, `design_1_lif_accel_0_1_synth_1`) | 15,705 LUT (22.3 %), 14,640 FF (10.4 %), 24 BRAM tiles (11.1 %), 76 DSP (21.1 %) — less LUT/FF/BRAM than the HLS estimate (22,948 / 23,517 / 32 tiles), more DSP (HLS: 66) |
| routing | 98,676 nets fully routed, 0 with routing errors |
| DRC (routed) | 582 findings, **0 errors**: only DSP-pipelining advisories on the float core (DPIP-2, DPOP-3/4: 525), 21 LUT-equation notes, 2 RAMB36 advisories, 1 net with no loads |
| methodology | 2 critical warnings (TIMING-4, TIMING-27): the audio clock chain `clk_wiz_0` (clock redefinition downstream of `clk_pl_0`), part of the original design and not of the core; the rest are warnings/advisories |
| power (Vivado estimate, medium confidence) | 2.663 W total (2.346 W dynamic, 0.317 W static), junction 32.3 C |

(My rehearsal build of the same design, with the old core name: 49,585 LUT, WNS +1.497 ns — the same within noise.)

## Two things to know before the board run

1. **Use `0xA0000000`, not the BSP's `XPAR_LIF_ACCEL_0_S_AXI_CONTROL_BASEADDR`.** The XSA's `xparameters.h` lists the core at
   `0x80020000`. That is the address at which the *core's own master port* sees its control port (its master address
   segments still include `lif_accel_0/s_axi_control`, `mdm_1`, `tfliteAccel_0`, the timer, the interrupt controller and
   the BRAM controller). The MicroBlaze reaches the core at `0xA0000000`. Code that took the base from the BSP would miss the
   core (found in the rehearsal build, which has the same layout; the user's design shows the same self-view in its `.hwh`).
   `accel_bus.h` and the board test therefore use `0xA0000000` explicitly (`-DSNN_ACCEL_BASE=` overrides). Cleaner hardware
   would exclude those extra segments in the core's master view (Address Editor, right-click, Exclude Segment, leave only
   the PS DDR window), which also makes the BSP show the right address; that needs a new bitstream, so it is optional.
2. **`vivado_project_nengo/tflmAccel.xsa` is stale**: it is from 00:14, before the core was added, and contains **no**
   `lif_accel` (0 occurrences in its `design_1.hwh`). The Vitis flow needs a fresh one: in Vivado, File, Export, Export
   Hardware, Include bitstream, and overwrite or choose a new name. The firmware is already prepared and built against my
   rehearsal XSA (the same core, same MicroBlaze address map).
