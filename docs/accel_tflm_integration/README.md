# How our custom layers run on the LIF accelerator

This explains, from the Nengo network down to the AXI-Lite register writes, how the converted SNN is executed by the
LIF accelerator core (`lif_accel`, the HLS core adapted from Dolev's `my_network`) instead of by the MicroBlaze, and
what was verified at each step.

## 1. What the core computes, and why the converter needed a new pass

One Nengo ensemble with its output connection is, per simulation timestep:

```
J      = bias + encoders · x               encode      (n neurons, d dimensions)
spike  = LIF(J)                            LIF update  (voltage, refractory time kept between steps)
dec    = decoders · spike                  decode
y      = filtered state BEFORE the update; filtered += alpha · (dec − filtered)      output synapse
```

The core does exactly this in **one start/done cycle** (`firmware/accel/lif_accel.cpp`): it reads the weights from DDR over
its own AXI master, keeps the neuron and synapse state in registers that the MicroBlaze can read and write, and leaves the
result in the `filtered_vec` window.

The converter used to emit this ensemble as four TFLM ops:

```
FULLY_CONNECTED (encoders)  →  LIFSpikeLayer  →  FULLY_CONNECTED (decoders)  →  HardwareSynapseLayer
```

The core cannot be handed a neuron current or a spike vector in the middle of that chain, so the four ops cannot be
mapped onto it one by one. `src/converter.py: fuse_lif_ensembles` (switched on with `fuse_ensembles=True`) rewrites the
flatbuffer so that each such chain becomes **one custom op, `LIFEnsembleAccel`**:

| | |
|---|---|
| inputs | `x [1, d]`, scaled encoders `[n, d]`, bias `[n]`, decoders `[d, n]` (the weights the two FC ops held) |
| output | `y [1, d]` (ranked, so TFLM sizes the buffer correctly) |
| custom_options | `tau_rc, tau_ref, v_threshold, dt, tau` (the LIF and synapse constants, merged) |

A chain is fused only if the core can really run it (float32 constant weights, no fused activation, a decoder bias of
zero, matching dimensions, intermediate tensors used by nothing else, equal `dt`); anything else is left as the four
stock ops. The default is unchanged (`fuse_ensembles=False`). `src/check_fusion.py` checks the result against real
Nengo networks (weights, shapes, constants, tensor and signature indices).

## 2. The TFLM kernel (`firmware/snn_kernels/lif_ensemble_accel.cc`)

Two registrations of the same op name `"LIFEnsembleAccel"`, with identical `Init`/`Prepare` checks:

* `Register_LIFEnsembleSoftware()` — the arithmetic in plain C++ (in the core's order of operations). Runs anywhere.
* `Register_LIFEnsembleAccel()` — the hardware backend (only compiled with `-DSNN_WITH_ACCEL_HW`).

A model works with either one; choosing is just a matter of which function the app passes to `AddCustom`.

`Prepare` of the hardware backend refuses a model that does not fit the core (more than 32 neurons or 128 dimensions as
built; `v_threshold` must be 1) with an error message, so a wrong model fails at `AllocateTensors()` rather than corrupting
anything.

### What one `Invoke()` does on the hardware

All register traffic goes through `accel_bus.h` (`SnnBusRead/Write`, plain `Xil_In32/Xil_Out32` on the board); offsets come
from `lif_accel_regs.h`, generated from the IP's own driver header by `firmware/accel/make_regs_header.py`. The base address is `0xA0000000` (where the
MicroBlaze sees the core), set explicitly in `accel_bus.h`: the BSP's `XPAR_..._BASEADDR` for the core is the address the
core's *own* master port sees it at and is wrong for the MicroBlaze (details in `vivado_project_check.md`).

1. **First call only (`LoadCore`)**: write the addresses of the encoder, decoder and bias tensors into the core's 64-bit
   pointer registers (`ENCODERS_ADDR`, `DECODERS_ADDR`, `BIAS_ADDR`; low word then high word 0 — the tensors are the model's
   own constants, in DDR, the core reads them directly, nothing is copied); write `n_neurons`, `dim`, `dt`, `tau_rc`,
   `tau_ref`, `tau_synapse`, `min_voltage = 0`, PES/feedback off; zero the state windows (`previous_voltage`,
   `refractory_time`, `filtered`); set `reload = 1` so the core loads the weights on its first start.
2. Write the input vector `x` into the `input_vec` window (float32 bit patterns).
3. Wait for `AP_CTRL.idle` (bit 2), write `AP_CTRL.start` (bit 0), wait for `AP_CTRL.done` (bit 1; reading clears it).
4. Clear `reload`; read `STATUS` (nonzero = the core rejected the sizes → error).
5. Read `y` from the `filtered_vec` window.

Because the core emits the filtered state *before* updating it, `y` of step *t* is the synapse state after step *t−1*,
which is exactly Nengo's one-step synapse delay — no extra handling in the kernel.

**Limits that follow from the hardware** (all enforced with an error, none silent):

* one accelerated ensemble per model: the core holds one set of neuron/synapse state, and a second ensemble in the same
  model is refused on its first call;
* capacity of the built core (`NEURONS_CAPACITY` × `MAX_DIM` in `lif_accel.cpp`, 32 × 128 for the current build — see
  `claude/limit_tests` for what bigger cores cost);
* the weights must be in memory the core's master can reach: the app's linker script puts everything in the PS DDR
  (`0x20000000…`), which the core sees at the same addresses (its master view is `DDR_LOW 0x00000000–0x7FFFFFFF`); the app
  disables the data cache so the core never reads stale DDR.

## 3. How it was verified

| Layer | What it proves | Where |
|---|---|---|
| fusion check | the fused flatbuffer carries exactly Nengo's weights/biases/constants, with consistent indices | `python src/check_fusion.py` |
| float64 mirror = Nengo | the arithmetic of the chain reproduces Nengo spike for spike | `python src/make_reference_data.py` |
| core in C-simulation / RTL co-simulation | the HLS core = Nengo (float64 and float32 references), plus negative control and mutants | `firmware/accel/run_csim.tcl`, `run_cosim.tcl` |
| **host test, real TFLM interpreter** | converter's fused `.tflite` → TFLM → kernel (software and hardware backend) vs Nengo; the hardware backend talks to a model of the AXI-Lite slave that runs the *real HLS source of the core*; fused vs the same network unfused; a core that adds 5e-3 is caught; an oversize model is refused | `firmware/host_test/build_accel_host_test.sh` |
| board | the same on the real core in the FPGA | `firmware/accel_verify_app` (see below) |

Host test result (VM, `g++` 11.4, TFLM v2.12 sources of the original project; max |difference| in float32):

| network | software vs Nengo | hardware vs Nengo | hardware vs software | unfused vs fused |
|---|---|---|---|---|
| 2 neurons, 1-D, 1000 steps | 2.4e-7 | 2.4e-7 | 0 | 3.0e-7 |
| 50 neurons, 2-D, 800 steps | 1.8e-7 | refused (does not fit 32×128) | – | – |
| 32 neurons, 4-D, 600 steps | 1.2e-7 | 1.2e-7 | 0 | – |

Run it on the VM:

```bash
TFLM=~/Desktop/LiteRT/Vitis/app_sources/tensorflow_lite_v2_12 HLS_INC=/xilinx/Vitis_HLS/2022.2/include \
  firmware/host_test/build_accel_host_test.sh
```

(`firmware/generated/` must hold `device_cases.h`, `fused_cases.h` and `lif_accel_regs.h`: the first two come from
`python src/make_reference_data.py`, the register header from `make_regs_header.py`.)

What the host test cannot show: the real AXI-Lite timing, the real DDR path of the core's master, caches. Those are what the
board run checks.

## 4. Running it on the board

`firmware/accel_verify_app/main.cc` replays every fused network through the software kernel and through the hardware kernel,
prints PASS/FAIL against Nengo, prints the replay time of each (hardware timer of the design) and dumps all outputs over the
UART as raw bit patterns for an independent comparison on the PC. `firmware/vitis/nengo_setup_tflm_app.tcl`,
`nengo_build_tflm_app.tcl` and `nengo_run_tflm_app.tcl` create, build and run it headless (same workflow as the original
`snn_verify_mb`). `firmware/accel/board_test` is the lower-level bare-metal test of the core's registers.

## 5. Board results (2026-10-13, Ultra96-V2, the user's own bitstream, MicroBlaze at `-O0`, caches off)

Bare-metal core test (`uart_board_test_log.txt`): core seen at `0xA0000000`, 5 Nengo networks, 0 spike flips, 0 bad status, **PASS**.

Fused TFLM app (`uart_tflm_log.txt`), checked again independently on the PC with `compare_uart_dump.py` (max |board − Nengo| in float32):

| network | software vs Nengo | hardware (core) vs Nengo | hardware vs software | replay time software | replay time core | speed-up |
|---|---|---|---|---|---|---|
| 2 neurons, 1-D, 1000 steps | 1.8e-7 | 1.8e-7 | 0 | 8.90 s (8.9 ms/step) | 1.79 s (1.8 ms/step) | 5.0x |
| 50 neurons, 2-D, 800 steps | 1.7e-7 | does not fit the 32 x 128 core | – | 153.7 s (192 ms/step) | – | – |
| 32 neurons, 4-D, 600 steps | 1.5e-7 | 1.5e-7 | 0 | 87.0 s (145 ms/step) | 1.85 s (3.1 ms/step) | 47x |

(times from the hardware timer, ticks of 10.24 us). The time per step with the core is dominated by the TFLM interpreter on a
MicroBlaze running unoptimised code from DDR with caches off, not by the core (HLS estimate: a few microseconds per step; not measured separately).
