# Checkpoint, night of 8-9 December 2026: loops (recurrent connections)

Branch `recurrent-loops` (local; not merged, not pushed). Nothing here has run on the board.

## What works
| Result | Where it is checked |
|---|---|
| The converter handles loops: it cuts as few connections as it can and keeps each loop value in a TFLite variable | `src/converter.py`, `src/layers/loop_state.py` |
| Loop-free networks convert exactly as before (6 models compared: operators, shapes, weights, options) | one-off comparison, script not kept in the repo |
| 5 loop networks run in the real TFLM interpreter on the PC with our kernels (self, A<->B, ring of 3, two loops) | `firmware/host_test/loop_host_test.cc`: PASS |
| One ensemble of a loop on the simulated core: bit-identical to the software kernel (after the fix below) | same test |
| The existing accelerator host test still passes | `firmware/host_test/accel_host_test.cc` |
| The core's own feedback loop (one ensemble to itself) is bit-identical to closing the loop outside it | `firmware/accel/lif_accel_fb_tb.cpp`, check 0 |

## A bug found and fixed
The software fused kernel divided by `tau_rc` where the core multiplies by `1/tau_rc`. The results differ in the last
bit; without a loop no spike ever flipped, so earlier tests showed bit-identical outputs. In a loop it did flip.
Fixed for the fused software kernel only (`firmware/snn_kernels/snn_math.h`, `lif_ensemble_accel.cc`).

## What fails, and what it means
- **The core feedback testbench reports FAIL** against Nengo (`integrator`: voltage tolerance only; `int_square`: 6 of
  8312 spikes). Thresholds were NOT loosened. Decision needed (below).
- **Long runs drift from Nengo** (100,000 steps: output differences up to 0.33). Control experiment: double-precision
  Nengo drifts from ITSELF by the same amounts when the input changes by 1e-9. So this is how these networks behave.

| Network | worst difference, ours / Nengo vs itself | after 100 ms smoothing, ours / Nengo |
|---|---|---|
| self_integrator | 0.069 / 0.070 | 0.001 / 0.001 |
| self_oscillator | 0.285 / 0.267 | 0.086 / 0.070 |
| two_ensembles | 0.138 / 0.126 | 0.003 / 0.002 |
| ring_of_three | 0.331 / 0.320 | 0.012 / 0.013 |
| two_loops | 0.185 / 0.191 | 0.004 / 0.003 |

## Finished after the checkpoint (the VM pauses when the PC sleeps; both resumed in the morning)
- **RTL co-simulation of the core's feedback path: PASS.** All four recurrent networks (integrator, integrator with an
  x^2 output, 2-D oscillator, 5-D ring), the first 200 steps, zero spike mismatches against Nengo, with the outputs of
  the generated hardware (the second block of results, after "Starting C post checking").
  Log: `~/Desktop/LiteRT_nengo/claude/hls/feedback_csim/log_cosim_fb.txt`. Not covered: the negative controls and
  longer runs (too slow in RTL).
- **Board app built:** `~/Desktop/LiteRT_nengo/claude/vitis_test/ws_loops/accel_loop_verify/Debug/accel_loop_verify.elf`
  (7.5 MB, no overflow). It is built against your latest XSA (`user_design.xsa`). Not run.

## Decisions for you
1. Pass criterion for recurrent networks. The loop host test uses a provisional one: first 200 steps spike-exact and
   output within 0.1. It holds for the short runs only, not for 100,000 steps.
2. Whether to accelerate self-recurrence (the fused operator would need the core's feedback path). Not built.

## Not done
- Board run (`firmware/vitis/run_on_board.sh nengo_run_loop_app.tcl <log>`).
- Paper: nothing about loops added yet; its spike-identity wording should say "observed over these runs".
- Written recap of the whole project.
- Cleanup: an unbuilt project `accel_loop_verify` is in your open workspace `ws_user`; delete it in Vitis.

## Reproduce
    PYTHONPATH=".;src" .venv\Scripts\python.exe src\make_loop_reference_data.py
    # on the VM: build_accel_host_test.sh, then build_loop_host_test.sh, then loop_host_test <generated/loops> [--long]
