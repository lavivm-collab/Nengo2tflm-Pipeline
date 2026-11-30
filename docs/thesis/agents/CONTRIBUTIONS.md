# Claimed contributions (what Perplexity judges)

Status as of 2026-11-29. "Done" means implemented AND measured in the repository (see FACTS.md). Planned items are listed so the judge can say whether they are needed; they must not be counted as results.

## Work in one paragraph
An automated and verified flow from a Nengo ensemble to a soft-core FPGA system with a LIF accelerator core sized at run time (a run-time configurable LIF core is not new in itself, see QUANTISENC): a converter that emits a standard TensorFlow Lite model with custom operators, a fusion pass that merges each ensemble into one operator, a TFLM kernel with software and accelerator back ends, a LIF accelerator core (adapted from an accelerator of the research group, which also built the TFLM-with-accelerator platform) integrated with a MicroBlaze on an Ultra96-V2, verified against Nengo at six levels, and measured on the board.

## Main contributions (candidate)
| # | Contribution | Status | Evidence |
|---|---|---|---|
| M1 | Automated Nengo -> standard TFLite/TFLM flow with a fusion pass (no equivalent route found in a limited search; microcontroller SNN work uses bespoke C runtimes) | done | converter, check_fusion, 16 ensembles on the board |
| M2 | Multi-level verification against Nengo (spike trains compared directly in the float mirror, C and RTL simulation and the bare-metal board test; through TFLM spike identity is inferred from the output error), including a hazard found only in RTL co-simulation | done | verification ladder; accelerator output bit-identical to the software kernel in 16/16 cases; max error 1.75e-7 |
| M3 | Runtime-programmable LIF accelerator core integrated with a soft core: one build serves any ensemble up to 32 x 128 | done | board sweep 1-32 neurons, 1-128 dims |

## Contributions the supervisor wants but that are NOT done (meeting of 2026-10-26; the paper has titled placeholders; they must not be counted as results)
| # | Contribution | Status | Note |
|---|---|---|---|
| S1 | Support for more neuromorphic neuron models, starting with SCTN neurons | planned, not implemented | the judge ranked it the least valuable of the options; it matters to the supervisor |
| S2 | A solution for loops: recurrent (feedback) connections in the converted model | planned, not implemented | the core has a feedback decoder matrix, off in this work; the kernel switches it off |

The supervisor's list also names integration (M3 and m1 above), the TFLM kernel and the Nengo pipeline (M1); the verification methodology (M2) was added by the writer after the judge ranked it a main contribution.

## Minor contributions (candidate)
| # | Contribution | Status | Note |
|---|---|---|---|
| m1 | Measured characterization: speed-up 3x-61x over the software kernel; the time around the accelerator dominates (about 0.43 ms per dimension) | done, but the explanation is inferred | needs core-time and AXI-Lite measurements to be a firm result |
| m2 | HLS capacity study (132 syntheses; BRAM-limited; neurons x dims 24.6k to 32.8k at 50% BRAM and 57.3k to 61.4k at 88% for 16 or more dimensions; lower for fewer dimensions) | done (estimates only) | generic design-space exploration |
| m3 | Integration pitfalls (BSP address trap, stale XSA, etc.) | done | engineering knowledge |
| m4 | Opportunity: spike sparsity 5.9% of neuron-steps in the sweep (synthetic inputs) | observation only | motivation for a sparse decode, not a result |

## Planned (not done)
Energy per timestep; optimised software baseline; integration study (AXI-Lite vs burst/DMA vs stream-coupled get/put on MicroBlaze V or classic MicroBlaze); RISC-V core; SCTN neuron support (with a colleague's accelerator work); an application benchmark; ensembles without synapse and multiple ensembles per model.

## Context to be aware of
- Closest prior work found: Morcos et al., FPT 2018 (NEF on FPGA via PYNQ); FeNN, NICE 2025 (RISC-V SNN processor); Spike-RISC, IEEE Access 2025 and Wenquxing 22 (custom-instruction RISC-V SNN); Cooke and Fahmy, FPL 2020 (accelerator latency overheads); Manor and Greenberg, IEEE Access 2022 (TFLM + accelerator platform of the group).
- The thesis builds on earlier work of the research group (an LSTM-on-TFLM platform and a Nengo LIF accelerator); the ownership boundary is stated in the paper with TBDs.
- Degree: master's thesis in an electrical/computer engineering department (\TBD{confirm the department and the university's thesis requirements}).
