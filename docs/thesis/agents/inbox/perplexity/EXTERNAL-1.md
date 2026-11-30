# External Perplexity review, pasted by the author on 2026-11-30 (paper version after the contributions-TBD edit)

Saved as received (the source pasted it with some names and references missing). Treat every claim as unverified until checked; the author asked for triage.

Short verdict
The paper's novelty is moderate. It is a well-verified engineering integration, not a new algorithm or architecture. Several claims need softening, and the paper has a few internal inconsistencies. I only did a quick web check, so run a proper literature search before you submit.

Novelty
Probably original (as far as I could find):
* The specific chain of Nengo ensemble -> TFLite custom ops -> fusion pass -> TFLM kernel -> HLS LIF core on a MicroBlaze. I found no equivalent flow, which matches what your own caveat says.
* The spike-level verification ladder against Nengo, including the RTL-only hazard. This is the strongest and most defensible contribution.

Overlaps with prior work, so soften these claims:
* NengoFPGA already runs Nengo ensembles on FPGA. Its docs show spiking rectified-linear (IF) neurons as an option, and its docs describe it as running parts of a network on an FPGA. Your paper says it "lists only rectified-linear neuron types". That is incomplete, because spiking ReLU is spiking. Rewrite the "non-spiking" contrast with Morcos et al. Your real difference is spiking LIF, a soft core and the TFLite route.
* QUANTISENC and SONIC are the biggest threat to the "runtime-programmable LIF core" claim. QUANTISENC is a software-configurable LIF core whose neuron dynamics are set at run time through control registers. It integrates with a PyTorch SNN simulator. The SONIC framework deploys it with a MicroBlaze soft core on a Virtex Ultrascale board, and on Zynq the MicroBlaze can be swapped for an ARM core. Your TBD to discuss it is necessary, not optional. "Runtime-programmable core driven by a soft processor" is not novel on its own. Your differentiator is the Nengo/TFLM front end and the verification against Nengo.
* NengoDL already has LIF neuron types on TensorFlow. Your "we are not aware of a path to TFLM" claim is narrower and still plausible. Keep it narrow.

Contradictions and mistakes
1. Contribution list vs. results. The abstract and conclusions say the work is a "verified path" with "spike identity". Section V admits that through TFLM, spike identity is only inferred from the output error. Spike identity is checked directly only in the bare-metal test. State this consistently in the abstract.
2. "Largest error 1.8e-7 over sixteen ensembles". This is correct for Table III. But the abstract's "bit-identical" claim covers the core vs. software kernel, not vs. Nengo. Keep the two statements separate.
3. Speed-up range: consistent with Table III (3x for 1x1 and 2x128; 61x, 54x, 43x). Rounding fine.
4. Software time per neuron 3.5 to 4.9 ms: holds against Table III.
5. Accelerator time "almost independent of neurons". Holds at 64 dimensions (29.00 vs. 29.21 ms). Less clean elsewhere, for example 32x16 is 8.41 ms against 24x8 at 4.84 ms. Say "dominated by dimensions".
6. Capacity claim vs. Table IV: consistent (24,576 to 32,768 at 50%; 57,344 to 61,440 at 88%).
7. BRAM numbers. The text says "HLS overestimated block RAM (32 tiles predicted, 24 used)". Table II lists 32 and 24 as "BRAM tiles" for the core. But HLS reports BRAM18 units, and the device has 216 tiles (432 BRAM18). If 32 is in BRAM18 units, it is 16 tiles, and the comparison would be wrong. Check the units.
8. Fmax vs. capacity. The text says maximum dimensions of 2 and 4 "do not reach the 10 ns clock". But the core you built has 128 dimensions at 132 MHz. Your latency estimate assumes 100 MHz. State that the board clock is 100 MHz, or give the real MicroBlaze frequency. This is still a TBD.
9. The pipelining hazard. You say the bug was "linked to" LOOP_TRIPCOUNT. You also say the explanation "does not match the tool's usual dependence analysis" and that no DEPENDENCE directive exists. LOOP_TRIPCOUNT should not change the schedule. A reviewer will push back. Reproduce it, check the HLS report, and look at whether a dependence pragma or an inter-iteration read-after-write on the accumulation is the real cause. As written, it is a hypothesis presented as a headline finding.
10. Section III-B vs. IV-E. One says the master port sees DDR at the same addresses as the MicroBlaze. The BSP lists the core at 0x80020000 versus 0xA0000000. These are different views (the master port sees the control port at 0x80020000). This is explained correctly, but it reads as contradictory, so add a short table.
11. Resource numbers. Whole design is 49,379 LUTs and the core is 15,705, so the rest of the platform uses about 33,700 LUTs. That is large for a MicroBlaze plus an existing accelerator. The "TBD: what was removed" matters here. Also the DSP count is 241 (67%) of 360 (fine).
12. Related-work wording. Section II says it "reviews work in five areas", but there are six subsections (A-F, where F is the comparison). Fine. Section II-C cites FeNN's "energy against the embedded GPU". Verify this.
13. Table I. The "This paper" row has an "energy" TBD, but Table I lists no energy evidence. If energy stays unmeasured, remove the claim from the row.
14. Reference and dates. [two references, names missing in the paste] is listed as Mar. 2026 and as Nov. 2025. These are plausible given today's date, but confirm that both are published and not preprints.
15. Appendix A. The register map has a missing pointer register at 0x028. You already flag this. Also the offsets for PREVIOUS_VOLTAGE (0x180) and REFRACTORY_TIME (0x800) sit far apart, so list them separately.
16. Typographic issues. "Mannes et al." in the intro and "Manor and Greenberg" in [reference] are different people. Make sure the LSTM manuscript is cited correctly. Figure 1 has overlapping labels ("AXI master (weight reads)" collides with the box text). The operator sequence in IV-A ends with a dangling arrow, because the HardwareSynapseLayer is cut off.

Weaknesses a reviewer will raise
* The baseline is unfair. Both back ends run at -O0 with caches off, and likely without a hardware FPU. The 3x to 61x speed-up is largely an artifact. The 0.43 ms per dimension also points to the processor around the core, not the core itself. Run an optimized build and measure the core's start-to-done time.
* Energy is the main justification for SNNs and for FPGA offload, and it is not measured. Without it, the paper cannot claim an energy benefit. The 2.663 W figure is a tool estimate.
* The accelerator is slow end to end. About 56 ms per step for 32x128 is not competitive with microcontroller-class SNN code. The paper's own analysis says the integration dominates, so the accelerator's benefit is unproven.
* Limited scope. One ensemble, no recurrence, synthetic networks, and one synapse type. No real application is shown.
* The planned contributions are not yet contributions. SCTN, loops, MicroBlaze V and energy are TBD. Do not list them as contributions in a submitted version.

Recommended positioning
Pitch it as a verification-centered flow paper: "a spike-exact, multi-level verified Nengo-to-TFLM flow with a runtime-sized LIF core." Drop "first" and "runtime-programmable" as selling points. Compare directly against NengoFPGA and QUANTISENC/SONIC in the related-work table. Add the optimized baseline and the energy measurement. Those two additions would make the paper much stronger.
