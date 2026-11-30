# External Perplexity review, round 2, pasted by the author on 2026-11-30 (reviewing the paper after the first triage)

Saved as received (some names and references were lost in the paste). Claims are unverified until checked; see LOG.md for the triage.

The revised paper (thesis-3) fixes the main problems from my first review. I found five new inconsistencies, listed below. Claude's triage was mostly right, and two of my items were wrong.

Where I was wrong
* BRAM units (my item 7). I misread this. The Table II column was already in tiles, and the new caption (32 tiles = 64 BRAM18) settles it. One reader trap remains: Table II counts tiles, while Table IV and Section VI-E count BRAM18. Label the units in each place.
* 32x16 vs. 24x8 (my item 5). These differ in dimensions, so my point was weak and "dominated by dimensions" is fine.
* SONIC. My first answer stated the MicroBlaze claim before I had seen the evidence. I have now read the SONIC paper, and it supports the claim. SONIC integrates QUANTISENC, whose LIF parameters sit in control registers that system software can set at run time. On the AMD Virtex UltraScale board its processing system is a MicroBlaze soft core running PetaLinux. On Zynq MPSoC the MicroBlaze can be replaced with an ARM Cortex core. It talks to the hardware over AXI.
* "Mannes." I raised this as a possible author-name typo, not as an error. Check it against the manuscript.
* Item 14. The two references I meant are Wenquxing 22 (Chin. J. Electron., Mar. 2026) and IzhiRISC-V (SC '25 Workshops, Nov. 2025). Confirm both are published and not preprints.

SONIC and PRONTO change your related work
SONIC is now a verified comparison point. Replace the "not verified" TBD with this precise statement: SONIC is a software-defined flow that goes from snnTorch or SpikingJelly (PyTorch) models to Verilog hardware. Its processor is a MicroBlaze or ARM running PetaLinux. Its hardware is generated per model for layers, neurons and topology, and only LIF parameters are runtime-configurable.
That helps you in three ways: different front end (PyTorch, not Nengo); different runtime (Linux, not TFLM); sizing (it fixes network size at hardware generation, while your core is sized at run time).
PRONTO is part of SONIC. It is a SystemVerilog testbench that compares the hardware with its software implementation. The paper does not say this is a spike-level comparison. Your TBD on PRONTO can now be narrowed to that one question. Your Nengo-referenced, multi-level ladder through to the board remains a distinct claim.
SONIC also reports the energy and power results you lack. Its dynamic power is 0.390 W for 256-128-10, estimated from switching activity in Vivado. Reviewers will expect at least a comparable power or energy figure from you.

Remaining inconsistencies in thesis-3
1. The title still says "Runtime-Programmable LIF Accelerator." The text now says "sized at run time" and concedes that a configurable core is not new. Rename the title to match.
2. Section II-E still says "our core is programmed at run time." Same overclaim; reword to "sized at run time".
3. "The whole network runs in one device." True only for a single ensemble with no recurrence. NengoFPGA supports recurrent connections and online learning, and you do not. Say "one ensemble".
4. The abstract says the flow is "verified at every level against Nengo". It then says spike identity through TFLM is only inferred. Say "compared against Nengo at every level" and keep the spike caveat.
5. The "not LIF" statement about NengoFPGA rests on its docs page. Write "its documentation lists" or "as of [date]", and check it against the current release. This is a negative claim, and a reviewer can break it with one example.

My earlier items 10 and 15 are still open (the address-view table and the split register entries). The TBD count is 42.

Novelty after the corrections
Your claim is now credible and narrower: a Nengo -> TFLite -> TFLM flow, one-device execution of one LIF ensemble, a core sized at run time, and Nengo-referenced verification down to the board. NengoFPGA, QUANTISENC and SONIC each cover part of that, but none covers the whole chain.
The weak points are the ones Claude listed: the unoptimized baseline, the missing energy measurement and the lack of a real application. Measure the core's start-to-done time too, because without it the "integration dominates" argument rests on an HLS estimate.
