(Judge subagent with web search; answer to the comparison task, saved for the record. Source quality is stated by the judge itself: full text read for Morcos 2018 and PRONTO, most of NIR, documentation for NengoFPGA, abstracts or snippets for the rest. Every DOI it names is checked against Crossref by verify-refs.)

## 0. Scope and limits of this evaluation
About 20 short web searches. Full text read: Morcos et al. 2018 (FPT) and Matinizadeh and Das 2024 (PRONTO, FPL). Most of the full text read: the NIR paper (arXiv HTML v2). Documentation only: NengoFPGA. Abstract, listing or snippet only: every other paper. Could not get the NengoFPGA master's thesis PDF (HTTP 403); did not read the full text of FeNN, Spike-RISC, Cooke and Fahmy, CFU Playground. May have missed recent work, especially non-English work and theses.

## 1. Contribution by contribution

### M1. Automated Nengo -> standard TFLite/TFLM flow with a fusion pass
(a) Main contribution: the most distinctive item and the one most clearly the student's own work.
(b) Closest prior work:
- NengoFPGA (Morcos, MASc thesis, Univ. Waterloo, 2019; UWSpace 10012/14923, no DOI) and the nengo-fpga package (https://www.nengo.ai/nengo-fpga/). Read: documentation; thesis abstract only. An automated Nengo-to-FPGA backend (swap a nengo.Ensemble for FpgaPesEnsembleNetwork), a single ensemble; docs list only RectifiedLinear and SpikingRectifiedLinear neurons (no LIF), plus PES learning; targets PYNQ / DE1-SoC driven by the ARM core, PC over SSH/UDP. Difference: no standard model file or embedded interpreter; no LIF; a hard ARM core, not a soft core.
- Morcos, Stewart, Eliasmith, Kapre, "Implementing NEF Neural Networks on Embedded FPGAs", FPT 2018, pp. 22-29, DOI 10.1109/FPT.2018.00015. Read: full text. ReLU (rate) neurons, not spiking LIF; fixed point; HLS; Hyperopt precision search; up to N=4096 and D=8 allocated at compile time; weights loaded by PYNQ drivers over AXI.
- Pedersen et al., "Neuromorphic intermediate representation: A unified instruction set for interoperable brain-inspired computing", Nature Communications 15, 8122 (2024), DOI 10.1038/s41467-024-52259-9, arXiv 2311.14641. Read: most of the full text. A standard exchange format that already links Nengo (one of 7 simulators) to 4 hardware platforms (Loihi 2, Speck, SpiNNaker2, Xylo); no FPGA soft-core or microcontroller target, no TFLite. The thesis must say why TFLite/TFLM rather than NIR: the weakest point of M1's motivation.
- Prakash et al., "CFU Playground", ISPASS 2023, DOI 10.1109/ISPASS57527.2023.00024 (abstract): TFLM + soft core (VexRiscv) + accelerator co-design for non-spiking int8 models. Same for Manor and Greenberg 2022 (DOI 10.1109/ACCESS.2022.3189776; not re-read).
(c) Novelty: incremental, but new as a combination. No published Nengo -> TFLite/TFLM route with spiking custom operators was found, which agrees with the authors' search. Each part has precedent (automated Nengo -> FPGA backend for a single ensemble: NengoFPGA; standard Nengo -> hardware interchange format: NIR; TFLM with an accelerator on a soft core: CFU Playground, Manor and Greenberg).
(d) Evidence: enough for "a single, fusion-eligible LIF ensemble goes from Nengo to TFLM automatically and runs correctly on the board" (16 synthetic ensembles). Not enough for "a Nengo model": multi-ensemble models not supported; no recurrent connections; no non-synthetic model.

### M2. Multi-level verification against Nengo, spike for spike, including a hazard found only in RTL co-simulation
(a) Main contribution in a master's context, because of its rigour; as methodology it is good engineering practice rather than a research novelty.
(b) Closest prior work:
- PRONTO, Matinizadeh and Das, FPL 2024, pp. 250-256, DOI 10.1109/FPL64840.2024.00042. Read: full text. SystemVerilog testbench driven by PyTorch; checks at the level of output labels and accuracy; no spike-for-spike check across C-sim, co-sim and board.
- NIR (above): cross-platform checks are visual voltage/spike traces for one LIF neuron, plus rate/cosine similarity and accuracy; reports one-timestep offsets between platforms; weaker than a spike-exact match.
- Morcos 2018 (full text): accuracy is the representational error |x-y| of fixed point against a floating-point reference design; no spike-level comparison with the Nengo simulator. This answers the paper's open question whether the prior work verified at spike level.
- Dillon, "Spiking Neural Network inference on FPGAs with hls4ml", arXiv 2606.10008 (2026, preprint, abstract only): validates by software-reference comparison, HLS C simulation and synthesis; a similar ladder but not on a board and not against Nengo.
(c) Novelty: incremental. A ladder of C-sim, co-sim and board is standard HLS practice. What stands out is spike-exact checking against the actual reference simulator (Nengo) at every level, and on a board. The RTL-only hazard is a good illustrative anecdote, not a contribution by itself.
(d) Evidence: mostly sufficient, with one inconsistency: the brief says "spike for spike" but quotes "max error 1.75e-7", a floating-point output tolerance. Report the spike-train match explicitly (share of matching (neuron, step) spike events per level) separately from the decoded-output error, and explain where 1.75e-7 comes from. 16/16 bit-identical against the software kernel is good, but 16 synthetic cases is a small test set; randomized or corner-case stimulus would be cheap.

### M3. Runtime-programmable LIF accelerator core integrated with a soft core (one build serves any ensemble up to 32 x 128)
(a) Minor contribution, not main: adapted from the group's existing accelerator (ownership boundary still a TBD); the student's part is integration plus runtime-programmability, useful engineering rather than a research result; the capacity (32 neurons) is small (Morcos 2018 allocated 4096 x 8 on a Zynq-7020).
(b) Closest prior work: QUANTISENC (Matinizadeh et al.), arXiv 2404.02248 (abstract), MWSCAS 2024 pp. 937-941, DOI not found: LIF/CUBA core configured at run time through control registers. NengoFPGA / Morcos 2018: parametric core, weights loaded at run time, sized at compile time. FeNN, Aizaz, Knight, Nowotny, NICE 2025, DOI 10.1109/NICE65350.2025.11065891: fully programmable RISC-V vector processor. FeNN-DMA, arXiv 2511.00732 (preprint): up to 16k neurons per core. Spiker+, Carpegna, Savino, Di Carlo, IEEE TETC 13(3):784-798, 2025, DOI 10.1109/TETC.2024.3511676 (abstract): generates a fixed accelerator per network, the contrast the authors want.
(c) Novelty: already done in concept; runtime-programmable versus per-network generated is a real design choice, but not new.
(d) Evidence: enough for the functional claim (1-32 x 1-128 sweep); not enough for any claim of being better than generated or larger cores, nothing is compared.

### m1. Speed-up 3x-61x; the time around the accelerator dominates (~0.43 ms per dimension)
(a) Not a contribution in its current form; could become a minor or even main contribution once measured properly.
(b) Closest prior work: Morcos 2018 (full text) already shows that data movement around the accelerator dominates: with I/O through the ARM by DMA every step, even small networks cannot beat 715 us per step, against 0.678 us with direct I/O (about 1000x). Shao et al., "Co-Designing Accelerators and SoC Interfaces using gem5-Aladdin", MICRO 2016, DOI 10.1109/MICRO.2016.7783751 (abstract). Altaf and Wood, "LogCA", ISCA 2017, DOI 10.1145/3079856.3080216 (abstract). Cooke and Fahmy, FPL 2020, DOI 10.1109/FPL50879.2020.00064 (abstract): datacenter PCIe and network-attached FPGAs, a poor fit for an AXI-Lite soft-core system.
(c) Novelty: already done ("the interface, not the core, dominates" is known).
(d) Evidence: insufficient: (1) weak baseline (unoptimized, caches off; -O2 with caches and FPU could shrink or reverse the speed-up for small ensembles); (2) inferred, not measured (end-to-end times against an HLS cycle estimate); (3) implausible figure: at a typical MicroBlaze clock of 100-300 MHz, 0.43 ms per dimension is tens of thousands of cycles, far more than a few AXI-Lite writes, pointing to unoptimized driver or kernel code (soft-float, -O0, uncached) rather than the bus; break it down with an AXI timer or ILA before any interpretation.

### m2. HLS capacity study (132 syntheses, BRAM-limited)
Minor contribution or appendix material. Closest: Morcos 2018 (Hyperopt-driven design-space exploration, more advanced); hls4ml practice. Incremental, generic DSE. HLS estimates only, no place-and-route, the 1792-neuron configuration not built: acceptable only if clearly labelled as estimates, which the conclusion does.

### m3. Integration pitfalls (BSP address trap, stale XSA, etc.)
Not a contribution; useful as an appendix or lessons-learned section.

### m4. Spike sparsity of 5.9% of neuron-steps (synthetic inputs)
Not a contribution; motivation. Already done in concept: Spike-RISC (Akdeniz et al., IEEE Access 13:104666-104678, 2025, DOI 10.1109/ACCESS.2025.3577946) exploits sparsity; Barchi et al. 2024 tune activity. Synthetic inputs do not generalize.

## 2. Sufficiency for a master's thesis (EE/CE)
| Criterion | Rating | Reason |
|---|---|---|
| Well-defined problem | adequate | Gaps stated clearly; narrow scope (one LIF ensemble, single-ensemble models, synthetic tests); "why TFLite and not NIR or NengoFPGA" not answered yet. |
| Non-trivial design and implementation by the student | adequate (could be strong) | Converter + fusion pass + TFLM kernel with two back ends + soft-core integration + verification ladder down to the board is substantial; the ownership boundary with the group's accelerator and platform is still a TBD, a real risk for a committee. |
| Rigour of evaluation | weak to adequate | Verification strong; performance evaluation weak (unoptimized cache-disabled baseline, no energy, inferred overhead, synthetic networks, no application). |
| Comparison with prior work | weak | No quantitative comparison with any prior system; positioning table leaves out NengoFPGA, NIR, CFU Playground, QUANTISENC. |
| Understanding of limitations | strong | Limitations listed candidly. |

Overall verdict: sufficient if the following is added (all achievable without the planned research items):
1. An optimized software baseline (-O2, caches on, hardware FPU if configured) and re-measured speed-ups.
2. Direct timing instrumentation (AXI timer or ILA) that splits the time per step into core compute, AXI-Lite transfers and kernel/driver software; turns m1 into a measured result.
3. Related work and a positioning table covering NengoFPGA, NIR, CFU Playground and QUANTISENC/PRONTO, plus one quantitative comparison (step time against neurons x dimensions next to Morcos 2018 / NengoFPGA, with ReLU vs LIF, fixed vs float, hard vs soft core stated).
4. A precise, signed-off statement of what the student did versus what the group already had.
5. At least one real (non-synthetic) Nengo model run end to end (for example a communication channel or function approximation from the Nengo examples).
6. Reconcile "spike for spike" with "max error 1.75e-7" by reporting spike-match statistics.
Energy is desirable but not strictly required for a master's thesis if clearly marked as future work.

## 3. Positioning
Safe claims: a TFLM kernel with two interchangeable back ends behind one operator (engineering statement); spike-level verification against Nengo at every level including the board (no prior work found that does this for Nengo: Morcos 2018 uses representational error against a float design, PRONTO accuracy and labels, NIR rates and visual traces); the candid limitation statements.
At risk of being contradicted: (1) "accelerators are usually built for one network, or their connection to the processor is specific to one design" is contradicted at least in part by NengoFPGA (any single ensemble, weights loaded at run time), QUANTISENC (run-time registers), FeNN (programmable), CFU Playground (generic TFLM + soft-core flow): narrow it. (2) "we are not aware of an automated path from a Nengo model to ... TFLM": literally true as far as found, but a reviewer will point to NIR and NengoFPGA, so both must be discussed right there. (3) The difference from Morcos leaves out the most important technical difference: Morcos 2018 uses ReLU (non-spiking) neurons, and NengoFPGA lists only RectifiedLinear and SpikingRectifiedLinear, no LIF; also cite the NengoFPGA thesis and package. (4) "we apply that viewpoint to a spiking accelerator on a soft core" citing Cooke and Fahmy, who study datacenter PCIe and network-attached FPGAs: cite gem5-Aladdin, LogCA and Morcos 2018's DMA vs direct-I/O result, the closest precedent. (5) Table entry "FeNN: hand-written assembly" was not confirmed from the abstract (later confirmed by a separate check against the full text).
Overstating: abstract "from a Nengo model" (only a single fusion-eligible LIF ensemble per model reaches the accelerator; "from a Nengo ensemble" is the honest wording); leading with a 3x-61x headline over a deliberately crippled baseline (replace after the optimized-baseline measurement); the inferred "accelerator's own computation is small" (measure it; present it as confirming known behaviour in a new setting); "The gap addressed here is the combination in the last row" acceptable only if NengoFPGA, NIR and CFU Playground appear in the table.

## 4. Missing related work
1. NengoFPGA thesis: B. Morcos, "NengoFPGA: an FPGA Backend for the Nengo Neural Simulator", MASc thesis, Univ. Waterloo, 2019, UWSpace 10012/14923 (no DOI); nengo-fpga docs.
2. NIR: J. E. Pedersen et al., Nature Communications 15:8122, 2024, DOI 10.1038/s41467-024-52259-9.
3. QUANTISENC: S. Matinizadeh et al., arXiv 2404.02248, 2024; IEEE version MWSCAS 2024 pp. 937-941 (DOI not found).
4. Spiker+: A. Carpegna, A. Savino, S. Di Carlo, IEEE TETC 13(3):784-798, 2025, DOI 10.1109/TETC.2024.3511676.
5. gem5-Aladdin: Y. S. Shao et al., MICRO 2016, DOI 10.1109/MICRO.2016.7783751.
6. LogCA: M. S. B. Altaf, D. A. Wood, ISCA 2017, pp. 375-388, DOI 10.1145/3079856.3080216.
7. Zynq ACP study: M. Sadri, C. Weis, N. Wehn, L. Benini, ACM 2013, DOI 10.1145/2513683.2513688 (venue not verified by the judge).
8. TFLM: R. David et al., MLSys 2021, arXiv 2010.08678 (no DOI).
9. FeNN-DMA: Z. Aizaz, J. C. Knight, T. Nowotny, arXiv 2511.00732 (preprint).
10. hls4ml for SNNs: B. M. Dillon, arXiv 2606.10008 (preprint).
11. Optional/historical: M. Berzish, B. Tripp, BMC Neuroscience 15(Suppl 1):P21, 2014, DOI 10.1186/1471-2202-15-S1-P21; R. M. Wang, C. S. Thakur, A. van Schaik, Frontiers in Neuroscience 12:213, 2018, DOI 10.3389/fnins.2018.00213.
Not found: a peer-reviewed SNN deployment through TFLite/TFLM custom operators; a NengoEdge -> TFLM export path (unconfirmed); a peer-reviewed spike-exact verification methodology for SNN hardware against a reference simulator.

## 5. Value of the planned items (value for effort, highest first)
1. Optimized software baseline plus instrumented time breakdown: not on the planned list but a precondition; low effort; changes the credibility of every performance claim.
2. Integration study (AXI-Lite vs burst/DMA vs stream-coupled get/put or custom instructions on MicroBlaze / MicroBlaze V): highest research value; turns m1 from known and inferred into a measured, quantified design trade-off and could justify upgrading m1 to a main contribution; medium effort; classic MicroBlaze stream links avoid a RISC-V migration.
3. Application benchmark (one real Nengo model): medium value; a single-ensemble application such as a function approximator or communication channel is cheap and enough for the minimum.
4. Energy per time step: medium value; the field norm (Blouw, FeNN, Morcos all report power or energy); needs a measurement setup and must follow item 1.
5. RISC-V core by itself: low value unless combined with custom instructions (item 2).
6. Second neuron model (SCTN): lowest value for this verdict; Nengo has no SCTN reference, which weakens the main verification contribution unless a new reference is built.
Only items 2 and 3 (after item 1) would materially change the novelty assessment; energy completes the evaluation but does not create novelty.

OVERALL VERDICT: sufficient if
MINIMUM ADDITIONS: optimized software baseline (-O2, caches, FPU) with re-measured speed-ups; direct timing breakdown of core compute vs AXI-Lite vs driver software; related work and quantitative positioning against NengoFPGA/Morcos 2018, NIR, CFU Playground and QUANTISENC/PRONTO; precise statement of the student's contribution vs the group's existing accelerator and platform; one non-synthetic Nengo model run end to end; spike-match statistics reported separately from decoded-output error; abstract reworded from "Nengo model" to "Nengo ensemble"
