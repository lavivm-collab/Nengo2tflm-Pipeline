# Perplexity: full-context judgement prompt (used by tools/make_perplexity_package.py)

Everything below the line is the prompt that goes into `perplexity_package/01_PROMPT_PASTE_THIS.md`. The package builder appends or attaches the material files named in it.

---

# Task: independent judgement of a master's-thesis project (literature comparison, contributions, sufficiency)

You are an independent senior academic evaluator with web search. I need a critical, source-backed judgement. Please do not flatter and do not guess: where you cannot find evidence, say so.

## 1. Who I am and why I ask
I am a master's student in electrical/computer engineering. My supervisor and I are worried that my work may not be enough for a master's thesis. I want to know, from an outside and well-sourced view: (a) what exactly is new compared with published work, (b) which of my claimed contributions are main, minor or not contributions, (c) whether the whole justifies a master's thesis, and (d) what the minimum addition would be if it does not.

## 2. The project in plain words
Spiking neural networks (SNNs) are written with Nengo (Neural Engineering Framework, NEF). My work is an **automated and verified flow from a Nengo network to a small FPGA system**:
1. A **converter** (Python) turns a Nengo model into a standard **TensorFlow Lite** model in which the spiking parts are **custom operators**; a **fusion pass** merges the four stages of one neuron ensemble (encode, leaky-integrate-and-fire update, decode, synaptic filter) into a single operator.
2. A **TFLM kernel** (TensorFlow Lite for Microcontrollers) implements that operator with **two back ends under one name**: pure software, or an **accelerator** on the FPGA.
3. The **accelerator core** (Vitis HLS, runtime-programmable: one hardware build serves any ensemble up to 32 neurons x 128 dimensions) is reached by a **MicroBlaze** soft core over AXI-Lite on an **Ultra96-V2** (Zynq UltraScale+ XCZU3EG) board. The core and the TFLM-with-accelerator platform come from **earlier work of my research group** (a Nengo LIF accelerator by a colleague, and an LSTM-on-TFLM accelerator platform by another colleague; published group work: Manor and Greenberg, IEEE Access 2022, DOI 10.1109/ACCESS.2022.3189776, is the TFLM-plus-accelerator platform lineage). What I added is the converter and fusion, the kernel, the adaptation of the core to runtime-programmable sizes, the verification, the integration and the measurements. The paper states the ownership boundary with `[TBD]` markers that are still open; please judge the work as described, and tell me what a reader would need to see to credit my part.
4. **Verification** against Nengo at six levels (a float64 mirror, a fusion check, HLS C-simulation with mutants, RTL co-simulation which found a loop-carried hazard, a host test with the real TFLM and a model of the AXI-Lite slave, and the board). On the board the accelerator output is bit-identical to the software kernel in 16 of 16 test networks, with at most 1.75e-7 error against Nengo.
5. **Measurements**: a 16-network sweep (1 to 32 neurons, 1 to 128 dimensions; 3,600 timesteps in total) showing a 3x to 61x speed-up over the software kernel at -O0 with caches disabled; whole-design implementation (49,379 LUT, 69.98%, timing met); and an HLS capacity study of 132 syntheses.
6. **Honest limits** (the facts file lists them in full): no energy measurement; the software baseline is unoptimised (-O0, caches off, no hardware FPU); the explanation that time around the accelerator dominates is an inference (core-only time and the cost of one AXI-Lite access were not measured); the soft core is the classic MicroBlaze, not RISC-V; all networks are synthetic, there is no application benchmark; only one accelerated ensemble per model.
7. **Planned, not done**: energy per timestep; optimised baseline; an integration study (AXI-Lite versus burst/DMA versus stream-coupled get/put) on MicroBlaze V (RISC-V) or MicroBlaze; SCTN neuron support; an application benchmark; multiple ensembles per model.

Notes on how the text was produced (for transparency): the paper source was drafted by an AI assistant (Claude) working with me, checked by a second AI reviewer for diction and correctness, and every number was traced to a facts file generated from measured data; every reference has a DOI that was verified against Crossref. You are the first reviewer outside that closed loop, which is why I need you to be independent and to challenge it.

## 3. Material you have
You are given the following (pasted below or attached as files; names as in the package):
- `02_PAPER_full_source.tex.txt`: the whole paper (IEEE journal style, LaTeX source; red `\TBD{...}` are known open placeholders).
- `03_FACTS.md`: every number and every "not done" item; the paper must agree with it.
- `04_CONTRIBUTIONS.md`: my claimed main and minor contributions and the planned ones.
- `05_REFERENCES_with_DOIs.md`: the bibliography entries.
- `06_RESULTS_sweep.md`, `07_CAPACITY_RESULTS.md`, `08_INTEGRATION_README.md`: the measured data and the integration notes.
- `09_RELATED_WORK_NOTES.md`: my own earlier related-work notes (use them as hints, **not** as evidence; verify independently).
- `10_LOOP_HISTORY.md`: what the earlier reviewer and judge found and how it was handled.

## 4. What I want from you
Search the literature yourself (last ten years, plus classics) on: Nengo or NEF on FPGA, microcontrollers and neuromorphic hardware (including NengoLoihi, NengoFPGA, Nengo on SpiNNaker, NengoEdge, Nengo-DL deployment); SNN processors and accelerators on soft cores or RISC-V, including custom instructions; deployment of spiking networks through standard embedded ML runtimes such as TensorFlow Lite for Microcontrollers or TVM; verification of spiking-neuron hardware against a reference simulator; characterisation of accelerator integration overhead on soft processors; HLS-based SNN accelerators. Use only sources you can link. For every work you name give title, authors, venue, year, DOI and link and say whether you read the full text or only the abstract. Never invent a paper, a DOI or a quotation; say "not found".

Answer in these numbered sections:

1. **Novelty map.** A table of the closest 8 to 12 prior works: what they did, what I did differently, and whether the difference is a genuine contribution. State clearly whether a route "Nengo -> standard TFLite/TFLM -> soft core with accelerator" already exists in the literature or in open-source tools (name it if so).
2. **Contribution by contribution.** For every item in `04_CONTRIBUTIONS.md`: (a) main, minor or not a contribution, and why; (b) the 2 to 4 closest prior works and the specific difference; (c) novelty: clearly new, incremental, or already done (name the work); (d) whether the evidence in the facts file is enough for the claim.
3. **Is it enough for a master's thesis?** Rate each as strong, adequate or weak: well-defined problem; non-trivial design and implementation work by the student, taking into account that it builds on earlier work of the same group; rigour of evaluation; comparison with prior work; understanding of limitations. Compare with typical master's theses in this area where you can find them (give links). Then the overall verdict.
4. **Referee report.** Behave as a peer reviewer of the paper: the ten most serious weaknesses in order, each with the sentence or section it concerns and what would fix it. Include any claim you think is wrong, overstated, unsupported, or contradicted by prior work (quote the sentence).
5. **Methodological check of the results.** Are the speed-up numbers fair given the unoptimised baseline? Does the inferred overhead explanation hold? Are the capacity-study conclusions justified by estimates alone? What would a hostile reviewer say?
6. **Missing related work.** Important papers I should cite, with DOI.
7. **Plan.** If I can add only a few of the planned items, which ones, in what order, to turn the verdict into "sufficient" at the lowest cost? Be specific about what each needs (hardware, time, measurements). Say which would be the strongest single main contribution (for example a stream-coupled integration study on a RISC-V soft core, energy per timestep, SCTN support, an application benchmark) and why, with prior work that shows its value or its saturation.
8. **Limits of your own answer**: what you could not find or verify.

Be direct and critical. State uncertainty.

IMPORTANT for automatic processing: the very last two lines of your answer must be exactly
`OVERALL VERDICT: <one of: sufficient as is | sufficient if | insufficient>` and
`MINIMUM ADDITIONS: <semicolon-separated list, or none>`.
