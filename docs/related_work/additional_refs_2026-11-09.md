# Second round of related work (2026-11-09): checking the novelty of each contribution

DOIs below were checked against Crossref. Summaries come from search results (abstracts); none of these was read in full unless stated.

## New formal references (with DOI), IEEE style
1. I. Akdeniz, S. A. Wasif, P. R. Genssler, and H. Amrouch, "Spike-RISC: Algorithm/ISA co-optimization for efficient SNNs on RISC-V," *IEEE Access*, vol. 13, pp. 104666-104678, 2025, doi: [10.1109/ACCESS.2025.3577946](https://doi.org/10.1109/ACCESS.2025.3577946).
   LIF neurons with 8-bit weights, a sparsity-aware vector unit and custom vector instructions for LIF; reports large energy/latency gains over a floating-point baseline. *Difference:* ISA-level tight coupling, hand-built; no model flow from Nengo.
2. J. Wang *et al.*, "Wenquxing 22: A highly efficient neuromorphic accelerator by RISC-V customized instruction extension for spiking neural network (RV-SNN 1.0), streamlined LIF model and binary stochastic STDP," *Chin. J. Electron.*, vol. 35, no. 2, pp. 453-461, Mar. 2026, doi: [10.23919/cje.2024.00.309](https://doi.org/10.23919/cje.2024.00.309).
   An SNN unit inside the pipeline of an in-order RISC-V core (custom extension), pruned LIF model, on an FPGA. *Difference:* a hardware-ISA design with a simplified neuron; yours is Nengo-exact and bus-attached.
3. W. J. Szczerek and A. Podobas, "IzhiRISC-V: A RISC-V-based processor with custom ISA extension for spiking neuron networks processing with Izhikevich neurons," in *Proc. SC '25 Workshops*, Nov. 2025, pp. 1667-1675, doi: [10.1145/3731599.3767529](https://doi.org/10.1145/3731599.3767529).
   Custom instructions for Izhikevich neurons on a RISC-V core. *Difference:* other neuron model, no flow from Nengo.
4. A. Yousefzadeh *et al.*, "SENeCA: Scalable energy-efficient neuromorphic computer architecture," in *Proc. IEEE Int. Conf. Artif. Intell. Circuits Syst. (AICAS)*, Jun. 2022, pp. 371-374, doi: [10.1109/AICAS54282.2022.9870025](https://doi.org/10.1109/AICAS54282.2022.9870025). A low-power neuromorphic processor with a RISC-V core and a neuron-processing instruction set (per a 2023 review; not read).
5. C. Boretti *et al.*, "Event-based classification with recurrent spiking neural networks on low-end micro-controller units," in *Proc. IEEE Int. Symp. Circuits Syst. (ISCAS)*, May 2023, pp. 1-5, doi: [10.1109/ISCAS46773.2023.10181998](https://doi.org/10.1109/ISCAS46773.2023.10181998).
   A recurrent SNN (LIF hidden neurons) on a Cortex-M4 in custom code, not through a standard embedded runtime.
6. F. Barchi, E. Parisi, L. Zanatta, A. Bartolini, and A. Acquaviva, "Energy efficient and low-latency spiking neural networks on embedded microcontrollers through spiking activity tuning," *Neural Comput. Appl.*, vol. 36, no. 30, pp. 18897-18917, 2024, doi: [10.1007/s00521-024-10191-5](https://doi.org/10.1007/s00521-024-10191-5).
   Reduces spike activity to save energy and latency on microcontrollers. *Use:* an MCU energy/latency baseline; sparsity idea.
7. R. A. Cooke and S. A. Fahmy, "Characterizing latency overheads in the deployment of FPGA accelerators," in *Proc. Int. Conf. Field-Programmable Logic Appl. (FPL)*, Aug. 2020, pp. 347-352, doi: [10.1109/FPL50879.2020.00064](https://doi.org/10.1109/FPL50879.2020.00064).
   **Directly relevant:** a characterization of the overhead of deploying FPGA accelerators (not spiking, not soft-core AXI-Lite). It is the methodological precedent for our overhead breakdown and shows the question is recognised.
8. S. Matinizadeh and A. Das, "An open-source and extensible framework for fast prototyping and benchmarking of spiking neural network hardware," in *Proc. Int. Conf. Field-Programmable Logic Appl. (FPL)*, Sep. 2024, pp. 250-256, doi: [10.1109/FPL64840.2024.00042](https://doi.org/10.1109/FPL64840.2024.00042).
   PRONTO: a framework for prototyping and benchmarking SNN hardware (verification-flavoured). Not read: check whether it compares against a reference simulator at spike level.

## Not formal (cite with care or not at all)
- *Compression and inference of spiking neural networks on resource-constrained hardware*, [arXiv 2511.12136](https://arxiv.org/pdf/2511.12136): a custom C runtime for SNNs trained in snnTorch on a microcontroller (preprint).
- *snn2mcu*, Politecnico di Torino thesis ([PDF](https://webthesis.biblio.polito.it/38593/1/tesi.pdf)): a C library for LIF/Izhikevich on MCUs, compared against snnTorch (thesis).
- *Full-feature SNN simulation on micro-controllers*, [arXiv 2604.16474](https://arxiv.org/pdf/2604.16474): CARLsim-style simulation on an RP2350 (preprint).
- University of Aizu SoC demo with a MicroBlaze and an SNN IP ([slides](https://u-aizu.ac.jp/~khanh/share/projects/CRF-2023/2023_Demo_FPGA.pdf)): the same architecture style as ours; slides only.
- Politecnico di Torino thesis on a C driver for an SNN accelerator on a Zynq ([PDF](https://webthesis.biblio.polito.it/24625/1/tesi.pdf)).
- SC-NeuroCore ([project pages](https://anulum.github.io/sc-neurocore/research/paper)): claims bit-exact Python/Verilog agreement; self-published, unverified.

## What this round changes (honest assessment of the contributions)
| Contribution | Found elsewhere? | Risk |
|---|---|---|
| A. Nengo to standard TFLite/TFLM flow with a fusion pass | No such route found. MCU SNN works use hand-written C runtimes (items 5, snn2mcu, 2511.12136). | Low-medium. Frame it as reuse of the standard embedded-ML ecosystem versus bespoke runtimes. |
| B. Runtime-programmable accelerator on a soft core driven by TFLM, verified against Nengo | Closest are RISC-V ISA-extension designs (items 1-3), FeNN, the MicroBlaze + SNN IP demo (slides). None combines TFLM, Nengo-exact semantics and runtime programmability. | Medium. Tightly-coupled designs beat a bus-attached core on speed; our angle is flow plus exactness. |
| C. Multi-level verification ladder against Nengo, incl. an RTL-only hazard | Verification frameworks exist (PRONTO, PyCARL, SC-NeuroCore's own claims); none against Nengo spike-for-spike was found. | Medium. Needs a related-work paragraph comparing with PRONTO; read it. |
| D. Characterising where the time goes (integration overhead dominates) | Cooke and Fahmy (item 7) do this for generic FPGA accelerators; nothing found for SNNs or AXI-Lite soft cores. | **Open and valuable, but the current evidence is inferential: measure the core's own time and the AXI-Lite access cost on the board.** |
| E. Capacity study | Generic HLS design-space exploration. | High (low novelty). Supporting material only. |
| F. Energy per timestep | Expected by the field (FeNN, Blouw, Morcos). | Not yet done; required for the title. |
