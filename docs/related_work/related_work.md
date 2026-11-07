# Related work list (first pass, 2026-11)

> **Superseded for citation purposes by `refs.bib` and `references_ieee.md`** (every formal entry checked against Crossref, with DOI).
> Corrections made after that check: entry 4's DOI was wrong (retracted paper, see below); entry 7's authors are Lin et al.; the Duisburg LSTM paper
> also has a 2024 journal extension (DOI 10.1016/j.sysarc.2024.103181); the ElasticAI PerCom paper is only 3 pages (pp. 297-299).

Status of verification: entries come from web searches. "Read" means a helper agent read the full text; otherwise the summary rests on
abstracts, search snippets or listings and the exact venue, pages and DOI must be confirmed (Crossref / DBLP / publisher page)
before they go into the .bib file.

## A. Formal (peer-reviewed): the ones to cite

### A1. Closest to this work (Nengo / NEF on FPGA, SNN and RISC-V)
1. **Morcos, Stewart, Eliasmith, Kapre - Implementing NEF Neural Networks on Embedded FPGAs**, FPT 2018, pp. 22-29, DOI 10.1109/FPT.2018.00015.
   [lab page](https://compneuro.uwaterloo.ca/publications/morcos2018.html). NEF networks with online learning on a Xilinx PYNQ board with Vivado HLS;
   reports an order of magnitude or more over mobile-GPU implementations; Hyperopt used to search Pareto-optimal designs. **Closest prior work.**
   *Difference:* a hand-built HLS design per network inside the NengoFPGA flow (PYNQ, Python host). Ours: a flow that exports a TFLite flatbuffer
   with custom ops, runs it under TFLM on a soft core, and drives a runtime-programmable core through registers, verified at every level against Nengo.
2. **Aizaz, Knight, Nowotny - FeNN: A RISC-V vector processor for SNN acceleration**, NICE 2025
   ([arXiv 2506.11760](https://arxiv.org/abs/2506.11760); DOI 10.1109/NICE65350.2025.11065891 seen in a search, unconfirmed). Read.
   CV32E40X RISC-V core + custom 32-lane 16-bit vector unit, stochastic rounding, hand-written assembly, SHD benchmark, energy by mains meter.
   *Difference:* programmable processor with manual assembly versus our automatic Nengo-to-board flow and fixed-function pipeline; they have a real
   benchmark and energy figures, we do not yet.
3. **Prakash et al. - CFU Playground**, ISPASS 2023, pp. 157-167, DOI 10.1109/ISPASS57527.2023.00024 ([arXiv 2201.01863](https://arxiv.org/abs/2201.01863)).
   Open-source full-stack framework to design and evaluate tinyML accelerators as custom function units on RISC-V FPGAs (55x to 75x speedups reported).
   *Difference:* targets CNN/tinyML models and custom instructions; ours targets spiking Nengo models and a bus-attached accelerator.
4. **Mundy, Knight, Stewart, Furber - An efficient SpiNNaker implementation of the Neural Engineering Framework**, IJCNN 2015, pp. 1-8, DOI 10.1109/IJCNN.2015.7280390.
   (Corrected: the DOI 10.3389/fnins.2015.00380 that this entry carried before is a RETRACTED Frontiers paper, "Benchmarking neuromorphic systems with Nengo" - do not cite it.)
   NEF on SpiNNaker. *Difference:* a neuromorphic many-core backend; ours is a conventional soft core + accelerator.
5. **Nengo and low-power AI hardware for robust, embedded neurorobotics**, Frontiers in Neurorobotics 2020, DOI 10.3389/fnbot.2020.568359
   ([PDF](https://www.frontiersin.org/articles/10.3389/fnbot.2020.568359/pdf); preprint [arXiv 2007.10227](https://arxiv.org/pdf/2007.10227)). Nengo models on Loihi,
   Jetson and other low-power hardware for embedded robots. Not read; check that the two links are the same paper. *Difference:* commercial devices
   with their own toolchains; ours builds and verifies a custom toolchain.
6. **Blouw, Choo, Hunsberger, Eliasmith - Benchmarking keyword spotting efficiency on neuromorphic hardware**, NICE 2019
   ([arXiv 1812.01739](https://arxiv.org/abs/1812.01739); venue rests on an AMiner listing). A Nengo keyword spotter on Loihi vs CPU, GPU, Jetson TX1 and
   Movidius: speed, dynamic power, energy per inference. *Use:* the model for our energy methodology. *Difference:* they measure existing chips.
7. **Lin, Wild, Chinya, Lin, Davies, Wang - Mapping spiking neural networks onto a manycore neuromorphic architecture**, PLDI 2018
   ([programme page](https://pldi18.sigplan.org/details/pldi-2018-papers/24/Mapping-Spiking-Neural-Networks-onto-a-Manycore-Neuromorphic-Architecture)).
   A compiler that maps SNN neurons to Loihi cores (greedy placement). PLDI 2018, pp. 78-89, DOI 10.1145/3192366.3192371. *Difference:* mapping for a many-core chip vs our code generation for a fixed accelerator.

### A2. Nengo, NEF and neuromorphic background
8. **Bekolay et al. - Nengo: a Python tool for building large-scale functional brain models**, Frontiers in Neuroinformatics 2014, 7:48,
   DOI 10.3389/fninf.2013.00048 ([link](https://www.frontiersin.org/journals/neuroinformatics/articles/10.3389/fninf.2013.00048/full)). The framework we convert from.
9. **Rasmussen - NengoDL: combining deep learning and neuromorphic modelling methods**, Neuroinformatics 2019, DOI 10.1007/s12021-019-09424-z
   ([arXiv 1805.11144](https://arxiv.org/abs/1805.11144)). Nengo on top of TensorFlow, so models can be trained: the reason a Keras/TFLite route exists for us.
10. **Voelker, Kajic, Eliasmith - Legendre Memory Units**, NeurIPS 2019 ([link](https://papers.nips.cc/paper/2019/hash/952285b9b7e7a1be5aa7849f32ffff05-Abstract.html)).
    A recurrent cell, built in Nengo and implementable with spiking neurons, reported to beat equal-size LSTMs on some tasks. *Use:* a bridge between the LSTM
    papers and Nengo; a possible application for the platform.
11. **Davies et al. - Loihi**, IEEE Micro 38(1), 2018, pp. 82-99, DOI 10.1109/MM.2018.112130359. The reference neuromorphic chip. *Difference:* a dedicated chip vs FPGA.

### A3. LSTM and tinyML accelerators (the platform's lineage)
12. **Manor, Greenberg - Custom Hardware Inference Accelerator for TensorFlow Lite for Microcontrollers**, IEEE Access 10, 2022, pp. 73484-73493,
    DOI 10.1109/ACCESS.2022.3189776 ([link](https://doi.org/10.1109/ACCESS.2022.3189776)). The platform your LiteRT project comes from: a modified TFLM on an MCU with
    a custom neural accelerator (MCU-NPU) and sparse weight compression. *Difference:* int8 CNN/FC layers vs our float32 spiking ensembles; we reuse the TFLM extension mechanism.
13. **Guan, Yuan, Sun, Cong - FPGA-based accelerator for LSTM recurrent neural networks**, ASP-DAC 2017
    ([slides](https://www.aspdac.com/aspdac2017/archive/pdf/7C-2_add_file.pdf)). LSTM accelerator with a MicroBlaze, AXI bus and DDR3, built with Vivado HLS; 7.26 GFLOP/s peak.
    Not read in full. *Difference:* the same architecture style, but for LSTM and without a framework flow.
14. **Han et al. - ESE: efficient speech recognition engine with sparse LSTM on FPGA**, FPGA 2017, pp. 75-84
    ([DBLP](https://dblp.dagstuhl.de/rec/conf/fpga/HanKMHLLXLYWYD17.html), [arXiv 1612.00694](https://arxiv.org/abs/1612.00694)). 20x model compression, load-balanced pruning,
    282 GOPS, 41 W, vs CPU/GPU for energy. *Difference:* large sparse LSTM engine; our network is small and dense.
15. **Qian, Ling, Schiele - Energy efficient LSTM accelerators for embedded FPGAs through parameterised architecture design**, ARCS 2023, LNCS 13949, pp. 3-17
    ([researchr](https://researchr.org/publication/QianLS23-0); preprint [arXiv 2604.19293](https://arxiv.org/abs/2604.19293)). Read. Template RTL, 8-bit fixed point, hard activations,
    Spartan-7; weights on-chip; the paper does not describe host control or deployment. *Use:* the sweep method for resources/power/energy. *Difference:* a model-specific RTL
    generator vs our runtime-programmable core; they do not describe checking RTL against software, we do.
15b. **Qian, Ling, Schiele - ElasticAI: Creating and Deploying Energy-Efficient Deep Learning Accelerator for Pervasive Computing**, 2023 IEEE PerCom Workshops
    (Atlanta, 13-17 March 2023), DOI 10.1109/PerComWorkshops56833.2023.10150398 ([IEEE Xplore](https://ieeexplore.ieee.org/document/10150398)). Abstract read on the IEEE page; the full
    text is behind the IEEE paywall (needs the university login), so details below are from the abstract only. The "ElasticAI-Workflow": the **ElasticAI-Creator**, a toolchain that
    automatically generates deep-learning accelerators for embedded FPGAs, and the **Elastic Node**, a hardware platform for verifying the performance of the generated accelerators; shown
    through a case study. Sections: introduction and related work, system description, demo information, experimental results, conclusion: it looks like a short demo-style workshop paper.
    This is the toolchain behind entry 15. *Use:* the Elastic Node (a measurement platform for the accelerator's performance and energy) is exactly what our evaluation lacks.
    *Difference:* DL model to per-model accelerator RTL for small FPGAs; ours is a Nengo spiking flow onto a generic runtime-programmable core on a soft-core SoC.
16. **He et al. - An FPGA-based LSTM acceleration engine for deep learning frameworks**, Electronics (MDPI) 2021, DOI 10.3390/electronics10060681
    ([link](https://mdpi.com/2079-9292/10/6/681)); preprint title "An LSTM Acceleration Engine for FPGAs Based on Caffe Framework". Probably the Caffe-based paper you found.
    Not read in full; author list differs between records. *Difference:* a framework front end (Caffe) onto an LSTM accelerator; same idea of a framework-to-FPGA flow, different model family.
17. **Duarte et al. - Fast inference of deep neural networks in FPGAs for particle physics (hls4ml)**, JINST 13 P07027, 2018, DOI 10.1088/1748-0221/13/07/P07027
    ([arXiv 1804.06913](https://arxiv.org/abs/1804.06913)). Keras model to HLS code to FPGA, about 100 ns latency. *Difference:* fully unrolled, fixed networks; ours is an interpreter-driven soft-core system.
18. **David et al. - TensorFlow Lite Micro: embedded machine learning for TinyML systems**, MLSys 2021
    ([link](https://proceedings.mlsys.org/paper_files/paper/2021/hash/6c44dc73014d66ba49b28d483a8f8b0d-Abstract.html)). The runtime we extend with custom ops.

## B. Informal (preprints, theses, abstracts, project pages): read, but cite with care

1. **Morcos - NengoFPGA: an FPGA backend for the Nengo neural simulator**, MASc thesis, University of Waterloo, 2019
   ([UWSpace](https://uwspace.uwaterloo.ca/handle/10012/14923)). Extends the FPT 2018 work; reports 10x to 484x speed-up and 2.4x to 9.5x lower power vs a Jetson TX1 GPU for 64 to
   4096 neurons. Detailed and very close to this project: **worth reading in full** (I have not read it; numbers are from a search summary; also [project page](https://www.nengo.ai/nengo-fpga/)).
2. **Aizaz et al. - FeNN-DMA: a RISC-V SoC for SNN acceleration**, arXiv 2511.00732 ([link](https://arxiv.org/abs/2511.00732v1)). Follow-up for UltraScale+ with DMA; SHD and N-MNIST. Preprint.
3. **Li, Hayashida - A RISC-V soft-core processor with custom VLIW extension for SNN accelerator**, IEICE technical report, Dec 2022, pp. 86-91
   ([abstract](https://ken.ieice.org/ken/paper/20221203PCP7/eng/)). Workshop-level report, only the abstract seen.
4. **Berzish, Tripp - FPGA design for NEF models**, poster abstract, BMC Neuroscience 2014 ([link](https://bmcneurosci.biomedcentral.com/articles/10.1186/1471-2202-15-S1-P21)). Early time-multiplexed FPGA design for NEF; abstract only.
5. **Isik - A survey of spiking neural network accelerator on FPGA**, arXiv 2307.03910 ([link](https://arxiv.org/abs/2307.03910)). No journal found. Useful as a map of the field; do not cite as peer-reviewed.
6. **Polito master's thesis - sparse LSTM accelerator with HLS on Zynq** ([link](https://webthesis.biblio.polito.it/14465/)); **Purdue dissertation - hardware architectures for LSTM**
   ([link](https://docs.lib.purdue.edu/dissertations/AAI10188911)). Theses: structure and scope examples.
7. **Chang, Culurciello et al. - Recurrent neural networks hardware implementation on FPGA**, arXiv 1511.05552 ([link](https://arxiv.org/abs/1511.05552)). Early RNN-on-FPGA preprint.
8. **NIR - Neuromorphic Intermediate Representation**, arXiv 2311.14641 ([link](https://arxiv.org/abs/2311.14641)). A common format between SNN simulators (including Nengo) and hardware; I believe it was later
   published in a journal: check. Relevant to the question of an interchange format versus our TFLite route.
9. **The group's own work (not citable as papers):** Dolev's Nengo accelerator and driver (PYNQ overlay) and Gabi's LSTM project
   ([repo](https://github.com/mannesGa/NNAccel/tree/i2s2)); cite as technical reports or repositories, or ask for a publication.
10. An LSTM follow-up by Manor/Greenberg group in IEEE TCAS-I, suggested by one search, could **not** be confirmed.
