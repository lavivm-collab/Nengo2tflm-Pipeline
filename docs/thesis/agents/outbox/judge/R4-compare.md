You are an independent judge in a writing workflow. Rules: read ONLY the file named in your task and nothing else in the repository; never edit, create or delete any file; do not run commands that change anything; you may use web search and web fetch, but search with short generic queries (topics, titles, authors) and never paste text of the draft into a search; give only sources you actually found.

You are an independent academic evaluator. Evaluate the work described below against the published research literature and against the expectations of a **master's thesis in electrical/computer engineering** (not a PhD, not a journal-publication standard).

Use only sources you can link. For every paper you name, give the title, authors, venue, year, DOI and a link, and say whether you read the abstract only or the full text. Prefer peer-reviewed work (IEEE, ACM, Springer, Elsevier, Frontiers, MDPI, NeurIPS/MLSys proceedings). Do not invent papers or DOIs; if you cannot find a work, say "not found". Search for work from the last ten years on: Nengo or the Neural Engineering Framework on FPGA, microcontrollers or neuromorphic hardware; spiking-neural-network accelerators on soft cores or RISC-V (including custom instructions); deployment of spiking networks through standard embedded ML runtimes such as TensorFlow Lite for Microcontrollers; verification of spiking-neuron hardware against a reference simulator; characterization of accelerator integration overhead.

Tasks:
1. **Contribution by contribution** (every item in CONTRIBUTIONS.md): (a) classify it as *main contribution*, *minor contribution* or *not a contribution* and say why; (b) list the 2 to 4 closest prior works with the specific difference; (c) novelty verdict: *clearly new*, *incremental*, *already done* (name the work); (d) whether the evidence listed is sufficient for the claim.
2. **Sufficiency for a master's thesis**: judge against these criteria and give a rating for each (strong / adequate / weak): well-defined problem; non-trivial design or implementation work by the student (taking into account that it builds on earlier work of the same research group); rigour of evaluation; comparison with prior work; understanding of limitations. Then an overall verdict: *sufficient as is*, *sufficient if the following is added* (list the minimum additions), or *insufficient* (say why).
3. **Positioning**: which claims in the paper are safe, which are at risk of being contradicted by prior work, and which sentences overstate novelty. Quote the sentence.
4. **Missing related work**: important papers the authors should cite, with DOI.
5. **If the planned items were completed** (energy measurement, integration study with stream-coupled custom instructions on a RISC-V core, a second neuron model, an application benchmark): which ones would change the verdict, and in what order of value for effort.

Be direct and critical; do not flatter. State your uncertainty and the limits of your search. Output as numbered sections matching the tasks.

IMPORTANT for automatic processing: the very last two lines of your answer must be exactly
`OVERALL VERDICT: <one of: sufficient as is | sufficient if | insufficient>` and
`MINIMUM ADDITIONS: <semicolon-separated list, or none>`.

=== MATERIAL ===
# Claimed contributions (what Perplexity judges)

Status as of 2026-11-29. "Done" means implemented AND measured in the repository (see FACTS.md). Planned items are listed so the judge can say whether they are needed; they must not be counted as results.

## Work in one paragraph
An automated and verified flow from a Nengo ensemble to a soft-core FPGA system with a runtime-programmable LIF accelerator: a converter that emits a standard TensorFlow Lite model with custom operators, a fusion pass that merges each ensemble into one operator, a TFLM kernel with software and accelerator back ends, a LIF accelerator core (adapted from an accelerator of the research group, which also built the TFLM-with-accelerator platform) integrated with a MicroBlaze on an Ultra96-V2, verified against Nengo at six levels, and measured on the board.

## Main contributions (candidate)
| # | Contribution | Status | Evidence |
|---|---|---|---|
| M1 | Automated Nengo -> standard TFLite/TFLM flow with a fusion pass (no equivalent route found in a limited search; microcontroller SNN work uses bespoke C runtimes) | done | converter, check_fusion, 16 ensembles on the board |
| M2 | Multi-level verification against Nengo, spike for spike, including a hazard found only in RTL co-simulation | done | verification ladder; accelerator output bit-identical to the software kernel in 16/16 cases; max error 1.75e-7 |
| M3 | Runtime-programmable LIF accelerator core integrated with a soft core: one build serves any ensemble up to 32 x 128 | done | board sweep 1-32 neurons, 1-128 dims |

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


=== PAPER TEXT (abstract, introduction, related work, conclusion; LaTeX source) ===
% ===== sections/00_abstract.tex =====
\begin{abstract}
Spiking neural networks (SNNs) promise energy-efficient, event-driven computation, and the Nengo framework makes them practical to build, but running a Nengo model on a small programmable FPGA system still requires manual, per-network hardware work.
This paper presents an automated and verified path from a Nengo model to a soft-core FPGA system with a dedicated accelerator.
A converter turns Nengo ensembles into a standard TensorFlow Lite model whose custom operators carry the neuron and synapse constants, and a graph pass fuses each eligible ensemble into one operator.
A TensorFlow Lite for Microcontrollers (TFLM) kernel executes that operator either in software or on a leaky integrate-and-fire (LIF) accelerator core attached to a MicroBlaze processor over an Advanced eXtensible Interface (AXI) bus on an Ultra96-V2 board; one core, built once, serves a single fused ensemble of up to $32$ neurons and $128$ dimensions that meets the fusion conditions.
The flow is verified at every level against Nengo itself, from a floating-point mirror through high-level-synthesis (HLS) C simulation and register-transfer-level (RTL) co-simulation to the real board; the RTL level exposed a pipelining hazard that C simulation cannot show.
On the board, the accelerator reproduces Nengo's output with a largest error of $1.8\times10^{-7}$ over sixteen ensembles, bit-identical to the software kernel, and is $3\times$ to $61\times$ faster than the software kernel on the same processor (both built without optimization and with caches disabled).
Comparing the end-to-end times with the HLS cycle estimate of the core indicates that the accelerator's own computation is small and that the processor's work around it dominates, which motivates future work on the integration between processor and accelerator.
\TBD{one sentence with the main energy result and the final headline contribution, after the energy measurements and the supervisor's decision}
\end{abstract}

\begin{IEEEkeywords}
Spiking neural networks, Nengo, FPGA, soft-core processor, hardware accelerator, TensorFlow Lite for Microcontrollers, hardware-software codesign.
\end{IEEEkeywords}

% ===== sections/01_introduction.tex =====
\section{INTRODUCTION}
\label{sec:introduction}

Running neural networks close to the sensor, on small battery-powered devices, is limited mainly by energy. Spiking neural networks (SNNs) are attractive for this setting because information is carried by sparse, event-driven spikes, so that computation, and in dedicated hardware also energy, is spent only where activity occurs. Neuromorphic chips such as Loihi~\cite{davies2018loihi} exploit this directly in silicon, and the Nengo ecosystem~\cite{bekolay2014nengo} lets the same model be compiled to several back ends, including Loihi and SpiNNaker~\cite{mundy2015spinnaker,dewolf2020neurorobotics}. Benchmarks of Nengo models on such devices report the energy per inference against CPUs, GPUs and embedded accelerators~\cite{blouw2019kws}, and compare neuromorphic platforms with each other~\cite{yan2021loihispinnaker2}.

Dedicated neuromorphic chips are not the only option. A field-programmable gate array (FPGA) combined with a soft-core processor is a programmable, low-cost platform on which the designer chooses both the software stack and the hardware accelerators. Neural Engineering Framework (NEF) networks, the class of networks Nengo is built around, have been mapped to an embedded FPGA and compared with mobile GPUs~\cite{morcos2018nef}, and RISC-V-based processors have been tailored to SNN simulation~\cite{aizaz2025fenn,akdeniz2025spikerisc}. At the same time, the tiny-machine-learning community has produced software stacks, accelerators and design flows for microcontroller-class systems~\cite{manor2022tflm,prakash2023cfu}, and high-level-synthesis (HLS) flows translate trained networks into FPGA logic~\cite{duarte2018hls4ml}. Long short-term memory (LSTM) accelerators have been built on FPGAs~\cite{guan2017lstm,han2017ese}, while workflows such as ElasticAI address the path from a trained model to running hardware~\cite{qian2023elasticai}.

A researcher who has built a spiking model in Nengo and wants to run it on a small FPGA system still faces three gaps. First, we are not aware of an \emph{automated path} from a Nengo model to the model format of a common embedded inference runtime such as TensorFlow Lite for Microcontrollers (TFLM); NengoDL reaches TensorFlow but not an embedded runtime with spiking operators. Second, accelerators are usually built for one network, or their connection to the processor is specific to one design, so that a new network or neuron count repeats manual work. Third, spiking dynamics are sensitive, since a single missed spike changes the output; without a systematic comparison against the reference simulator at every level, it is hard to know that the deployed network computes what the model specifies.

This paper addresses these gaps for the basic building block of a Nengo model: an ensemble of leaky integrate-and-fire (LIF) neurons with its decoded and synaptically filtered output. It builds on the group's earlier work on a TFLM-based platform with accelerators~\cite{manor2022tflm} and on an existing LIF accelerator core \TBD{credit and cite the group's accelerator and LSTM platform work precisely; the LSTM manuscript of Mannes et al. has no DOI yet}. The key contributions of this paper are as follows.
\begin{itemize}
\item An automated flow from Nengo to TensorFlow Lite: a converter that emits custom operators carrying the neuron and synapse constants, and a graph pass that fuses each qualifying ensemble into one operator (Section~\ref{sec:framework}).
\item A TFLM kernel with two interchangeable back ends, software and accelerator, behind one operator, and the integration of a runtime-programmable LIF accelerator core with a MicroBlaze soft core on an Ultra96-V2 board (Section~\ref{sec:framework}).
\item A multi-level verification methodology against Nengo, from a floating-point mirror to the real board, which exposed a hazard visible only in register-transfer-level (RTL) simulation (Section~\ref{sec:verification}).
\item A characterization of accuracy and latency measured on the board and of resource use from the implemented design, an estimate of the capacity limits from HLS, and an indication, from comparing the measured times with the HLS cycle estimate, that the system around the accelerator rather than the accelerator itself dominates the time per time step (Section~\ref{sec:results}).
\item \TBD{planned contributions: energy per time step; an integration study with stream-coupled custom instructions on MicroBlaze~V; SCTN neuron support; an application benchmark}
\end{itemize}

The rest of the paper is organized as follows. Section~\ref{sec:related} reviews related work, Section~\ref{sec:background} gives the background, Section~\ref{sec:framework} describes the framework, Section~\ref{sec:verification} the verification methodology, Section~\ref{sec:results} the experimental results, and Section~\ref{sec:conclusion} concludes with the planned work.

% ===== sections/02_related_work.tex =====
\section{RELATED WORK}
\label{sec:related}

This section reviews work in five areas close to this paper and closes with a comparison. The review is a first pass; \TBD{extend it with the papers collected with the supervisor and re-read every entry in full before submission}.

\subsection{Nengo and the NEF on Dedicated Hardware}
Nengo~\cite{bekolay2014nengo} was designed to build large functional models with the NEF; its separation of model and simulator has produced several hardware back ends. Mundy et al.~\cite{mundy2015spinnaker} implement the NEF on the SpiNNaker many-core system, and DeWolf et al.~\cite{dewolf2020neurorobotics} run Nengo models on low-power AI hardware for embedded robotics. On Loihi~\cite{davies2018loihi}, Blouw et al.~\cite{blouw2019kws} benchmark a Nengo keyword spotter against CPU, GPU, Jetson TX1 and Movidius implementations (speed, power and energy per inference), Yan et al.~\cite{yan2021loihispinnaker2} compare Loihi with a SpiNNaker~2 prototype, and Lin et al.~\cite{lin2018pldi} describe a compiler that maps spiking networks onto Loihi cores. These works set the \emph{evaluation practice} that this work plans to follow (energy per inference against several baselines) and the \emph{toolchain idea} (compile the same model for several targets), but they target dedicated chips with their own software stacks.

\subsection{The NEF on FPGAs}
The closest prior work is that of Morcos et al.~\cite{morcos2018nef}, who implement NEF networks with online learning on an embedded FPGA with a Python-capable PYNQ platform and compare their designs with mobile-GPU implementations, using an automated search for Pareto-optimal designs. NengoDL~\cite{rasmussen2019nengodl} runs Nengo on TensorFlow and is the closest existing bridge between Nengo and TensorFlow; our converter instead builds custom Keras layers from the solved Nengo model. \TBD{read the full text of~\cite{morcos2018nef} and the associated master's thesis and describe their host-FPGA interface and measurements precisely}
The present work differs in two respects: the model leaves Nengo as a standard TensorFlow Lite file executed by an embedded interpreter, instead of through a PYNQ host program; the accelerator is a runtime-programmable core driven by a soft processor in the same device. In addition, we verify the flow against Nengo at every level (Section~\ref{sec:verification}); we have not yet established whether the prior work did so.

\subsection{SNN Processors, Custom Instructions and RISC-V}
FeNN~\cite{aizaz2025fenn} is a soft vector processor for SNN simulation on FPGA: a RISC-V scalar core coupled through its extension interface to a custom 16-bit single-instruction multiple-data (SIMD) vector unit with stochastic rounding, programmed in assembly and evaluated on a spiking-speech benchmark (latency against an embedded GPU and published Loihi results; energy against the embedded GPU and CPU, measured at the wall socket). Spike-RISC~\cite{akdeniz2025spikerisc}, Wenquxing~22~\cite{wang2026wenquxing} and IzhiRISC-V~\cite{szczerek2025izhirisc} extend a RISC-V core with custom instructions for spiking neurons (LIF with 8-bit weights and custom vector instructions, a streamlined LIF model with a binary stochastic learning rule, and Izhikevich neurons, respectively). Such tightly coupled designs avoid the bus overhead of a peripheral accelerator, but, to our knowledge, they offer no compilation path from Nengo, and some use simplified or different neuron models. The group's SCTN neuron~\cite{bensimon2021sctn,bensimon2021sound}, a low-power digital neuron based on the LIF model, is a further candidate for the flow (Section~\ref{sec:conclusion}).

\subsection{SNNs on Microcontrollers and Embedded Inference Stacks}
SNNs on microcontrollers are usually run by bespoke C code, for example a recurrent LIF network on a Cortex-M4~\cite{boretti2023mcu}; Barchi et al.~\cite{barchi2024activity} reduce spike activity to save energy and latency. For non-spiking models, Manor and Greenberg~\cite{manor2022tflm} extend TFLM with a dedicated accelerator and weight compression for pruned, quantized networks, CFU Playground~\cite{prakash2023cfu} is a framework for designing tinyML accelerators as custom function units on FPGA soft cores (speed-ups of $55\times$ to $75\times$ in its case studies), and hls4ml~\cite{duarte2018hls4ml} translates trained networks into HLS code with latencies of the order of $100\,$ns for a small classifier. Our work keeps the standard interpreter-plus-accelerator structure of the TFLM line but for spiking operators. PRONTO~\cite{matinizadeh2024pronto} is a framework for prototyping and benchmarking SNN hardware; \TBD{read it and state whether it checks hardware against a reference simulator at spike level}.

\subsection{LSTM Accelerators and Deployment Toolchains}
Recurrent networks, the other temporal model considered by the group, have received much hardware attention. Guan et al.~\cite{guan2017lstm} build an LSTM accelerator with a MicroBlaze processor on an AXI bus using HLS, Han et al.~\cite{han2017ese} compress the model size of an LSTM by about $20\times$ (pruning and quantization) and run it on an FPGA with large energy-efficiency gains over CPU and GPU, and He et al.~\cite{he2021lstm} present an FPGA LSTM acceleration engine for deep-learning frameworks. Qian et al.~\cite{qian2023lstm,qian2024jsa} generate parameterized LSTM accelerators for a small FPGA with a sweep of resources, power and energy, and their ElasticAI workflow~\cite{qian2023elasticai} pairs an accelerator generator with a hardware platform for measuring the result. Most of these works generate hardware for one model or model family, whereas our core is programmed at run time. The overhead of deploying an accelerator, as opposed to its raw speed, has been characterized for FPGA accelerators in general by Cooke and Fahmy~\cite{cooke2020latency}; we apply that viewpoint to a spiking accelerator on a soft core.

\subsection{Comparison}
Table~\ref{tab:positioning} positions this paper against selected related work. The gap addressed here is the combination in the last row: an automatic, verified path from Nengo to a standard embedded model format executed on a soft core with a runtime-programmable accelerator. \TBD{state the novelty claim precisely after the literature review; the searches done so far did not find an equivalent flow, which does not prove that none exists}

\begin{table*}[!t]
\centering
\caption{Positioning against selected related work (first pass).}
\label{tab:positioning}
\small
\begin{tabular}{@{}p{3.3cm}p{3.6cm}p{4.6cm}p{4.6cm}@{}}
\toprule
Work & Model source & Execution platform & Evaluation focus \\
\midrule
Morcos et al.~\cite{morcos2018nef} & Nengo (NEF) & FPGA with PYNQ host & speed and power vs.\ mobile GPU \\
Blouw et al.~\cite{blouw2019kws} & Nengo & Loihi, CPU, GPU, Jetson, Movidius & energy per inference \\
FeNN~\cite{aizaz2025fenn} & hand-written assembly & RISC-V soft vector processor & accuracy, latency, energy \\
Spike-RISC~\cite{akdeniz2025spikerisc} & SNN with weights quantized to 8 bits & RISC-V with custom vector instructions for LIF & energy, latency \\
Manor, Greenberg~\cite{manor2022tflm} & TFLite (int8) & MCU with custom accelerator & inference time \\
Qian et al.~\cite{qian2023lstm} & trained LSTM & generated RTL on small FPGA & resources, power, energy \\
\textbf{This paper} & Nengo $\rightarrow$ TFLite & MicroBlaze with runtime-programmable core & accuracy vs.\ Nengo, latency, resources, \TBD{energy} \\
\bottomrule
\end{tabular}
\end{table*}

% ===== sections/07_conclusion.tex =====
\section{CONCLUSIONS AND PLANNED WORK}
\label{sec:conclusion}

This paper presented an automated and verified path from a Nengo ensemble to a soft-core FPGA system with a dedicated accelerator. A converter turns the ensemble into a standard TensorFlow Lite model, a fusion pass reduces each qualifying ensemble to one operator, and a TFLM kernel executes that operator in software or on a LIF accelerator core attached to a MicroBlaze over AXI. The flow was verified at six levels against Nengo itself; the level of RTL simulation exposed a defect, linked to loop pipelining, that C simulation did not show. On the Ultra96-V2 board the accelerator reproduced Nengo's output over sixteen ensembles up to the core's full capacity of $32$ neurons and $128$ dimensions with a largest error of $1.8\times10^{-7}$, produced output bit-identical to that of the software kernel, and was between $3\times$ and $61\times$ faster than the software kernel on the same processor (both unoptimized, caches disabled). The end-to-end measurements, together with the HLS cycle estimate of the core, indicate that the accelerator's own computation is small and that the processor's work around it dominates the time per time step, which grows with the number of dimensions; a direct measurement of the core's own time is still to be made. HLS estimates from the capacity study indicate that a much larger core, for example $1792$ neurons with $16$ dimensions, would fit within half of the device's block RAM; this configuration was not built or run.

Limitations remain and define the continuation. The energy per time step is not yet measured, the software baseline is unoptimized, only single-ensemble models run on the accelerator, the evaluation uses synthetic networks, and the soft core is not yet a RISC-V core. The planned work addresses these points. \TBD{select and order with the supervisor}
\begin{itemize}
\item \emph{Energy and a fair baseline.} Measure energy per time step and per synaptic event for both back ends, following the neuromorphic benchmarks~\cite{blouw2019kws} and the FeNN evaluation~\cite{aizaz2025fenn}, after optimizing the software baseline (compiler optimization, caches, hardware floating point).
\item \emph{Reducing the integration overhead.} Compare the register-bus integration with burst or direct-memory-access (DMA) transfers and with a stream-coupled integration through the stream (get/put) links of the classic MicroBlaze or a custom-instruction interface of a RISC-V core such as MicroBlaze~V \TBD{verify the capabilities and the tool version needed}, measuring latency and energy of each.
\item \emph{A RISC-V soft core.} MicroBlaze~V in a newer Vivado release, or an open-source RISC-V core with the existing tools, with a re-verification of the integration including the address mapping \TBD{decide with the supervisor, and whether an instruction-set extension is wanted}.
\item \emph{Further neuron models.} The SCTN neuron~\cite{bensimon2021sctn,bensimon2021sound}: a new fused operator and kernel, an agreed register contract with the accelerator work of the group, and a verification reference, since Nengo has no SCTN \TBD{status of the SCTN accelerator and the agreed interface}.
\item \emph{Wider model support.} Ensembles without a synapse (the core can execute them; the pass should fuse them), a software fallback for additional ensembles in one model, recurrence and learning, a decode stage that processes only the neurons that spiked, and a fixed-point core.
\item \emph{Applications.} A real temporal-processing task such as keyword spotting~\cite{blouw2019kws,yan2021loihispinnaker2}, a comparison with an LSTM accelerator on the same platform~\cite{guan2017lstm,qian2023lstm}, and a comparison with the group's ARM-driven accelerator design \TBD{select benchmark networks}.
\end{itemize}


=== REFERENCES ===
bekolay2014nengo: T. Bekolay and J. Bergstra and E. Hunsberger and T. DeWolf and T. C. Stewart and D. Rasmussen and X. Choo and A. R. Voel. "Nengo: a {Python} tool for building large-scale functional brain models". Front. Neuroinform.}, volume = {7}, number = {48}, year = {2014, . DOI 10.3389/fninf.2013.00048
rasmussen2019nengodl: D. Rasmussen. "{NengoDL}: combining deep learning and neuromorphic modelling methods". Neuroinformatics}, volume = {17}, number = {4}, pages = {611--628}, year = {2019, . DOI 10.1007/s12021-019-09424-z
morcos2018nef: B. Morcos and T. C. Stewart and C. Eliasmith and N. Kapre. "Implementing {NEF} neural networks on embedded {FPGAs}". Proc. Int. Conf. Field-Programmable Technology (FPT)}, pages = {22--29}, month = dec, year = {2018, . DOI 10.1109/FPT.2018.00015
mundy2015spinnaker: A. Mundy and J. Knight and T. C. Stewart and S. Furber. "An efficient {SpiNNaker} implementation of the Neural Engineering Framework". Proc. Int. Joint Conf. Neural Networks (IJCNN)}, pages = {1--8}, month = jul, year = {2015, . DOI 10.1109/IJCNN.2015.7280390
dewolf2020neurorobotics: T. DeWolf and P. Jaworski and C. Eliasmith. "Nengo and low-power {AI} hardware for robust, embedded neurorobotics". Front. Neurorobot.}, volume = {14}, pages = {568359}, month = oct, year = {2020, . DOI 10.3389/fnbot.2020.568359
blouw2019kws: P. Blouw and X. Choo and E. Hunsberger and C. Eliasmith. "Benchmarking keyword spotting efficiency on neuromorphic hardware". Proc. 7th Annu. Neuro-inspired Computational Elements Workshop (NICE)}, pages = {1--8}, year = {2019, . DOI 10.1145/3320288.3320304
yan2021loihispinnaker2: Y. Yan and T. C. Stewart and X. Choo and B. Vogginger and J. Partzsch and S. H{\"o}ppner and F. Kelber and C. Eliasmith . "Comparing {Loihi} with a {SpiNNaker} 2 prototype on low-latency keyword spotting and adaptive robotic control". Neuromorph. Comput. Eng.}, volume = {1}, number = {1}, pages = {014002}, month = jul, year = {2021, . DOI 10.1088/2634-4386/abf150
davies2018loihi: M. Davies and N. Srinivasa and T.-H. Lin and G. Chinya and Y. Cao and S. H. Choday and G. Dimou and P. Joshi and N. Imam. "Loihi: a neuromorphic manycore processor with on-chip learning". IEEE Micro}, volume = {38}, number = {1}, pages = {82--99}, month = jan, year = {2018, . DOI 10.1109/MM.2018.112130359
lin2018pldi: C.-K. Lin and A. Wild and G. N. Chinya and T.-H. Lin and M. Davies and H. Wang. "Mapping spiking neural networks onto a manycore neuromorphic architecture". Proc. 39th ACM SIGPLAN Conf. Programming Language Design and Implementation (PLDI)}, pages = {78--89}, month = jun, year = {2018, . DOI 10.1145/3192366.3192371
aizaz2025fenn: Z. Aizaz and J. C. Knight and T. Nowotny. "{FeNN}: a {RISC-V} vector processor for spiking neural network acceleration". Proc. Neuro Inspired Computational Elements (NICE)}, pages = {1--7}, year = {2025, . DOI 10.1109/NICE65350.2025.11065891
bensimon2021sctn: M. Bensimon and S. Greenberg and Y. Ben-Shimol and M. Haiut. "A new {SCTN} digital low power spiking neuron". IEEE Trans. Circuits Syst. II, Exp. Briefs}, volume = {68}, number = {8}, pages = {2937--2941}, month = aug, year = {2021, . DOI 10.1109/TCSII.2021.3065827
bensimon2021sound: M. Bensimon and S. Greenberg and M. Haiut. "Using a low-power spiking continuous time neuron ({SCTN}) for sound signal processing". Sensors}, volume = {21}, number = {4}, pages = {1065}, month = feb, year = {2021, . DOI 10.3390/s21041065
manor2022tflm: E. Manor and S. Greenberg. "Custom hardware inference accelerator for {TensorFlow Lite} for microcontrollers". IEEE Access}, volume = {10}, pages = {73484--73493}, year = {2022, . DOI 10.1109/ACCESS.2022.3189776
prakash2023cfu: S. Prakash and T. Callahan and J. Bushagour and C. Banbury and A. V. Green and P. Warden and T. Ansell and V. J. Reddi. "{CFU} {Playground}: full-stack open-source framework for tiny machine learning ({TinyML}) acceleration on {FPGAs}". Proc. IEEE Int. Symp. Performance Analysis of Systems and Software (ISPASS)}, pages = {157--167}, month = apr, year = {2023, . DOI 10.1109/ISPASS57527.2023.00024
duarte2018hls4ml: J. Duarte and S. Han and P. Harris and S. Jindariani and E. Kreinar and B. Kreis and J. Ngadiuba and M. Pierini and R. R. "Fast inference of deep neural networks in {FPGAs} for particle physics". J. Instrum.}, volume = {13}, number = {7}, pages = {P07027}, month = jul, year = {2018, . DOI 10.1088/1748-0221/13/07/P07027
guan2017lstm: Y. Guan and Z. Yuan and G. Sun and J. Cong. "{FPGA}-based accelerator for long short-term memory recurrent neural networks". Proc. 22nd Asia and South Pacific Design Automation Conf. (ASP-DAC)}, pages = {629--634}, month = jan, year = {2017, . DOI 10.1109/ASPDAC.2017.7858394
han2017ese: S. Han and J. Kang and H. Mao and Y. Hu and X. Li and Y. Li and D. Xie and H. Luo and S. Yao and Y. Wang and H. Yang and. "{ESE}: efficient speech recognition engine with sparse {LSTM} on {FPGA}". Proc. ACM/SIGDA Int. Symp. Field-Programmable Gate Arrays (FPGA)}, pages = {75--84}, month = feb, year = {2017, . DOI 10.1145/3020078.3021745
qian2023lstm: C. Qian and T. Ling and G. Schiele. "Energy efficient {LSTM} accelerators for embedded {FPGAs} through parameterised architecture design". Architecture of Computing Systems (ARCS 2023)}, series = {Lecture Notes in Computer Science}, publisher = {Springer}, pages = {3--17}, year = {2023, . DOI 10.1007/978-3-031-42785-5_1
qian2024jsa: C. Qian and T. Ling and G. Schiele. "Exploring energy efficiency of {LSTM} accelerators: a parameterized architecture design for embedded {FPGAs}". J. Syst. Archit.}, volume = {152}, pages = {103181}, month = jul, year = {2024, . DOI 10.1016/j.sysarc.2024.103181
qian2023elasticai: C. Qian and T. Ling and G. Schiele. "{ElasticAI}: creating and deploying energy-efficient deep learning accelerator for pervasive computing". Proc. IEEE Int. Conf. Pervasive Computing and Communications Workshops (PerCom Workshops)}, pages = {297--299}, month = mar, year = {2023, . DOI 10.1109/PerComWorkshops56833.2023.10150398
he2021lstm: D. He and J. He and J. Liu and J. Yang and Q. Yan and Y. Yang. "An {FPGA}-based {LSTM} acceleration engine for deep learning frameworks". Electronics}, volume = {10}, number = {6}, pages = {681}, month = mar, year = {2021, . DOI 10.3390/electronics10060681
akdeniz2025spikerisc: I. Akdeniz and S. A. Wasif and P. R. Genssler and H. Amrouch. "{Spike-RISC}: algorithm/{ISA} co-optimization for efficient {SNNs} on {RISC-V}". IEEE Access}, volume = {13}, pages = {104666--104678}, year = {2025, . DOI 10.1109/ACCESS.2025.3577946
wang2026wenquxing: J. Wang and J. Zong and R. Wu and B. Liu and X. Chen and G. Chen and D. Zhao. "Wenquxing 22: a highly efficient neuromorphic accelerator by {RISC-V} customized instruction extension for spiking neural network ({RV-SNN} 1.0), streamlined {LIF} model and binary stochastic {STDP}". Chin. J. Electron.}, volume = {35}, number = {2}, pages = {453--461}, month = mar, year = {2026, . DOI 10.23919/cje.2024.00.309
szczerek2025izhirisc: W. J. Szczerek and A. Podobas. "{IzhiRISC-V}: a {RISC-V}-based processor with custom {ISA} extension for spiking neuron networks processing with {Izhikevich} neurons". Proc. SC '25 Workshops}, pages = {1667--1675}, month = nov, year = {2025, . DOI 10.1145/3731599.3767529
cooke2020latency: R. A. Cooke and S. A. Fahmy. "Characterizing latency overheads in the deployment of {FPGA} accelerators". Proc. Int. Conf. Field-Programmable Logic and Applications (FPL)}, pages = {347--352}, month = aug, year = {2020, . DOI 10.1109/FPL50879.2020.00064
matinizadeh2024pronto: S. Matinizadeh and A. Das. "An open-source and extensible framework for fast prototyping and benchmarking of spiking neural network hardware". Proc. Int. Conf. Field-Programmable Logic and Applications (FPL)}, pages = {250--256}, month = sep, year = {2024, . DOI 10.1109/FPL64840.2024.00042
boretti2023mcu: C. Boretti and L. Prono and C. Frenkel and G. Indiveri and F. Pareschi and M. Mangia and R. Rovatti and G. Setti. "Event-based classification with recurrent spiking neural networks on low-end micro-controller units". Proc. IEEE Int. Symp. Circuits and Systems (ISCAS)}, pages = {1--5}, month = may, year = {2023, . DOI 10.1109/ISCAS46773.2023.10181998
barchi2024activity: F. Barchi and E. Parisi and L. Zanatta and A. Bartolini and A. Acquaviva. "Energy efficient and low-latency spiking neural networks on embedded microcontrollers through spiking activity tuning". Neural Comput. Appl.}, volume = {36}, number = {30}, pages = {18897--18917}, year = {2024, . DOI 10.1007/s00521-024-10191-5

