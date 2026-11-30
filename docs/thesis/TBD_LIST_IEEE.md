# Open placeholders (\TBD) in the IEEE-format draft

Each one shows in red in the PDF. 41 in total.

| File | Line | Section | What is needed |
|---|---|---|---|
| main.tex | 28 |  | co-authors (supervisor) |
| main.tex | 29 |  | affiliations: department, university |
| main.tex | 30 |  | corresponding author and e-mail |
| main.tex | 31 |  | date |
| main.tex | 31 |  | date |
| main.tex | 31 |  | date |
| main.tex | 31 |  | funding or none |
| main.tex | 35 |  | target journal or conference |
| sections/00_abstract.tex | 7 |  | one sentence with the main energy result and the final headline contribution, after the energy measurements and the supervisor's decision |
| sections/01_introduction.tex | 10 | INTRODUCTION | credit and cite the group's accelerator and LSTM platform work precisely; the LSTM manuscript of Mannes et al. has no DOI yet |
| sections/01_introduction.tex | 16 | INTRODUCTION | contribution title, to be written after implementation and measurement: support for more neuromorphic neuron models, starting with SCTN neurons, behind the same converter and kernel interface; not implemented yet |
| sections/01_introduction.tex | 17 | INTRODUCTION | contribution title, to be written after implementation and verification: a solution for loops, that is, recurrent (feedback) connections in the converted model; the accelerator core already contains a feedback matrix, which is off in this w |
| sections/01_introduction.tex | 18 | INTRODUCTION | other planned contributions, each to become its own item if done: energy per time step; an integration study with stream-coupled custom instructions on MicroBlaze~V; an application benchmark |
| sections/02_related_work.tex | 4 | RELATED WORK | extend it with the papers collected with the supervisor and re-read every entry in full before submission |
| sections/02_related_work.tex | 10 | The NEF on FPGAs | confirm from the SONIC paper the processor (reported by an external reviewer as a MicroBlaze or ARM core running PetaLinux), that only LIF parameters are configurable at run time, the front-end libraries, whether PRONTO compares spike train |
| sections/02_related_work.tex | 10 | The NEF on FPGAs | read the associated master's thesis of Morcos (NengoFPGA; no DOI) and cite it and the NengoFPGA documentation |
| sections/02_related_work.tex | 17 | SNNs on Microcontrollers and Embedded Inference Stacks | read it and state whether it checks hardware against a reference simulator at spike level |
| sections/02_related_work.tex | 23 | Comparison | state the novelty claim precisely after the literature review; the searches done so far did not find an equivalent flow, which does not prove that none exists |
| sections/02_related_work.tex | 41 | Comparison | energy, if measured; otherwise remove |
| sections/03_background.tex | 32 | TensorFlow Lite and TFLM | add the TFLM reference (David et al., MLSys 2021); it has no DOI and was left out of the bibliography; decide whether a DOI-less citation is acceptable |
| sections/03_background.tex | 33 | TensorFlow Lite and TFLM | confirm lineage and credit the platform authors precisely |
| sections/04_framework.tex | 72 | The LIF Accelerator Core | credit and describe the original accelerator and its author precisely |
| sections/04_framework.tex | 77 | Integration with the MicroBlaze | state what was removed from the platform to make room for the core |
| sections/04_framework.tex | 77 | Integration with the MicroBlaze | state why the instruction cache is also disabled |
| sections/05_verification.tex | 4 | VERIFICATION METHODOLOGY | report the spike-train match through the TFLM application, which needs a spike dump, separately from the decoded-output error |
| sections/05_verification.tex | 27 | The Ladder | confirm from the simulation log that all four were caught |
| sections/05_verification.tex | 37 | A Hazard Found Only in RTL Simulation | state exactly which outputs differed and by how much, from the co-simulation log |
| sections/05_verification.tex | 37 | A Hazard Found Only in RTL Simulation | state the original bound and confirm from the HLS report why a directive meant for latency reporting changed the schedule |
| sections/06_results.tex | 5 | Experimental Setup | confirm whether the MicroBlaze has a hardware floating-point unit; the timings point to software floating point |
| sections/06_results.tex | 5 | Experimental Setup | state the MicroBlaze clock frequency and the board revision |
| sections/06_results.tex | 48 | Latency | measure the core's start-to-done time directly with the hardware timer |
| sections/06_results.tex | 50 | Latency | repeat with an optimized baseline |
| sections/06_results.tex | 71 | Energy | Energy per time step of the software and accelerated executions. Plan: measure the board's power at the supply (or with a mains-side meter, as in the FeNN evaluation~\cite{aizaz2025fenn), integrate it over the replay and report the energy p |
| sections/06_results.tex | 74 | Discussion | final discussion once the energy results and the integration study are available |
| sections/07_conclusion.tex | 6 | CONCLUSIONS AND PLANNED WORK | select and order with the supervisor |
| sections/07_conclusion.tex | 9 | CONCLUSIONS AND PLANNED WORK | verify the capabilities and the tool version needed |
| sections/07_conclusion.tex | 10 | CONCLUSIONS AND PLANNED WORK | decide with the supervisor, and whether an instruction-set extension is wanted |
| sections/07_conclusion.tex | 11 | CONCLUSIONS AND PLANNED WORK | status of the SCTN accelerator and the agreed interface |
| sections/07_conclusion.tex | 12 | CONCLUSIONS AND PLANNED WORK | a solution for loops, that is, recurrent (feedback) connections in the converted model: the approach for carrying state from one time step to the next through the converter, the fusion pass and the kernels, and its verification against Neng |
| sections/07_conclusion.tex | 14 | CONCLUSIONS AND PLANNED WORK | select benchmark networks |
| sections/A_registers.tex | 8 | Register Map of the Accelerator Core | one pointer register (at 0x028) is missing from the table: check the generated register header and list it |
