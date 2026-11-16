# Open placeholders (\TBD) in the IEEE-format draft

Each one shows in red in the PDF. 29 in total.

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
| sections/00_abstract.tex | 9 |  | one sentence with the main energy result and the final headline contribution, after the energy measurements and the supervisor's decision |
| sections/01_introduction.tex | 10 | INTRODUCTION | credit and cite the group's accelerator and LSTM platform work precisely; the LSTM manuscript of Mannes et al. has no DOI yet |
| sections/01_introduction.tex | 16 | INTRODUCTION | planned contributions: energy per timestep; an integration study with stream-coupled custom instructions on MicroBlaze~V; SCTN neuron support; an application benchmark |
| sections/02_related_work.tex | 4 | RELATED WORK | extend it with the papers collected with the supervisor and re-read every entry in full before submission |
| sections/02_related_work.tex | 10 | The NEF on FPGAs | read the full text of~\cite{morcos2018nef and the associated master's thesis and describe their host-FPGA interface and measurements precisely |
| sections/02_related_work.tex | 17 | SNNs on Microcontrollers and Embedded Inference Stacks | read it and state whether it checks hardware against a reference simulator at spike level |
| sections/02_related_work.tex | 23 | Comparison | state the novelty claim precisely after the literature review; the searches done so far did not find an equivalent flow, which does not prove that none exists |
| sections/02_related_work.tex | 40 | Comparison | energy |
| sections/03_background.tex | 32 | TensorFlow Lite and TFLM | add the TFLM reference (David et al., MLSys 2021); it has no DOI and was left out of the bibliography; decide whether a DOI-less citation is acceptable |
| sections/03_background.tex | 33 | TensorFlow Lite and TFLM | confirm lineage and credit the platform authors precisely |
| sections/04_framework.tex | 72 | The LIF Accelerator Core | credit and describe the original accelerator and its author precisely |
| sections/06_results.tex | 5 | Experimental Setup | state the MicroBlaze clock frequency and the board revision |
| sections/06_results.tex | 48 | Latency | measure the core's start-to-done time directly with the hardware timer |
| sections/06_results.tex | 50 | Latency | repeat with an optimised baseline |
| sections/06_results.tex | 71 | Energy | Energy per timestep of the software and accelerated executions. Plan: measure the board's power at the supply (or with a mains-side meter, as in the FeNN evaluation~\cite{aizaz2025fenn), integrate it over the replay and report the energy pe |
| sections/06_results.tex | 74 | Discussion | final discussion once the energy results and the integration study are available |
| sections/07_conclusion.tex | 6 | CONCLUSIONS AND PLANNED WORK | select and order with the supervisor |
| sections/07_conclusion.tex | 9 | CONCLUSIONS AND PLANNED WORK | verify the capabilities and the tool version needed |
| sections/07_conclusion.tex | 10 | CONCLUSIONS AND PLANNED WORK | decide with the supervisor, and whether an instruction-set extension is wanted |
| sections/07_conclusion.tex | 11 | CONCLUSIONS AND PLANNED WORK | status of the SCTN accelerator and the agreed interface |
| sections/07_conclusion.tex | 13 | CONCLUSIONS AND PLANNED WORK | select benchmark networks |
