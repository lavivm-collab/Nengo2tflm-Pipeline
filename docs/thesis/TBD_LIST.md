# Open placeholders (\TBD) in the thesis draft

Each one shows in red in the PDF. 35 in total.

| File | Line | Section | What is needed |
|---|---|---|---|
| chapters/00_abstract.tex | 18 | Abstract | one or two sentences with the main quantitative energy result and the final headline contribution, after the energy measurements and the instructor's decision on the main contribution |
| chapters/00_acknowledgments.tex | 4 | Acknowledgments | acknowledgments: supervisor, the colleagues whose accelerator (Dolev) and platform (Gabi) this work builds on, the lab, family |
| chapters/01_introduction.tex | 44 | Research questions | energy measurements pending; confirm whether RQ4 stays in the thesis |
| chapters/01_introduction.tex | 45 | Research questions | depends on the instructor's decision and on the accelerator work of the group |
| chapters/01_introduction.tex | 62 | Contributions | planned contributions: energy per timestep; improved integration (burst transfers, stream-coupled custom instructions on MicroBlaze~V); SCTN neuron support; application benchmark |
| chapters/01_introduction.tex | 69 | Scope and assumptions | state once measured |
| chapters/02_background.tex | 50 | TensorFlow Lite and TensorFlow Lite for Microcontrollers | add the TFLM reference (David et al., MLSys 2021): it has no DOI and was therefore left out of the bibliography; decide whether a DOI-less citation is acceptable here |
| chapters/02_background.tex | 53 | TensorFlow Lite and TensorFlow Lite for Microcontrollers | confirm lineage and credit the group's platform and its authors precisely |
| chapters/03_related_work.tex | 5 | Related Work | extend with the papers collected with the supervisor and with a systematic search before submission, and re-read every entry in full |
| chapters/03_related_work.tex | 21 | The Neural Engineering Framework on FPGAs | read the full text of~\cite{morcos2018nef and the associated master's thesis and describe precisely: their interface between host and FPGA, how networks are mapped, and what they measured |
| chapters/03_related_work.tex | 43 | LSTM accelerators and deployment toolchains | read~\cite{he2021lstm in full and describe its framework interface |
| chapters/03_related_work.tex | 45 | LSTM accelerators and deployment toolchains | confirm this statement by reading the full texts |
| chapters/03_related_work.tex | 61 | Comparison and positioning | energy |
| chapters/03_related_work.tex | 69 | Comparison and positioning | state the novelty claim precisely after the literature review; the searches done so far did not find an equivalent flow, which is not a proof that none exists |
| chapters/05_kernels_accelerator.tex | 56 | Function and interface | credit and describe the original accelerator and its author precisely |
| chapters/07_results.tex | 8 | Experimental setup | state the MicroBlaze clock frequency and the exact board revision |
| chapters/07_results.tex | 70 | Where the time goes | measure the core's start-to-done time directly with the hardware timer |
| chapters/07_results.tex | 77 | Threats to validity of the timing results | repeat with an optimised baseline |
| chapters/07_results.tex | 110 | Energy | Energy per timestep of the software and accelerated executions. Plan: measure the board's power at the supply (or with a mains-side meter, as in the FeNN evaluation~\cite{aizaz2025fenn), integrate over the replay, and report energy per time |
| chapters/07_results.tex | 116 | Discussion | final discussion once the energy results and the integration study are available |
| chapters/08_future_work.tex | 4 | Planned Work | to be decided with the supervisor |
| chapters/08_future_work.tex | 10 | Energy measurement and a fair software baseline | choose the measurement method: supply-rail telemetry of the board, an external meter, or both |
| chapters/08_future_work.tex | 19 | Reducing the integration overhead | verify the exact capabilities of MicroBlaze~V in the tool version used, and the tool version needed |
| chapters/08_future_work.tex | 26 | A RISC-V soft core | confirm the first release that includes it |
| chapters/08_future_work.tex | 28 | A RISC-V soft core | decide with the supervisor between MicroBlaze~V on a newer tool version and an open-source RISC-V core, and whether an instruction-set extension is wanted |
| chapters/08_future_work.tex | 34 | Further neuron models: SCTN | status of the SCTN accelerator work and agreed interface |
| chapters/08_future_work.tex | 42 | Wider model support | evaluate |
| chapters/08_future_work.tex | 49 | Applications and comparison | select benchmark network(s) and the comparison with the ARM-driven design |
| chapters/09_conclusion.tex | 11 | Conclusion | final conclusions after the energy results and the supervisor's decision on the main contribution |
| chapters/B_reproduction.tex | 4 | Reproducing the Results | insert the repository location or archive and the commit used for the thesis results |
| main.tex | 3 |  | ... |
| main.tex | 44 |  | university, faculty and department name |
| main.tex | 48 |  | confirm the final thesis title; this is the working title |
| main.tex | 54 |  | supervisor name and title |
| main.tex | 56 |  | month and year of submission |
