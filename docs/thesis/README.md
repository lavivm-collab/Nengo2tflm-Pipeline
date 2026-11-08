# Thesis draft (LaTeX, for Overleaf)

## Upload to Overleaf
1. Overleaf, *New Project*, *Upload Project*, choose `docs/thesis/thesis_overleaf.zip` (main.tex is at the root of the zip).
2. Menu, *Compiler*: **pdfLaTeX** (default). *Main document*: `main.tex`. Recompile twice (references and table of contents).
3. Every unfinished place shows in **red** as `[TBD: ...]`. `TBD_LIST.md` lists all of them (35) with file, line and section.

## What is in the project
| Path | Content |
|---|---|
| `main.tex` | document class `report`, packages, title page, order of the chapters, `\TBD{}` and `\code{}` macros |
| `chapters/` | abstract, acknowledgments, abbreviations, 1 Introduction, 2 Background, 3 Related work, 4 Flow (converter, fusion), 5 Kernels / accelerator / integration, 6 Verification, 7 Results, 8 Planned work, 9 Conclusion, appendices A (register map), B (reproduction), C (pitfalls) |
| `refs.bib` | 21 references, **only those with a DOI** (IEEE style via `IEEEtran`); two works without a DOI (TFLM, MLSys 2021; Legendre Memory Units, NeurIPS 2019) were left out on purpose and are marked `\TBD` where they would be cited |
| `figures/`, `tables/` | the timing chart, the capacity chart and the two big tables, generated from the measured data by `tools/make_tables.py` (the numbers are never typed by hand) |
| `tools/lint_tex.py` | static check (balanced environments, citation keys, labels, missing files, DOI in every bib entry) |

## Important: what was and was not checked
* The project was **not compiled by me** (no LaTeX installation was available). `tools/lint_tex.py` passes (no missing files, citation keys or labels, all bib entries have a DOI and are cited), but a first compile on Overleaf may show small errors; send me the log and I will fix them.
* All numbers in the Results chapter come from the board runs and reports in `docs/accel_tflm_integration/` and `docs/accel_limits/`.
* Claims about related work come from abstracts and search summaries; only FeNN and the Duisburg LSTM paper were read in full. Chapter 3 says so and has `\TBD`s for the re-reading.
* The thesis title, university, supervisor, dates, acknowledgments and the final choice of the main contribution are placeholders.

## Reference policy
"Only references with a formal DOI" was implemented as: every entry in `refs.bib` has a DOI, in IEEE style. If you meant **only works published by IEEE** (DOI prefix 10.1109), the 9 that remain are: Morcos (FPT 2018), Mundy (IJCNN 2015), Davies (IEEE Micro), Aizaz (NICE 2025), Bensimon (TCAS-II), Prakash (ISPASS), Guan (ASP-DAC), Qian ElasticAI (PerCom Workshops), Manor and Greenberg (IEEE Access); the text then needs the other citations removed.

## Regenerating tables and figures
```
.venv/Scripts/python.exe docs/thesis/overleaf/tools/make_tables.py     # from the repository root
python docs/thesis/overleaf/tools/lint_tex.py
```
After editing the project, rebuild the zip (it is just the contents of `docs/thesis/overleaf/`).
