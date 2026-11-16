# IEEE-format version of the thesis work

`overleaf_ieee/` is the same content as the long-form project in `overleaf/`, re-laid out in the format of the group's TFLM-LSTM paper
(source supplied by the user: `\documentclass[journal]{IEEEtran}`, two columns, uppercase section titles, key-contributions list,
IEEEkeywords, tables and figures in IEEE style). The long-form (report class) version is kept untouched in `overleaf/`.

## Upload
Overleaf, *New Project*, *Upload Project*, `docs/thesis/thesis_overleaf_ieee.zip`. Compiler pdfLaTeX, main document `main.tex`, compile twice.
`IEEEtran.cls` is in the zip (copied from the supplied source). `TBD_LIST_IEEE.md` lists every red placeholder.

## What changed relative to the report version
| Report version | IEEE version |
|---|---|
| 9 chapters + 3 appendices | 7 sections + 1 appendix (register map): Introduction, Related work, Background, Proposed framework, Verification, Experiments and results, Conclusions and planned work |
| `report` class, 1.5 spacing, title page | `IEEEtran` journal, two columns, author block with `\thanks`, running header (`\markboth`), abstract and keywords |
| 21 references | 28 references (7 added: Spike-RISC, Wenquxing 22, IzhiRISC-V, Cooke and Fahmy, PRONTO, Boretti et al., Barchi et al.), all with DOI |
| `bibliographystyle{IEEEtran}` | same (the supplied source uses `ieeetr`, which does not print DOIs; `IEEEtran.bst` prints them) |
| large TikZ figures | figures redrawn at column or page width; result charts regenerated at IEEE size (`tools/make_figures.py`) |
| reproduction appendix, pitfalls appendix | removed from the paper (pitfalls are in the framework section); they remain in the report version |

## Note on the link that came with the request
The link `arnumber=11028132` is the **Spike-RISC** paper (IEEE Access, 2025), whose template (`ieeeaccess.cls`) differs from the source supplied (a TCAS-I style `IEEEtran`
paper by Mannes, Manor and Greenberg). The layout follows the supplied source. If the IEEE Access layout is wanted, the Access template from Overleaf has to replace `IEEEtran.cls` and the front matter.

## Not checked
No LaTeX installation was available, so the project was not compiled; `tools/lint_tex.py` passes (files, citation keys, labels, DOIs). Send the Overleaf log if anything fails.
