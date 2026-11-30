# Loop status (2026-11-30T09:27:21)

| milestone | state |
|---|---|
| M1 paper lint and number audit pass (hash 12a33252617dac19) | yes |
| M2 all findings of round 4 decided and settled (none open) | yes |
| M3 the CURRENT paper version was reviewed and Gemini returned no high/medium finding | no: review is outdated (paper changed since R4) |
| M4 Perplexity judged the CURRENT version: sufficient (as is / if) | no: verdict sufficient if on an older version |
| M5 no halt condition | HALT: round limit (4) reached without a clean review |

API calls used: 11 of 60. Rounds: 4 of 4. Red TBD placeholders left in the paper: 41.

## Needs the user (the loop cannot do these)
- R4-F11: TBD added: whether the MicroBlaze has a hardware FPU must be confirmed by the user.
- R4-F12: TBD added: the user must confirm from the C-simulation log that all four mutants were caught.
- Perplexity's minimum additions: optimized software baseline (-o2, caches, fpu) with re-measured speed-ups
- Perplexity's minimum additions: direct timing breakdown of core compute vs axi-lite vs driver software
- Perplexity's minimum additions: related work and quantitative positioning against nengofpga/morcos 2018, nir, cfu playground and quantisenc/pronto
- Perplexity's minimum additions: precise statement of the student's contribution vs the group's existing accelerator and platform
- Perplexity's minimum additions: one non-synthetic nengo model run end to end
- Perplexity's minimum additions: spike-match statistics reported separately from decoded-output error
- Perplexity's minimum additions: abstract reworded from "nengo model" to "nengo ensemble"
- resolve the 41 red TBD placeholders (facts only the user has): see TBD_LIST_IEEE.md

## Result: HALT: needs the user
