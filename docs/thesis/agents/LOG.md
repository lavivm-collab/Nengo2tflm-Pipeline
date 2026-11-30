# Round log

One section per round. Claude writes it; nobody else edits it.

## Round 0 (2026-11-29): setup
- IEEE-format draft in `docs/thesis/overleaf_ieee/` (28 references, all with DOI; 29 TBD placeholders). Not yet compiled by Claude (no LaTeX available); compile happens in Overleaf.
- FACTS.md generated; CONTRIBUTIONS.md written (3 main, 4 minor, planned items listed).
- Waiting for: the user's compile of the paper on Overleaf and Gemini review round R1.

<!-- Template for each round:

## Round R# (date)
Paper version: git commit / zip name
### Gemini findings
| # | location | type | severity | decision (accept / reject / dispute) | reason or edit made |
### Disputes sent to Perplexity
| dispute file | verdict | change made |
### Perplexity comparison (contribution assessment)
summary, what changed in CONTRIBUTIONS.md and in the paper
### References added after verification
| DOI | verified (yes/no) | where used |
### Open items
-->

## 2026-11-30: automatic loop, rounds 1 to 4 (default mode: Claude subagents, no API credits)
Reviewer: a fresh Claude subagent per round (Opus; the writer is Sonnet). Judge: Claude subagents with web search. Findings per round: R1 43 (9 high), R2 33 (3 high), R3 29 (1 high), R4 23 (0 high, 6 medium). Every finding is in inbox/gemini/R<n>.json (folder name historical) and its decision in triage/R<n>.json.
Judged disputes (all about citation claims, all settled by the cited papers' own abstracts or full texts): CFU Playground 55x-75x; hls4ml about 100 ns; ESE 20x compression; FeNN 16-bit SIMD and Spike-RISC 8-bit weights; FeNN assembly, SHD benchmark, GPU/Loihi latency, wall-socket energy.
Paper errors the loop found and fixed: title and keywords claimed RISC-V (the core is the classic MicroBlaze); inference presented as measurement (core time, capacity limits); capacity range wrong (24,576 to 32,768, not 28,672); FF maximum 25.6 k, not 25.3 k; software time 3.5 to 4.9 ms per neuron; NengoDL described as the basis of the converter (it is not used); spike amplitude error is relative; the longest timed run (153.7 s) is close to the 172 s timer wrap; learning is compiled out but the feedback matrix is present (FACTS.md had said otherwise).
Halt: round limit (4) reached without a clean review (R4 had 6 medium findings, all fixed afterwards; the edited text has not been re-reviewed). Judge comparison (R4): OVERALL VERDICT sufficient if; the minimum additions are in inbox/perplexity/R4-compare.md and STATUS.md. After the judge's positioning advice the related-work section was extended (NIR, NengoFPGA, Spiker+, gem5-Aladdin, LogCA, ReLU versus LIF).
Open: the TBDs (list in ../TBD_LIST_IEEE.md), the minimum additions, a compile in Overleaf, a final review of the edited text (needs a decision to raise the round limit).
