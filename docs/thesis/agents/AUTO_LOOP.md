# Automatic loop (default: three Claude roles on your Claude plan, no API credits)

Claude Code is the **writer** (the only one who edits the paper). A **reviewer** (a fresh Claude subagent, run on a different model tier from the writer) reports diction and correctness problems as JSON. A **judge** (a Claude subagent with web search) rules on disputes and, at the end, judges the work against the literature. `tools/loop.py` is the bookkeeping: it builds the review package, records findings, decisions and verdicts, runs the deterministic checks and computes the stop milestones. Nothing is sent to Google, Perplexity or any other outside service; the subagents run inside your Claude Code session and count against your plan's usage limits.

## Setup
None. Say **"run the loop"**. The alternative backends (Gemini CLI, Gemini or Perplexity API, manual Perplexity) are kept in `config.json` (`"backend"`), see the end of this file.

## How the writer drives a round
1. `loop.py review`: writes `outbox/reviewer/R<n>.md` (instructions, FACTS.md, references and the paper source) and exits with code **4** ("waiting for a subagent").
2. The writer starts a fresh reviewer subagent with the instruction to read only that file and answer with the JSON array only; it saves the answer verbatim as `inbox/reviewer_raw/R<n>.json` and runs `loop.py review` again, which validates and normalises it into `inbox/gemini/R<n>.json` (the folder name is historical) and records the paper hash the reviewer saw.
3. `loop.py triage-init`; the writer decides every finding in `triage/R<n>.json`: **accept** (edits the paper, adds the fact to FACTS.md if it is a true and traceable number), **reject** (with a reason), **dispute** (counter-argument and evidence), or **needs_user** (a fact or measurement only the user has).
4. `loop.py disputes` and `loop.py arbitrate`: for each dispute the loop writes `outbox/judge/R<n>-<id>.md`; the writer starts a judge subagent with web access, saves its answer as `inbox/perplexity/R<n>-<id>.md`, reruns, and applies the verdict.
5. `loop.py compare` (on a stable version): the judge subagent compares the work against the literature, classifies main and minor contributions and gives a verdict on master's-level sufficiency.
6. `loop.py verify-refs`: every DOI named by a judge is checked against Crossref; only verified entries may be used.
7. `loop.py status`: computes the milestones and writes `STATUS.md`.

## Independence measures (a same-vendor loop is weaker than three vendors, so these matter)
- the reviewer subagent starts with an empty context: it sees only the review package, not the writer's reasoning or earlier rounds;
- the reviewer runs on a different model tier from the writer;
- the reviewer is told to read one file only and to change nothing (a soft rule: the subagent could read other files, so the instruction is stated in its header and the writer checks that its answer is JSON only);
- the judge is a separate subagent with web search and must give a link and a DOI for every source; every DOI is then verified against Crossref by a script, not by a model;
- numbers are checked by a script (`audit_numbers.py`), not by a model;
- **the final, independent check is yours:** the folder `docs/thesis/perplexity_package/` contains a full-context prompt and all material for an external judgement by Perplexity, which you paste yourself (see its `00_READ_ME_FIRST.md`).

## Stop milestones (computed from files, none by opinion)
| Milestone | Condition |
|---|---|
| M1 | the paper's lint and the **number audit** pass (every number in the paper is in FACTS.md or justified in `numbers_allow.txt`) |
| M2 | every finding of the latest round is decided and settled (none open) |
| M3 | **the current version** of the paper (hash match) was reviewed and the review has no high or medium finding |
| M4 | **the current version** was judged "sufficient as is" or "sufficient if" |
| M5 | no halt condition |
The loop ends with **DONE** when M1 to M5 hold. Any edit changes the hash, so a re-review and a re-judgement of the final text are forced.

## Halt conditions (the loop stops and reports)
- the round limit (default 4) is reached without a clean review;
- the call budget (default 60) is used up;
- no progress: the number of high/medium findings did not decrease over two rounds;
- the judge says the work is **insufficient** (the minimum additions are listed: they usually need new measurements, which the loop cannot make);
- a missing file or an unparseable answer.

## What the loop cannot finish (listed in `STATUS.md`, "Needs the user")
- the red `\TBD{}` placeholders (university, supervisor, credit of the group's earlier work, dates, facts only you hold, such as the details of the RTL co-simulation log);
- new measurements: energy, optimised baseline, core time, a RISC-V core, SCTN, an application;
- compiling in Overleaf, the decision to disclose AI use and the supervisor's reading.

## Limits to know
- The number audit checks that each number in the paper exists somewhere in FACTS.md; it does not check that the number is used in the right sentence. The reviewer is asked to check that.
- Subagents use your plan's usage allowance. A review reads about 70,000 characters of package; a judge with web search is more expensive. The loop is designed for few rounds.
- A model reviewing text written by a model of the same family can share its blind spots; that is why the external Perplexity check is prepared for you.

## Other backends (kept for later)
`config.json`: `gemini.backend` = `subagent` (default) | `cli` (Gemini CLI signed in with a university account) | `api`; `perplexity.backend` = `subagent` (default) | `manual` (outbox/inbox pasted by you) | `api`. These need `"allow_external_send": true` because they send the draft to an outside service; the default does not. Keys are never stored in the repository (environment variable or `~/.thesis_agents.env`).
