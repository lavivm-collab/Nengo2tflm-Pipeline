# Step by step (for the user): MANUAL mode

> The automatic mode, where Claude runs the whole loop itself, is described in `AUTO_LOOP.md` (one-time setup of keys and consent, then "run the loop"). The manual mode below needs no keys and no cost.

Roles: Claude Code writes (only writer, source of truth), Gemini Pro reviews diction and correctness, Perplexity judges disputes and the worth of the work. You are the relay: you carry files between them. You never edit the paper.

## Step 0: one-time checks (5 minutes)
1. Confirm that the university allows sending the draft to external AI services, and that you will disclose AI use (IEEE asks for this). If unsure, ask the supervisor.
2. Make sure you have access to Gemini Pro and Perplexity (the web apps are enough).

## Step 1: compile the paper (Overleaf)
1. Overleaf, New Project, Upload Project, `docs/thesis/thesis_overleaf_ieee.zip`. Compiler pdfLaTeX, main document `main.tex`, compile twice.
2. If it shows errors, copy the log and give it to Claude. Claude fixes them and gives you a new zip. Do not fix anything yourself.
3. When it compiles: Menu, Download, PDF. Save it as `paper_R1.pdf` (R1 = round 1).

## Step 2: Gemini review (round R1)
1. Open Gemini Pro (new chat). Attach `paper_R1.pdf` and `docs/thesis/agents/FACTS.md`.
2. Paste the prompt from `prompts/gemini_review.md` (everything below the line) and send.
3. Copy Gemini's whole answer and save it as `docs/thesis/agents/inbox/gemini/R1.md`.
4. Tell Claude: "R1 Gemini is in the inbox".

## Step 3: Claude triages (you wait)
Claude reads `inbox/gemini/R1.md`, and for every finding decides *accept* (edits the paper), *reject* (reason in `LOG.md`) or *dispute* (writes `disputes/dispute-NNN.md` with the evidence). Numbers are checked against `FACTS.md` and the data, wording changes are applied, and a new zip is built. Claude tells you which disputes need a verdict.

## Step 4: Perplexity decides the disputes
For each `disputes/dispute-NNN.md` Claude lists:
1. Open Perplexity (new thread, Pro Search or research mode if you have it).
2. Paste the prompt from `prompts/perplexity_arbitrate.md` (everything below the line), then paste the full dispute file.
3. Save the answer as `docs/thesis/agents/inbox/perplexity/R1-dispute-NNN.md`.
4. Tell Claude: "R1 verdicts are in the inbox". Claude applies each verdict (or, if it holds a source that contradicts it, asks one more round) and logs it.

## Step 5: Perplexity judges the work (once per major version)
1. Open Perplexity (new thread).
2. Paste `prompts/perplexity_compare.md` (below the line), then `CONTRIBUTIONS.md`, then the abstract, introduction and related-work text of the paper (Claude can give you one file with them if you ask: "prepare the comparison input").
3. Save the answer as `inbox/perplexity/R1-compare.md` and tell Claude.
4. Claude verifies every paper named (DOI check with `tools/verify_refs.py`), reclassifies the contributions, softens overclaims, adds missing related work, and reports whether the verdict is *sufficient*, *sufficient if ...* or *insufficient*, with the list of what to add. This list decides what you do next (for example the energy measurement).

## Step 6: new round
Claude builds `thesis_overleaf_ieee.zip` for the new version and updates `LOG.md`. Upload it to Overleaf as a **new project** (or replace the files), compile, download the PDF as `paper_R2.pdf`, and repeat from Step 2 with R2.

## When to stop
- Gemini's table has no *high* or *medium* correctness findings left that Claude has not fixed or settled by a Perplexity verdict;
- Perplexity's comparison says *sufficient* (or the missing items are done);
- every red `[TBD]` is resolved or consciously left open; `TBD_LIST_IEEE.md` shows what remains.
Then the supervisor reads it.

## Things that need you
- Facts only you have: the university, supervisor, dates, the group's earlier work (credit text), the board measurements that are still missing (energy, optimised baseline, core time). Claude will list them after each round.
- The boards runs: when a result is missing, Claude prepares the run and you connect the board, as before.

## Rules to remember
- One writer: do not paste text from Gemini or Perplexity into the paper. Give it to Claude through the inbox.
- Do not send FACTS.md or the paper to anyone outside these tools.
- If Gemini and Claude disagree and you feel Claude is wrong, say so; the dispute still goes to Perplexity, and you can also ask your supervisor.
