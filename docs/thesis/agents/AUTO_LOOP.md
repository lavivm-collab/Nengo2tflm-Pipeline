# Automatic loop (Claude runs it; the user sets it up once)

Claude Code runs `tools/loop.py` in its session: it asks Gemini to review the paper, decides on every finding itself (accept, reject, dispute), edits the paper, sends the disputes to Perplexity, asks Perplexity to judge the work, verifies the references, and repeats until a stop milestone is reached. The user is needed only for the one-time setup and for the facts and measurements the loop cannot produce.

## One-time setup (the user), using the university Gemini plan
Gemini runs through the **Gemini CLI**, signed in with the university Google account, so it uses the plan and needs no API key. Perplexity runs in **manual** mode by default (a few pastes per round, no API cost); an API mode exists if you prefer.
1. **Permission.** Confirm that the university allows sending the draft to Google and Perplexity. For a university (Workspace for Education) account, Google's education terms say, as far as I could see, that the data is not used to train models; check your institution's terms.
2. **Install the Gemini CLI** (needs Node.js, which is on your PC): `npm install -g @google/gemini-cli`. Run `gemini` once in a terminal, choose *Sign in with Google*, and sign in with the **university account** in the browser. Whether a university account may use the CLI depends on how the university configured Workspace; if sign-in is refused, tell Claude (fallbacks: an API key from Google AI Studio with its free-tier limits and data-use caveat, or the manual relay of `STEPS.md`).
3. **Consent.** In `config.json` set `"allow_external_send": true`. Without it the tool refuses every call.
4. **Perplexity** (default, `"backend": "manual"`): nothing to install. When the loop needs a verdict it writes `outbox/perplexity/<name>.md`, stops and tells you; you paste that file into Perplexity, save its answer as `inbox/perplexity/<name>.md` and say "continue". To automate this too: set `"backend": "api"`, create a Perplexity API key and put `PERPLEXITY_API_KEY=...` in `C:\Users\<you>\.thesis_agents.env` (the API is billed separately from the Pro app).
5. Say **"run the loop"**. Claude starts with `check-api` (a tiny test call).

The loop pauses only at the Perplexity steps (manual mode), at the halt conditions, and when it needs a fact or measurement from you.

## What one round does (all automatic except the writing decisions, which are Claude's own)
1. `review`: Gemini reviews the current paper source against `FACTS.md` and returns findings as JSON (diction and correctness, severity, quote, fix).
2. Claude triages every finding in `triage/R<n>.json`: accept (edits the paper), reject (reason), dispute (counter-argument with evidence), or needs_user (a fact or measurement only the user can supply).
3. `disputes` + `arbitrate`: Perplexity rules on each dispute with sources; Claude applies the verdict.
4. `compare` (after the first round and again on the final version): Perplexity judges main and minor contributions against other papers and says whether the work justifies a master's thesis, with the minimum additions.
5. `verify-refs`: every DOI Perplexity names is checked against Crossref; only verified entries are used.
6. `status`: computes the milestones and writes `STATUS.md`.

## Stop milestones (all computed from files, none by opinion)
| Milestone | Condition |
|---|---|
| M1 | the paper builds into a package and the lint passes |
| M2 | every finding of the latest round is decided and settled (none open) |
| M3 | **the current version** of the paper (hash match) was reviewed by Gemini and the review has no high or medium finding |
| M4 | **the current version** was judged by Perplexity as "sufficient as is" or "sufficient if" |
| M5 | no halt condition |
The loop ends with **DONE** when M1 to M5 hold. Any edit changes the hash, so a re-review and a re-judgement of the final text are forced.

## Halt conditions (the loop stops and reports to the user)
- the round limit (default 4) is reached without a clean review;
- the API call budget (default 60) or the per-call size limit is used up;
- no progress: the number of high/medium findings did not decrease over two rounds;
- Perplexity judges the work **insufficient** (the minimum additions are listed: they usually need new measurements, which the loop cannot make);
- an API error, a missing key or a missing consent flag.

## What the loop cannot finish (listed in `STATUS.md`, "Needs the user")
- the red `[TBD]` placeholders (university, supervisor, credit of the group's earlier work, dates);
- new measurements: energy, optimised baseline, core time, a RISC-V core, SCTN, an application;
- the decision to disclose AI use and the final read by the supervisor.

## Cost
With the CLI and the manual Perplexity mode there is **no API cost**; usage counts against your plan's limits (Google lists daily request caps per plan for the CLI). If you switch to the APIs: a review call sends about 100,000 characters (about 25,000 to 30,000 tokens) and gets a few thousand tokens back; an arbitration call is small; a comparison with `sonar-deep-research` is the most expensive call (the sources I found suggest of the order of a dollar or less). A full loop of up to four rounds should therefore cost a few dollars in total, but prices change and some pricing pages disagree: check the providers' current pricing and set spending limits. The call budget in `config.json` caps the number of calls.

## Safety
- Gemini and Perplexity never edit the paper; only Claude does.
- Nothing is sent without `allow_external_send`; keys are read from the environment or the env file and are never printed or logged; every call is logged (service, model, sizes) in `api_usage.jsonl`.
- `--mock` tests the whole machinery with canned answers and sends nothing.
