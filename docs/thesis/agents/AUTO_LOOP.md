# Automatic loop (Claude runs it; the user sets it up once)

Claude Code runs `tools/loop.py` in its session: it asks Gemini to review the paper, decides on every finding itself (accept, reject, dispute), edits the paper, sends the disputes to Perplexity, asks Perplexity to judge the work, verifies the references, and repeats until a stop milestone is reached. The user is needed only for the one-time setup and for the facts and measurements the loop cannot produce.

## One-time setup (the user)
1. **Keys.** Create an API key for Gemini (Google AI Studio) and one for Perplexity (API console). Do not paste them anywhere in chat or in the repo. Put them in the file `C:\Users\<you>\.thesis_agents.env` (outside the repository), two lines:
   ```
   GEMINI_API_KEY=...
   PERPLEXITY_API_KEY=...
   ```
   or set them as user environment variables and restart the Claude Code session.
2. **Billing.** The APIs are billed separately from the Gemini Pro and Perplexity Pro apps. Use a paid Gemini tier, not the free tier: the free tier may use prompts to improve Google's products, which is not appropriate for unpublished work. Set a spending limit in each provider's console. Check whether your Perplexity plan still includes API credit (sources disagree).
3. **Consent.** Edit `config.json` and set `"allow_external_send": true`. This is the explicit permission to send the paper text and FACTS.md to Google and Perplexity; without it the tool refuses every call. Confirm first that the university allows it.
4. **Gemini model.** Ask Claude to run `loop.py list-gemini-models` and choose the Pro model; Claude writes it into `config.json`. (The Perplexity endpoint and models are also in `config.json`; Perplexity's changelog says the Sonar chat endpoint is moving to an "Agent API", so `check-api` is run first.)
5. Say: **"run the loop"**.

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

## Cost (rough, unverified estimates)
A review call sends about 100,000 characters (about 25,000 to 30,000 tokens) and gets a few thousand tokens back; an arbitration call is small; a comparison with `sonar-deep-research` is the most expensive call (the sources I found suggest of the order of a dollar or less). A full loop of up to four rounds should therefore cost a few dollars in total, but prices change and some pricing pages disagree: check the providers' current pricing and set spending limits. The call budget in `config.json` caps the number of calls.

## Safety
- Gemini and Perplexity never edit the paper; only Claude does.
- Nothing is sent without `allow_external_send`; keys are read from the environment or the env file and are never printed or logged; every call is logged (service, model, sizes) in `api_usage.jsonl`.
- `--mock` tests the whole machinery with canned answers and sends nothing.
