"""Builds docs/thesis/perplexity_package/: everything the user needs to get a full, independent judgement from Perplexity by hand.

    python docs/thesis/agents/tools/make_perplexity_package.py

Nothing is sent anywhere: the user pastes or attaches the files in Perplexity themselves. Rebuild after every change of the paper.
"""
import datetime
import glob
import os
import re
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import loop  # noqa: E402

AG = loop.AG
ROOT = loop.ROOT
OUT = os.path.join(ROOT, "docs", "thesis", "perplexity_package")
NL = chr(10)


def rd(path):
    return open(path, encoding="utf-8").read()


def history():
    """Plain-language log of the automatic review rounds: findings, decisions, verdicts."""
    out = ["# History of the automatic review loop (so the judge can see what was already checked)", ""]
    out.append("Reviewer: an independent Claude subagent (a different model from the writer). Judge in the loop: a Claude subagent with web search. "
               "Perplexity (you) is the external, independent check on top of it.")
    out.append("")
    gdir = os.path.join(AG, "inbox", "gemini")
    rounds = sorted(int(re.match(r"R(\d+)\.json", f).group(1)) for f in os.listdir(gdir) if re.match(r"R\d+\.json", f))
    if not rounds:
        out.append("(no round yet)")
    for n in rounds:
        g = loop.jload(os.path.join(gdir, "R%d.json" % n))
        t = loop.jload(os.path.join(AG, "triage", "R%d.json" % n), {"findings": {}})
        out.append("## Round %d (paper version %s): %d findings" % (n, g["paper_hash"], len(g["findings"])))
        low = [f for f in g["findings"] if f["severity"] == "low"]
        for f in [f for f in g["findings"] if f["severity"] != "low"]:
            d = t["findings"].get(f["id"], {})
            out.append("- %s [%s/%s] %s: %s -> author decision: %s%s%s" % (
                f["id"], f["type"], f["severity"], f.get("location", ""), f.get("problem", ""), d.get("decision") or "undecided",
                (" (%s)" % d["reason"]) if d.get("reason") else "", (" | judge verdict: %s" % d["verdict"]) if d.get("verdict") else ""))
        out.append("(plus %d low-severity wording findings, all decided; not listed)" % len(low))
        out.append("")
    out.append("The internal judge's comparison with the literature is deliberately NOT included here, so that your judgement is independent.")
    return NL.join(out) + NL


def main():
    c = loop.cfg()
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    text, h, paper, refs = loop.build_package(c)  # also regenerates FACTS.md
    stamp = datetime.date.today().isoformat()
    files = {}
    files["02_PAPER_full_source.tex.txt"] = "".join("%% ===== %s =====%s%s%s" % (k, NL, v, NL) for k, v in paper.items())
    files["03_FACTS.md"] = rd(os.path.join(AG, "FACTS.md"))
    files["04_CONTRIBUTIONS.md"] = rd(os.path.join(AG, "CONTRIBUTIONS.md"))
    files["05_REFERENCES_with_DOIs.md"] = "# Bibliography entries of the paper (all DOIs verified against Crossref)" + NL + NL + refs + NL
    acc = os.path.join(ROOT, "docs", "accel_tflm_integration")
    files["06_RESULTS_sweep.md"] = rd(os.path.join(acc, "board_run_2026-10-18", "sweep_results.md"))
    files["07_CAPACITY_RESULTS.md"] = rd(os.path.join(ROOT, "docs", "accel_limits", "RESULTS.md"))
    files["08_INTEGRATION_README.md"] = rd(os.path.join(acc, "README.md")) + NL + NL + "# Vivado project check" + NL + rd(os.path.join(acc, "vivado_project_check.md"))
    files["09_RELATED_WORK_NOTES.md"] = rd(os.path.join(ROOT, "docs", "related_work", "related_work.md"))
    files["10_LOOP_HISTORY.md"] = history()
    prompt = loop.prompt_body("perplexity_full_context.md")
    files["01_PROMPT_PASTE_THIS.md"] = prompt + NL
    for name, body in files.items():
        open(os.path.join(OUT, name), "w", encoding="utf-8").write(body)
    allin = prompt + NL * 2 + "=" * 70 + NL + "# MATERIAL (all files, in order)" + NL + "=" * 70 + NL
    for name in sorted(files):
        if name.startswith("01_"):
            continue
        allin += NL + "=" * 70 + NL + "FILE: " + name + NL + "=" * 70 + NL + files[name] + NL
    open(os.path.join(OUT, "ALL_IN_ONE.md"), "w", encoding="utf-8").write(allin)
    sizes = {n: len(open(os.path.join(OUT, n), encoding="utf-8").read()) for n in sorted(os.listdir(OUT))}
    readme = ["# How to get the independent judgement from Perplexity (built %s, paper version %s)" % (stamp, h), "",
              "Nothing in this folder was sent anywhere; you do it by hand, so you decide what leaves your PC.", "",
              "Before you start: check that your university lets you send the unpublished draft to an outside service, and use Perplexity's privacy setting that keeps conversations out of model training (Settings, AI data usage) if your plan has it.", "",
              "## Option A, one paste (simplest)",
              "1. Open Perplexity, choose **Research** (Deep Research) mode if your plan has it; otherwise Pro Search with a strong model.",
              "2. Open `ALL_IN_ONE.md`, copy everything, paste it into the box and send. If Perplexity says the input is too long, use option B.", "",
              "## Option B, prompt plus attachments",
              "1. Paste the content of `01_PROMPT_PASTE_THIS.md` as the message.",
              "2. Attach files `02` to `10` (Perplexity accepts file uploads; if a count or size limit blocks you, attach at least `02`, `03`, `04`, `05`, `06`; the prompt tells it what each file is).", "",
              "## After the answer",
              "1. Save the full answer as `inbox/perplexity/R<n>-compare.md` inside `docs/thesis/agents/` (or just paste it to Claude in chat).",
              "2. Tell Claude: \"Perplexity answered\". Claude will check every DOI it names against Crossref, triage its weaknesses like the reviewer's findings, and edit the paper.",
              "3. The last two lines of its answer (OVERALL VERDICT, MINIMUM ADDITIONS) are read automatically.", "",
              "## Files and sizes (characters)"]
    readme += ["- `%s`: %d" % (n, s) for n, s in sizes.items()]
    open(os.path.join(OUT, "00_READ_ME_FIRST.md"), "w", encoding="utf-8").write(NL.join(readme) + NL)
    zp = OUT + ".zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(OUT)):
            z.write(os.path.join(OUT, f), "perplexity_package/" + f)
    print("built", OUT)
    for n, s in sorted(sizes.items()):
        print("  %-34s %8d chars" % (n, s))
    print("  ALL_IN_ONE.md: %d chars; zip: %s" % (len(allin), zp))


if __name__ == "__main__":
    main()
