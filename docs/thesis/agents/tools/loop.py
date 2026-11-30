"""Automatic review loop for the paper: Claude (writer, runs this tool) <-> Gemini (reviewer) <-> Perplexity (judge).

Claude Code runs the commands below in its session, does the triage and the editing itself, and stops at the milestones computed by `status`.
Nothing is sent to an outside service unless config.json has "allow_external_send": true (the user's consent).

Commands (all accept --workdir <agents dir> and --mock for tests without keys):
  list-gemini-models           show the models the Gemini key can use (to fill in config.json)
  check-api                    one tiny call to each service
  package                      build build/package.txt (FACTS + references + paper source) and print its hash
  review [--round N]           Gemini reviews the current paper -> inbox/gemini/R<N>.json
  triage-init [--round N]      create triage/R<N>.json (Claude fills the decisions)
  disputes [--round N]         write disputes/R<N>-<id>.md for findings decided "dispute"
  arbitrate [--round N]        Perplexity rules on every dispute -> inbox/perplexity/R<N>-<id>.md
  compare [--round N]          Perplexity judges the work -> inbox/perplexity/R<N>-compare.md
  verify-refs [--round N]      check every DOI named by Perplexity against Crossref
  (backend subagent in config.json: review/arbitrate/compare write outbox files and exit 4; the writer runs a subagent, saves its answer in the inbox, reruns)
  status                       compute the milestones, write STATUS.md, exit code 0 = done, 2 = continue, 3 = halt (needs the user)
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import agents_api as api  # noqa: E402
import verify_refs as vr  # noqa: E402

AG = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(AG)))
MOCK = False


def p(*a):
    return os.path.join(AG, *a)


def cfg():
    return api.load_config(AG)


def paper_dir(c):
    return os.path.join(ROOT, c["paper_dir"].replace("/", os.sep))


def strip_comments(s):
    return "\n".join(re.sub(r"(?<!\\)%.*", "", l) for l in s.split("\n"))


def prompt_body(name):
    t = open(p("prompts", name), encoding="utf-8").read()
    return t.split("\n---\n", 1)[1].strip() if "\n---\n" in t else t


def read_paper(c):
    d = paper_dir(c)
    main = strip_comments(open(os.path.join(d, "main.tex"), encoding="utf-8").read())
    parts = {"main.tex": main}
    for m in re.findall(r"\\input\{([^}]+)\}", main):
        f = m if m.endswith(".tex") else m + ".tex"
        parts[f] = strip_comments(open(os.path.join(d, f), encoding="utf-8").read())
    return parts


def refs_list(c):
    s = open(os.path.join(paper_dir(c), "refs.bib"), encoding="utf-8").read()
    out = []
    for e in re.split(r"\n(?=@)", s):
        m = re.match(r"@\w+\{([^,]+),", e)
        if not m:
            continue

        def fld(n):
            mm = re.search(r"^\s*%s\s*=\s*\{(.*?)\}\s*[,}]?\s*$" % n, e, re.M | re.S)
            return " ".join(mm.group(1).split()) if mm else ""
        out.append("%s: %s. \"%s\". %s, %s. DOI %s" % (m.group(1), fld("author")[:120], fld("title"), fld("journal") or fld("booktitle"), fld("year"), fld("doi")))
    return "\n".join(out)


def build_package(c):
    subprocess.run([sys.executable, os.path.join(HERE, "make_facts.py")], check=True, stdout=subprocess.DEVNULL)
    facts = open(p("FACTS.md"), encoding="utf-8").read()
    paper = read_paper(c)
    refs = refs_list(c)
    body = "\n".join("%% ===== %s =====\n%s" % (k, v) for k, v in paper.items())
    h = hashlib.sha256((body + refs).encode("utf-8")).hexdigest()[:16]
    text = "=== FACTS.md ===\n%s\n\n=== REFERENCES (bibliography entries with DOI) ===\n%s\n\n=== PAPER (LaTeX source, comments removed) ===\n%s\n" % (facts, refs, body)
    return text, h, paper, refs


def current_hash(c):
    paper = read_paper(c)
    body = "\n".join("%% ===== %s =====\n%s" % (k, v) for k, v in paper.items())
    return hashlib.sha256((body + refs_list(c)).encode("utf-8")).hexdigest()[:16]


def next_round():
    n = [int(re.match(r"R(\d+)\.json", f).group(1)) for f in os.listdir(p("inbox", "gemini")) if re.match(r"R\d+\.json", f)]
    return (max(n) + 1) if n else 1


def latest_round():
    n = [int(re.match(r"R(\d+)\.json", f).group(1)) for f in os.listdir(p("inbox", "gemini")) if re.match(r"R\d+\.json", f)]
    return max(n) if n else 0


def jload(path, default=None):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else default


def jsave(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


class WaitForUser(Exception):
    pass


class WaitForSubagent(Exception):
    pass


NL = chr(10)
SUB_HEADER = ("You are an independent %s in a writing workflow. Rules: read ONLY the file named in your task and nothing else in the repository; "
              "never edit, create or delete any file; do not run commands that change anything; %s" + chr(10) * 2)


def pplx_answer(c, kind, name, system, user):
    """Perplexity answer for one task. api: call it. manual: use inbox/perplexity/<name>.md if the user saved it, else write
    outbox/perplexity/<name>.md (prompt + material, ready to paste) and halt."""
    inbox = p("inbox", "perplexity", name + ".md")
    if c["perplexity"].get("backend") == "subagent" and not MOCK:
        if os.path.exists(inbox):
            api.log_call(AG, "judge-subagent", "claude", len(system) + len(user), os.path.getsize(inbox), True)
            return open(inbox, encoding="utf-8").read(), []
        os.makedirs(p("outbox", "judge"), exist_ok=True)
        out = p("outbox", "judge", name + ".md")
        hdr = SUB_HEADER % ("judge", "you may use web search and web fetch, but search with short generic queries (topics, titles, authors) and never paste text of the draft into a search; give only sources you actually found.")
        open(out, "w", encoding="utf-8").write(hdr + system + NL * 2 + "=== MATERIAL ===" + NL + user + NL)
        raise WaitForSubagent("judge: spawn a fresh subagent to read outbox/judge/%s.md and answer exactly as that file asks; save its answer verbatim as inbox/perplexity/%s.md; then run the same command again" % (name, name))
    if MOCK or c["perplexity"].get("backend", "api") in ("api",):
        model = c["perplexity"]["model_compare" if kind == "compare" else "model_arbitrate"]
        return api.perplexity_chat(AG, c, model, system, user, mock=MOCK)
    if os.path.exists(inbox):
        return open(inbox, encoding="utf-8").read(), []
    os.makedirs(p("outbox", "perplexity"), exist_ok=True)
    out = p("outbox", "perplexity", name + ".md")
    open(out, "w", encoding="utf-8").write(system + "\n\n=== MATERIAL ===\n" + user + "\n")
    raise WaitForUser("Perplexity (manual mode): open outbox/perplexity/%s.md, paste the whole file into Perplexity, save its answer as inbox/perplexity/%s.md, then tell Claude to continue" % (name, name))


# ------------------------------------------------------------------------------------------------ commands
def cmd_package(a):
    c = cfg()
    text, h, _, _ = build_package(c)
    os.makedirs(p("build"), exist_ok=True)
    open(p("build", "package.txt"), "w", encoding="utf-8").write(text)
    print("package: %d characters, paper hash %s -> build/package.txt" % (len(text), h))


def cmd_review(a):
    c = cfg()
    n = a.round or next_round()
    text, h, _, _ = build_package(c)
    if c["gemini"].get("backend") == "subagent" and not MOCK:
        rawp = p("inbox", "reviewer_raw", "R%d.json" % n)
        hp = p("outbox", "reviewer", "R%d.hash" % n)
        if not os.path.exists(rawp):
            os.makedirs(p("outbox", "reviewer"), exist_ok=True)
            hdr = SUB_HEADER % ("reviewer", "no web access is needed. Your answer must be only the JSON the instructions ask for.")
            open(p("outbox", "reviewer", "R%d.md" % n), "w", encoding="utf-8").write(hdr + prompt_body("gemini_review_json.md") + NL * 2 + "=== MATERIAL ===" + NL + text)
            open(hp, "w").write(h)
            raise WaitForSubagent("reviewer: spawn a FRESH subagent (different model tier from the writer) to read outbox/reviewer/R%d.md and answer with the JSON array only; save its answer verbatim as inbox/reviewer_raw/R%d.json; then run this command again" % (n, n))
        raw = open(rawp, encoding="utf-8").read()
        h = open(hp).read().strip() if os.path.exists(hp) else h
        api.log_call(AG, "reviewer-subagent", "claude", len(text), len(raw), True)
    else:
        raw = api.gemini_generate(AG, c, prompt_body("gemini_review_json.md"), text, json_mode=True, mock=MOCK)
    items = api.parse_json_loose(raw)
    if isinstance(items, dict):
        items = items.get("findings", [])
    ok_types, ok_sev = {"diction", "correctness", "logic", "citation"}, {"high", "medium", "low"}
    clean = []
    for i, f in enumerate(items, 1):
        f["id"] = "F%d" % i
        f["type"] = str(f.get("type", "")).lower() if str(f.get("type", "")).lower() in ok_types else "correctness"
        f["severity"] = str(f.get("severity", "")).lower() if str(f.get("severity", "")).lower() in ok_sev else "medium"
        clean.append(f)
    jsave(p("inbox", "gemini", "R%d.json" % n), {"round": n, "paper_hash": h, "date": datetime.datetime.now().isoformat(timespec="seconds"), "findings": clean})
    md = ["# Gemini review R%d (paper hash %s)\n" % (n, h), "| # | location | type | severity | quote | problem | fix | confidence |", "|---|---|---|---|---|---|---|---|"]
    for f in clean:
        md.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % tuple(str(f.get(k, "")).replace("|", "/").replace("\n", " ") for k in ("id", "location", "type", "severity", "quote", "problem", "fix", "confidence")))
    open(p("inbox", "gemini", "R%d.md" % n), "w", encoding="utf-8").write("\n".join(md) + "\n")
    cnt = {}
    for f in clean:
        cnt[(f["type"], f["severity"])] = cnt.get((f["type"], f["severity"]), 0) + 1
    print("R%d: %d findings %s" % (n, len(clean), dict(("%s/%s" % k, v) for k, v in sorted(cnt.items()))))


def cmd_triage_init(a):
    n = a.round or latest_round()
    g = jload(p("inbox", "gemini", "R%d.json" % n))
    t = jload(p("triage", "R%d.json" % n), {"round": n, "paper_hash": g["paper_hash"], "findings": {}})
    for f in g["findings"]:
        t["findings"].setdefault(f["id"], {"decision": None, "status": "open", "reason": "", "counter": "", "evidence": "", "question": "", "verdict": None})
    jsave(p("triage", "R%d.json" % n), t)
    print("triage/R%d.json: %d findings; Claude must set decision (accept|reject|dispute|needs_user) and status (fixed|rejected|verdict_applied|needs_user) for each" % (n, len(t["findings"])))


def cmd_disputes(a):
    n = a.round or latest_round()
    t = jload(p("triage", "R%d.json" % n))
    g = {f["id"]: f for f in jload(p("inbox", "gemini", "R%d.json" % n))["findings"]}
    k = 0
    for fid, d in t["findings"].items():
        if d["decision"] != "dispute":
            continue
        f = g[fid]
        body = ("# Dispute R%d-%s\n\n## Where in the paper\n%s\n> %s\n\n## Reviewer's objection (Gemini, %s / %s)\n> %s\nProposed fix by the reviewer: %s\n\n## Author's counter-argument\n%s\n\nEvidence:\n%s\n\n## Question for the judge\n%s\n"
                % (n, fid, f.get("location", ""), f.get("quote", ""), f.get("type", ""), f.get("severity", ""), f.get("problem", ""), f.get("fix", ""), d["counter"], d["evidence"], d["question"]))
        path = p("disputes", "R%d-%s.md" % (n, fid))
        open(path, "w", encoding="utf-8").write(body)
        d["dispute_file"] = os.path.relpath(path, AG).replace("\\", "/")
        k += 1
    jsave(p("triage", "R%d.json" % n), t)
    print("%d dispute file(s) written" % k)


def last_verdict(text, tag):
    m = re.findall(r"%s:\s*\**\s*(.+?)\s*\**\s*$" % tag, text, re.M | re.I)
    return m[-1].strip().strip("`*").lower() if m else None


def cmd_arbitrate(a):
    c = cfg()
    n = a.round or latest_round()
    t = jload(p("triage", "R%d.json" % n))
    for fid, d in t["findings"].items():
        if d["decision"] != "dispute" or d.get("verdict"):
            continue
        body = open(p(d["dispute_file"]), encoding="utf-8").read()
        name = "R%d-%s" % (n, fid)
        text, cites = pplx_answer(c, "arbitrate", name, prompt_body("perplexity_arbitrate.md"), body)
        if cites:
            open(p("inbox", "perplexity", name + ".md"), "w", encoding="utf-8").write(text.rstrip() + "\n\n## Sources reported by the API\n" + "\n".join("- %s" % u for u in cites) + "\n")
        d["verdict"] = last_verdict(text, "VERDICT") or "unparsed"
        print("%s: verdict = %s" % (fid, d["verdict"]))
    jsave(p("triage", "R%d.json" % n), t)


def cmd_compare(a):
    c = cfg()
    n = a.round or latest_round() or 1
    _, h, paper, refs = build_package(c)
    keep = [k for k in paper if any(x in k for x in ("abstract", "introduction", "related", "conclusion"))]
    body = "%s\n\n=== PAPER TEXT (abstract, introduction, related work, conclusion; LaTeX source) ===\n%s\n\n=== REFERENCES ===\n%s\n" % (
        open(p("CONTRIBUTIONS.md"), encoding="utf-8").read(), "\n".join("%% ===== %s =====\n%s" % (k, paper[k]) for k in keep), refs)
    text, cites = pplx_answer(c, "compare", "R%d-compare" % n, prompt_body("perplexity_compare.md"), body)
    if cites:
        open(p("inbox", "perplexity", "R%d-compare.md" % n), "w", encoding="utf-8").write(text.rstrip() + "\n\n## Sources reported by the API\n" + "\n".join("- %s" % u for u in cites) + "\n")
    ov = last_verdict(text, "OVERALL VERDICT") or "unparsed"
    add = last_verdict(text, "MINIMUM ADDITIONS") or ""
    jsave(p("triage", "R%d-compare.json" % n), {"round": n, "paper_hash": h, "overall_verdict": ov, "minimum_additions": add})
    print("compare R%d: overall verdict = %s; minimum additions = %s" % (n, ov, add or "-"))


def cmd_verify_refs(a):
    n = a.round or latest_round()
    c = cfg()
    known = open(os.path.join(paper_dir(c), "refs.bib"), encoding="utf-8").read().lower()
    dois = set()
    for f in os.listdir(p("inbox", "perplexity")):
        if f.startswith("R%d-" % n):
            for m in re.findall(r"10\.\d{4,9}/[^\s\)\]>,;\"']+", open(p("inbox", "perplexity", f), encoding="utf-8").read()):
                dois.add(m.rstrip(".").lower())
    lines = ["# DOIs named by Perplexity in round %d, checked against Crossref\n" % n]
    for d in sorted(dois):
        r = vr.get("https://api.crossref.org/works/" + d)
        if r.get("status") == 404:
            lines.append("- NOT FOUND (do not use): %s" % d)
        elif "message" in r:
            m = r["message"]
            lines.append("- OK %s%s: %s (%s, %s)" % (d, " [already in refs.bib]" if d in known else "", " ".join(m.get("title", [""])), ", ".join(x[1] for x in vr.authors(m)[:3]), vr.date(m)[0]))
            lines.append("  ```\n%s\n  ```" % vr.bibtex(m))
        else:
            lines.append("- ERROR (retry later): %s" % d)
    os.makedirs(p("build"), exist_ok=True)
    open(p("build", "refs_verified_R%d.md" % n), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(l for l in lines if not l.startswith("  ")))


def count_tbd(c):
    k = 0
    for v in read_paper(c).values():
        k += len(re.findall(r"\\TBD\{", v))
    return k


def cmd_status(a):
    c = cfg()
    lim = c["limits"]
    n = latest_round()
    h_now = current_hash(c)
    lines = ["# Loop status (%s)\n" % datetime.datetime.now().isoformat(timespec="seconds")]
    hm_by_round = {}
    for r in range(1, n + 1):
        g = jload(p("inbox", "gemini", "R%d.json" % r))
        if g:
            hm_by_round[r] = sum(1 for f in g["findings"] if f["severity"] in ("high", "medium"))
    unresolved, needs_user = [], []
    t = jload(p("triage", "R%d.json" % n), {"findings": {}}) if n else {"findings": {}}
    for fid, d in t["findings"].items():
        if d["decision"] is None or d["status"] == "open":
            unresolved.append(fid)
        if d["decision"] == "needs_user" or d["status"] == "needs_user":
            needs_user.append("R%d-%s: %s" % (n, fid, d["reason"]))
    cmp_ = jload(p("triage", "R%d-compare.json" % n)) if n else None
    if not cmp_:
        # latest compare of any round
        cs = sorted(f for f in os.listdir(p("triage")) if f.endswith("-compare.json")) if os.path.isdir(p("triage")) else []
        cmp_ = jload(p("triage", cs[-1])) if cs else None
    calls = api.calls_so_far(AG)
    g_last = jload(p("inbox", "gemini", "R%d.json" % n)) if n else None
    fresh_review = bool(g_last and g_last["paper_hash"] == h_now)
    clean_review = fresh_review and hm_by_round.get(n, 1) == 0
    fresh_cmp = bool(cmp_ and cmp_["paper_hash"] == h_now)
    ok_cmp = fresh_cmp and cmp_["overall_verdict"] in ("sufficient as is", "sufficient if")
    halts = []
    if n >= lim["max_rounds"] and not clean_review:
        halts.append("round limit (%d) reached without a clean review" % lim["max_rounds"])
    if calls >= lim["max_api_calls_total"]:
        halts.append("API call budget used up")
    k = lim["no_progress_rounds"]
    seq = [hm_by_round[r] for r in sorted(hm_by_round)]
    if len(seq) > k and all(seq[-i] >= seq[-i - 1] for i in range(1, k + 1)) and seq[-1] > 0:
        halts.append("no progress: high/medium findings did not decrease over the last %d rounds %s" % (k, seq))
    if cmp_ and cmp_["overall_verdict"] == "insufficient":
        halts.append("Perplexity judges the work insufficient: %s" % cmp_.get("minimum_additions", ""))
    tbd = count_tbd(c)
    det = []
    for nm, args in (("lint", [os.path.join(ROOT, "docs", "thesis", "overleaf_ieee", "tools", "lint_tex.py")]), ("number audit", [os.path.join(HERE, "audit_numbers.py")])):
        r = subprocess.run([sys.executable] + args, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            det.append("%s failed: %s" % (nm, " | ".join(r.stdout.strip().split(NL)[:4])))
    lines += ["| milestone | state |", "|---|---|",
              "| M1 paper lint and number audit pass (hash %s) | %s |" % (h_now, "yes" if not det else "NO: " + "; ".join(det)),
              "| M2 all findings of round %d decided and settled (none open) | %s |" % (n, ("no: no review yet" if not n else ("yes" if not unresolved else "NO: open %s" % unresolved))),
              "| M3 the CURRENT paper version was reviewed and Gemini returned no high/medium finding | %s |" % ("yes" if clean_review else ("no: review is outdated (paper changed since R%d)" % n if n and not fresh_review else "no: high/medium findings per round %s" % hm_by_round)),
              "| M4 Perplexity judged the CURRENT version: sufficient (as is / if) | %s |" % ("yes (%s)" % cmp_["overall_verdict"] if ok_cmp else ("no: verdict %s on an older version" % cmp_["overall_verdict"] if cmp_ else "no: not yet run")),
              "| M5 no halt condition | %s |" % ("yes" if not halts else "HALT: " + "; ".join(halts))]
    lines += ["", "API calls used: %d of %d. Rounds: %d of %d. Red TBD placeholders left in the paper: %d." % (calls, lim["max_api_calls_total"], n, lim["max_rounds"], tbd)]
    mins = [x.strip() for x in (cmp_ or {}).get("minimum_additions", "").split(";") if x.strip() and x.strip().lower() != "none"]
    lines += ["", "## Needs the user (the loop cannot do these)"]
    lines += ["- " + x for x in needs_user] + ["- Perplexity's minimum additions: " + x for x in mins]
    lines += ["- resolve the %d red TBD placeholders (facts only the user has): see TBD_LIST_IEEE.md" % tbd]
    done = (not unresolved) and clean_review and ok_cmp and not halts and not det
    verdict = "DONE: all loop milestones reached (the remaining TBDs and additions need the user)" if done else ("HALT: needs the user" if halts else "CONTINUE")
    lines += ["", "## Result: %s" % verdict]
    open(p("STATUS.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if done else (3 if halts else 2))


def cmd_list_models(a):
    for name, disp, methods in api.gemini_list_models(AG, cfg()):
        if "generateContent" in methods:
            print(name, "-", disp)


def cmd_check_api(a):
    c = cfg()
    print("gemini:", api.gemini_generate(AG, c, "Answer with the single word OK.", "Say OK.", json_mode=False, mock=MOCK)[:80])
    if MOCK or c["perplexity"].get("backend", "api") == "api":
        t, _ = api.perplexity_chat(AG, c, c["perplexity"]["model_arbitrate"], "Answer with the single word OK.", "Say OK.", mock=MOCK)
        print("perplexity:", t[:80])
    else:
        print("perplexity: manual mode (no call)")


def main():
    global AG, MOCK
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["list-gemini-models", "check-api", "package", "review", "triage-init", "disputes", "arbitrate", "compare", "verify-refs", "status"])
    ap.add_argument("--round", type=int)
    ap.add_argument("--workdir")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    if a.workdir:
        AG = os.path.abspath(a.workdir)
    MOCK = a.mock
    for d in ("inbox/gemini", "inbox/perplexity", "triage", "disputes", "build"):
        os.makedirs(p(*d.split("/")), exist_ok=True)
    fn = {"list-gemini-models": cmd_list_models, "check-api": cmd_check_api, "package": cmd_package, "review": cmd_review, "triage-init": cmd_triage_init,
          "disputes": cmd_disputes, "arbitrate": cmd_arbitrate, "compare": cmd_compare, "verify-refs": cmd_verify_refs, "status": cmd_status}[a.command]
    try:
        fn(a)
    except WaitForSubagent as e:
        print("WAITING FOR A SUBAGENT: %s" % e)
        sys.exit(4)
    except WaitForUser as e:
        print("WAITING FOR THE USER: %s" % e)
        sys.exit(3)
    except api.AgentError as e:
        print("STOP: %s" % e)
        sys.exit(3)


if __name__ == "__main__":
    main()
