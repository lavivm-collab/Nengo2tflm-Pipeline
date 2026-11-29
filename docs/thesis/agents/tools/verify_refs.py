"""Verifies references against Crossref before they may enter refs.bib.

    python docs/thesis/agents/tools/verify_refs.py candidates.txt

candidates.txt has one reference per line, either
    10.1109/FPT.2018.00015 | Implementing NEF neural networks on embedded FPGAs | Morcos
or just a DOI, or a title (then Crossref is searched and the best hit is shown for you to confirm).
The part after the first | is the title the agent claimed, the part after the second | a surname. The script prints, per line, the Crossref
record (authors, title, venue, year, pages) and a verdict:
    OK        the DOI resolves and the claimed title/surname match
    MISMATCH  the DOI resolves to something else (do not use it)
    NOT FOUND the DOI does not exist (hallucinated or mistyped)
    CHECK     no DOI given; the best search hit is shown, confirm it by eye
For OK entries a BibTeX skeleton in IEEEtran style is printed. Nothing is written to refs.bib automatically.
"""
import difflib
import json
import sys
import time
import urllib.parse
import urllib.request

UA = {"User-Agent": "thesis-reference-verifier/1.0"}


def get(url):
    err = None
    for i in range(4):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {"status": 404}
            err = e
        except Exception as e:
            err = e
        time.sleep(5 * (i + 1))
    return {"error": str(err)}


def authors(m):
    return [(a.get("given", ""), a.get("family", a.get("name", ""))) for a in m.get("author", [])]


def date(m):
    dp = (m.get("issued") or {}).get("date-parts", [[None]])[0]
    return dp[0], (dp[1] if len(dp) > 1 else None)


def show(m):
    a = ", ".join("%s %s" % x for x in authors(m)[:8]) + (" et al." if len(authors(m)) > 8 else "")
    y, mo = date(m)
    print("   %s\n   %s\n   %s | vol %s no %s pp %s | %s | %s" % (a, " ".join(m.get("title", [""])), " ".join(m.get("container-title", [""])),
          m.get("volume"), m.get("issue"), m.get("page") or m.get("article-number"), y, m.get("publisher")))


def bibtex(m):
    key = (authors(m)[0][1].lower() if authors(m) else "ref") + str(date(m)[0]) + "".join(c for c in " ".join(m.get("title", ["x"])).split()[0].lower() if c.isalnum())
    au = " and ".join("%s. %s" % (g[:1], f) if g else f for g, f in authors(m))
    typ = {"journal-article": "article", "proceedings-article": "inproceedings", "book-chapter": "incollection"}.get(m.get("type"), "misc")
    ctr = " ".join(m.get("container-title", [""]))
    field = "journal" if typ == "article" else "booktitle"
    out = ["@%s{%s," % (typ, key), "  author  = {%s}," % au, "  title   = {%s}," % " ".join(m.get("title", [""])), "  %s = {%s}," % (field, ctr)]
    for k, f in (("volume", "volume"), ("issue", "number")):
        if m.get(f):
            out.append("  %s = {%s}," % (k if k != "issue" else "number", m[f]))
    if m.get("page"):
        out.append("  pages   = {%s}," % m["page"].replace("-", "--"))
    elif m.get("article-number"):
        out.append("  pages   = {%s}," % m["article-number"])
    out.append("  year    = {%s}," % date(m)[0])
    out.append("  doi     = {%s}}" % m["DOI"])
    return "\n".join(out)


def sim(a, b):
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def main(path):
    ok = bad = 0
    for raw in open(path, encoding="utf-8"):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        first = parts[0]
        claimed_title = parts[1] if len(parts) > 1 else ""
        surname = parts[2] if len(parts) > 2 else ""
        print("\n== " + line)
        if first.startswith("10."):
            r = get("https://api.crossref.org/works/" + urllib.parse.quote(first, safe="/"))
            if r.get("status") == 404:
                print("   NOT FOUND: this DOI does not exist"); bad += 1; continue
            if "error" in r:
                print("   ERROR (rate limit or network):", r["error"]); continue
            m = r["message"]; show(m)
            title = " ".join(m.get("title", [""]))
            names = [f.lower() for _, f in authors(m)]
            t_ok = (not claimed_title) or sim(title, claimed_title) >= 0.8
            s_ok = (not surname) or any(surname.lower() in n for n in names)
            if t_ok and s_ok:
                print("   OK"); ok += 1; print(bibtex(m))
            else:
                print("   MISMATCH (title match %.2f, surname %s): do not use" % (sim(title, claimed_title), "found" if s_ok else "not among the authors")); bad += 1
        else:
            r = get("https://api.crossref.org/works?rows=3&query.bibliographic=" + urllib.parse.quote(first))
            if "error" in r:
                print("   ERROR:", r["error"]); continue
            items = r["message"]["items"]
            if not items:
                print("   NOT FOUND"); bad += 1; continue
            for m in items[:3]:
                show(m); print("   DOI", m.get("DOI"), "| title match %.2f" % sim(" ".join(m.get("title", [""])), first)); print()
            print("   CHECK: no DOI was given; if one hit is the work, re-run with its DOI")
        time.sleep(2)
    print("\nsummary: %d OK, %d rejected" % (ok, bad))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
