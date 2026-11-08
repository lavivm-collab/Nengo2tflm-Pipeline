"""Static checks for the thesis project (no LaTeX installation needed). It does NOT replace compiling on Overleaf; it catches the typical
mistakes that make a compile fail or print question marks:

  * \\input files and \\includegraphics files exist
  * \\begin / \\end environments and braces are balanced in every file
  * every \\cite key exists in refs.bib, every bib entry is cited, every bib entry has a DOI
  * every \\ref / \\eqref label is defined, no label is defined twice
  * suspicious characters in running text: unescaped underscore, ampersand, hash, percent
  * counts the \\TBD placeholders per file

Run from anywhere:  python docs/thesis/overleaf/tools/lint_tex.py
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
problems = []


def read(p):
    return open(os.path.join(ROOT, p), encoding="utf-8").read()


def strip_comments(s):
    return "\n".join(re.sub(r"(?<!\\)%.*", "", l) for l in s.split("\n"))


main = read("main.tex")
files = ["main.tex"] + [m + ".tex" for m in re.findall(r"\\input\{([^}]+)\}", strip_comments(main))]
# files included from other files (tables)
for f in list(files):
    for m in re.findall(r"\\input\{([^}]+)\}", strip_comments(read(f)) if os.path.exists(os.path.join(ROOT, f)) else ""):
        if m + ".tex" not in files:
            files.append(m + ".tex")

labels, refs, cites, tbd = {}, [], [], {}
for f in files:
    if not os.path.exists(os.path.join(ROOT, f)):
        problems.append("missing file: " + f)
        continue
    raw = read(f)
    s = strip_comments(raw)
    # environments
    begins = re.findall(r"\\begin\{([^}]+)\}", s)
    ends = re.findall(r"\\end\{([^}]+)\}", s)
    if sorted(begins) != sorted(ends):
        problems.append("%s: environments not balanced: begin %s / end %s" % (
            f, sorted(set(begins) - set(ends)) or "-", sorted(set(ends) - set(begins)) or "-"))
    for env in set(begins):
        if begins.count(env) != ends.count(env):
            problems.append("%s: environment %s opened %d times, closed %d times" % (f, env, begins.count(env), ends.count(env)))
    # braces
    depth = 0
    t = re.sub(r"\\[\\{}%&_#$]", "", s)
    t = re.sub(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", "", t, flags=re.S)
    for ch in t:
        depth += (ch == "{") - (ch == "}")
        if depth < 0:
            break
    if depth != 0:
        problems.append("%s: braces not balanced (depth %d at end)" % (f, depth))
    for m in re.findall(r"\\label\{([^}]+)\}", s):
        if m in labels:
            problems.append("duplicate label %s (%s and %s)" % (m, labels[m], f))
        labels[m] = f
    refs += [(f, m) for grp in re.findall(r"\\(?:ref|eqref|pageref)\{([^}]+)\}", s) for m in grp.split(",")]
    cites += [(f, k.strip()) for grp in re.findall(r"\\cite\w*\{([^}]+)\}", s) for k in grp.split(",")]
    for g in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", s):
        if not os.path.exists(os.path.join(ROOT, g)):
            problems.append("%s: missing figure %s" % (f, g))
    tbd[f] = len(re.findall(r"\\TBD\{", s))
    # suspicious characters in running text
    body = re.sub(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", "", s, flags=re.S)
    body = re.sub(r"\\(?:code|label|ref|eqref|cite\w*|input|includegraphics|bibliography\w*|usepackage|usetikzlibrary|documentclass)(?:\[[^\]]*\])?\{[^{}]*\}", "", body)
    body = re.sub(r"\$[^$]*\$", "", body)
    body = re.sub(r"\\begin\{(?:equation\*?|align\*?)\}.*?\\end\{(?:equation\*?|align\*?)\}", "", body, flags=re.S)
    body = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", "", body, flags=re.S)
    is_table = "tabular" in raw
    for i, line in enumerate(body.split("\n"), 1):
        if "\\newcommand" in line:
            continue
        if re.search(r"(?<!\\)_", line):
            problems.append("%s: unescaped underscore in text: %s" % (f, line.strip()[:70]))
        if re.search(r"(?<!\\)#", line):
            problems.append("%s: unescaped #: %s" % (f, line.strip()[:70]))
        if re.search(r"(?<!\\)&", line) and not is_table:
            problems.append("%s: unescaped & outside a table: %s" % (f, line.strip()[:70]))

for f, r in refs:
    if r not in labels:
        problems.append("%s: reference to undefined label %s" % (f, r))

bib = read("refs.bib")
keys = re.findall(r"@\w+\{([^,]+),", bib)
for f, k in cites:
    if k not in keys:
        problems.append("%s: cite key %s not in refs.bib" % (f, k))
cited = {k for _, k in cites}
for k in keys:
    if k not in cited:
        problems.append("bib entry %s is never cited" % k)
entries = re.split(r"\n(?=@)", bib)
for e in entries:
    if e.startswith("@") and not re.search(r"^\s*doi\s*=", e, re.M):
        problems.append("bib entry without DOI: " + re.match(r"@\w+\{([^,]+),", e).group(1))
    if e.startswith("@") and re.search(r"\{[^,\n]+,[ \t]*%", e):
        problems.append("BibTeX has no comment character inside entries: " + re.match(r"@\w+\{([^,]+),", e).group(1))

print("files checked:", len(files), "| bib entries:", len(keys), "| citations:", len(cites), "| labels:", len(labels))
print("TBD placeholders per file:", {k: v for k, v in tbd.items() if v}, "| total", sum(tbd.values()))
if problems:
    print("\nPROBLEMS (%d):" % len(problems))
    for p in problems:
        print("  -", p)
    sys.exit(1)
print("LINT: OK")
