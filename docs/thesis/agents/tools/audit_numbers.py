"""Deterministic number audit (no LLM): every numeric claim in the paper must appear in FACTS.md or be explained in numbers_allow.txt.

    python docs/thesis/agents/tools/audit_numbers.py

A token is checked if it is a decimal number, a number with a thousands separator, a number in scientific notation ($1.8\\times10^{-7}$), or an
integer of three or more digits. Plain small integers (section numbers, counts like "two") are ignored. The comparison is done on a normalised form
(commas and spaces removed, \\times10^{-7} -> e-07). Unexplained numbers are listed; the writer must either correct the paper, add the fact to FACTS.md
(through make_facts.py) or justify the number in numbers_allow.txt (one per line: `token  # reason`).
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AG = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(AG)))
PAPER = os.path.join(ROOT, "docs", "thesis", "overleaf_ieee")


def norm(tok):
    t = tok.replace("{,}", "").replace(",", "").replace("\\,", "").replace(" ", "").replace("$", "")
    t = re.sub(r"\\times10\^\{?(-?\d+)\}?", lambda m: "e%+03d" % int(m.group(1)), t)
    t = re.sub(r"e([+-]?)(\d+)", lambda m: "e%s%02d" % (m.group(1) or "+", int(m.group(2))), t)
    return t.lower()


def tokens(text):
    out = []
    # scientific notation as written in LaTeX or plain
    for m in re.finditer(r"\d+(?:\.\d+)?\s*\\times\s*10\^\{?-?\d+\}?|\d+\.\d+e[+-]?\d+", text):
        out.append(m.group(0))
    text2 = re.sub(r"\d+(?:\.\d+)?\s*\\times\s*10\^\{?-?\d+\}?|\d+\.\d+e[+-]?\d+", " ", text)
    for m in re.finditer(r"\d{1,3}(?:\{,\}\d{3})+|\d+\.\d+|\d{3,}", text2):
        out.append(m.group(0))
    return out


def strip(s):
    s = "\n".join(re.sub(r"(?<!\\)%.*", "", l) for l in s.split("\n"))
    s = re.sub(r"\\(?:cite\w*|ref|eqref|label|input|includegraphics)(?:\[[^\]]*\])?\{[^}]*\}", " ", s)
    s = re.sub(r"\\code\{[^}]*\}", " ", s)             # code names such as 0xA0000000
    s = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", " ", s, flags=re.S)
    return s


def main():
    facts = open(os.path.join(AG, "FACTS.md"), encoding="utf-8").read()
    facts_norm = set(norm(t) for t in tokens(facts))
    # also numbers inside FACTS with thousands separators written plainly (49,379 -> 49379) and plain digits
    facts_norm |= set(re.findall(r"\d+(?:\.\d+)?", facts.replace(",", "")))
    allow = {}
    ap = os.path.join(AG, "numbers_allow.txt")
    if os.path.exists(ap):
        for line in open(ap, encoding="utf-8"):
            if line.strip() and not line.startswith("#"):
                tok = line.split("#")[0].strip()
                allow[norm(tok)] = line.split("#", 1)[1].strip() if "#" in line else ""
    bad = []
    total = 0
    d = PAPER
    main_tex = open(os.path.join(d, "main.tex"), encoding="utf-8").read()
    files = ["main.tex"] + [m + ".tex" for m in re.findall(r"\\input\{(sections/[^}]+)\}", main_tex)]
    for f in files:
        text = strip(open(os.path.join(d, f), encoding="utf-8").read())
        for i, line in enumerate(text.split("\n"), 1):
            for tok in tokens(line):
                total += 1
                n = norm(tok)
                if n in facts_norm or n in allow or n.rstrip("0").rstrip(".") in facts_norm:
                    continue
                bad.append((f, i, tok.strip()))
    print("numbers checked: %d; not in FACTS.md and not allowed: %d" % (total, len(bad)))
    for f, i, tok in bad:
        print("  %s:%d  %s" % (f, i, tok))
    if bad:
        print("\nFix the paper, add the fact to FACTS (make_facts.py) or justify the number in numbers_allow.txt")
        sys.exit(1)
    print("NUMBER AUDIT: OK")


if __name__ == "__main__":
    main()
