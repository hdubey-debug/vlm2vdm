#!/usr/bin/env python3
"""Term lint for the paper (INTERFACE.md section 4).

  /usr/bin/python3 -B paper/verify/check_terms.py [--tex-root paper/latex] [--numbers paper/verify/out/VERIFIED_NUMBERS.json]

Scans every .tex file under the TeX root (comments included, because they ship with the sources) and the id and
paper_term fields of the merged numbers. A banned string (case-sensitive, also in its TeX-escaped form such as
full\\_d) prints file:line and makes the exit code 1. Forbidden verbs (whole words, any case) and diversity words
(Vendi, Stirling, eigenvalue, D_1, VS_1) outside sec/4_2_selection.tex are warnings only (exit code unchanged).
"""
import argparse
import json
import os
import re
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vn_common as vc  # noqa: E402

SELECTION_FILE = "4_2_selection.tex"
VERB_RE = re.compile(r"\b(%s)\b" % "|".join(vc.WARN_VERBS), re.IGNORECASE)
WORD_RE = re.compile(r"\b(Vendi|Stirling|eigenvalue)", re.IGNORECASE)


def tex_files(root):
    out = []
    for d, _, files in os.walk(root):
        out += [os.path.join(d, f) for f in files if f.endswith(".tex")]
    return sorted(out)


def scan_tex(root):
    """(hits, warnings), each a list of (file, line number, string)."""
    hits, warns = [], []
    for path in tex_files(root):
        selection = os.path.basename(path) == SELECTION_FILE
        with open(path, encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f, 1):
                for b in vc.banned_in(line):
                    hits.append((path, i, b))
                for m in VERB_RE.finditer(line):
                    warns.append((path, i, m.group(1).lower()))
                if not selection:
                    for m in WORD_RE.finditer(line):
                        warns.append((path, i, m.group(1)))
                    for sym in vc.DIVERSITY_SYMBOLS:
                        if sym in line:
                            warns.append((path, i, sym))
    return hits, warns


def scan_numbers(path):
    """Banned strings in the id and paper_term fields (case-insensitive, as the merger checks them)."""
    with open(path) as f:
        data = json.load(f)
    entries = data["entries"] if isinstance(data, dict) else data
    hits = []
    for e in entries:
        for field in ("id", "paper_term"):
            for b in vc.banned_in(e.get(field) or "", case_sensitive=False):
                hits.append((path, e.get("id"), "%s in %s" % (b, field)))
    return hits


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tex-root", default=os.path.join(vc.PAPER, "latex"))
    ap.add_argument("--numbers", default=os.path.join(vc.OUT, "VERIFIED_NUMBERS.json"))
    a = ap.parse_args(argv)
    hits, warns = scan_tex(a.tex_root)
    num_hits = scan_numbers(a.numbers) if os.path.exists(a.numbers) else []
    if not os.path.exists(a.numbers):
        print("note: %s not found; ids and paper terms not checked" % a.numbers)
    for f, i, s in hits:
        print("BANNED  %s:%d: %s" % (os.path.relpath(f), i, s))
    for f, i, s in num_hits:
        print("BANNED  %s: id %s: %s" % (os.path.relpath(f), i, s))
    for f, i, s in warns:
        print("warn    %s:%d: %s" % (os.path.relpath(f), i, s))
    print("term lint: %d .tex files, %d banned, %d banned in numbers, %d warnings" % (
        len(tex_files(a.tex_root)), len(hits), len(num_hits), len(warns)))
    return 1 if (hits or num_hits) else 0


if __name__ == "__main__":
    sys.exit(main())
