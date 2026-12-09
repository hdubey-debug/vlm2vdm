#!/usr/bin/env python3
"""Gate over every figure PDF in paper/latex/fig/ and paper/latex/fig/suppl/.

  /usr/bin/python3 -B paper/figures/check_figs.py     (exit 1 on any failure; prints one row per PDF)

Checks per PDF:
  fonts  pdffonts: no Type 3 font, every font embedded, every font Inter (the one house family)
  size   pdfinfo: one page whose width is 6.875 in or 3.25 in (to 0.01 in)
  meta   pdfinfo: Title equals the file name; no Author/Creator/Producer/Subject/Keywords (no identifying strings);
         no banned string in any metadata value
  text   pdftotext: none of paper/verify/vn_common.BANNED (case-sensitive, as the .tex lint) and none of EXTRA;
         encoder names case-insensitive, GME as a token (a substring match would hit "judgment", "segment")
  name   the file name: the same strings as text
"""
import os
import re
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PAPER, "verify"))
import vn_common  # noqa: E402  (read-only import of the verification scripts' banned-string list)

FIG_DIRS = (os.path.join(PAPER, "latex", "fig"), os.path.join(PAPER, "latex", "fig", "suppl"))
WIDTHS_IN = (6.875, 3.25)
WIDTH_TOL_IN = 0.01
FAMILY = "Inter"
EXTRA = ("Blind guess", "Noul", "full_d", "Exp 1", "Exp 2", "film15")              # case-sensitive
ENCODER_SUBSTRINGS = ("Qwen", "qwen", "embedding model")      # case-insensitive
ENCODER_TOKENS = ("GME",)                                                          # case-insensitive, as a token
IDENTIFYING_KEYS = ("Author", "Creator", "Producer", "Subject", "Keywords")


def banned_hits(text):
    """Every banned string found in text."""
    hits = [b for b in vn_common.BANNED if b in text]
    hits += [b for b in EXTRA if b in text and b not in hits]
    low = text.lower()
    hits += [b for b in ENCODER_SUBSTRINGS if b.lower() in low]
    hits += [b for b in ENCODER_TOKENS
             if re.search(r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(b), text, flags=re.IGNORECASE)]
    return sorted(set(hits))


def _run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def pdffonts_rows(path):
    out = _run(["pdffonts", path]).splitlines()
    if len(out) < 2:
        return []
    spans, pos = [], 0
    for part in out[1].split(" "):
        spans.append((pos, pos + len(part)))
        pos += len(part) + 1
    keys = [out[0][a:b].strip().lower() for a, b in spans]
    return [dict((k, ln[a:b].strip()) for k, (a, b) in zip(keys, spans)) for ln in out[2:] if ln.strip()]


def pdfinfo(path):
    info = {}
    for ln in _run(["pdfinfo", path]).splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            info[k.strip()] = v.strip()
    return info


def check_pdf(path):
    """{"file", "fonts", "size", "meta", "text", "name", "problems"} for one PDF (True = check passed)."""
    stem = os.path.splitext(os.path.basename(path))[0]
    r = {"file": os.path.relpath(path, PAPER), "problems": []}

    fonts = pdffonts_rows(path)
    bad = []
    for f in fonts:
        if f.get("type") == "Type 3":
            bad.append("Type 3 font %s" % f.get("name"))
        if f.get("emb") != "yes":
            bad.append("font not embedded: %s" % f.get("name"))
        if not f.get("name", "").split("+")[-1].startswith(FAMILY):
            bad.append("font is not %s: %s" % (FAMILY, f.get("name")))
    r["fonts"] = not bad
    r["problems"] += bad

    info = pdfinfo(path)
    m = re.match(r"([\d.]+) x ([\d.]+) pts", info.get("Page size", ""))
    pages = int(info.get("Pages", "0") or 0)
    width_in = float(m.group(1)) / 72.0 if m else float("nan")
    r["width_in"] = width_in
    r["size"] = pages == 1 and any(abs(width_in - w) <= WIDTH_TOL_IN for w in WIDTHS_IN)
    if not r["size"]:
        r["problems"].append("page: %d page(s), width %.4f in (want 1 page, %s in)"
                             % (pages, width_in, " or ".join("%g" % w for w in WIDTHS_IN)))

    meta_bad = []
    if info.get("Title") != stem:
        meta_bad.append("Title %r is not the file name %r" % (info.get("Title"), stem))
    meta_bad += ["identifying metadata %s: %r" % (k, info[k]) for k in IDENTIFYING_KEYS if k in info]
    for k in ("Title",) + IDENTIFYING_KEYS:
        if banned_hits(info.get(k, "")):
            meta_bad.append("banned string in %s: %s" % (k, banned_hits(info[k])))
    r["meta"] = not meta_bad
    r["problems"] += meta_bad

    hits = banned_hits(_run(["pdftotext", "-q", path, "-"]))
    r["text"] = not hits
    if hits:
        r["problems"].append("banned string(s) in the text: %s" % hits)

    hits = banned_hits(os.path.basename(path))
    r["name"] = not hits
    if hits:
        r["problems"].append("banned string(s) in the file name: %s" % hits)
    return r


def main(dirs=None):
    dirs = FIG_DIRS if dirs is None else dirs
    pdfs = []
    for d in dirs:
        if os.path.isdir(d):
            pdfs += sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(".pdf"))
    if not pdfs:
        print("check_figs: no figure PDFs in %s" % ", ".join(dirs))
        return 0
    results = [check_pdf(p) for p in pdfs]
    cols = ("fonts", "size", "meta", "text", "name")
    wfile = max(len("file"), max(len(r["file"]) for r in results))
    print("%-*s  %-8s  %s  result" % (wfile, "file", "width_in", "  ".join("%-5s" % c for c in cols)))
    for r in results:
        ok = all(r[c] for c in cols)
        print("%-*s  %-8.3f  %s  %s" % (wfile, r["file"], r["width_in"],
                                        "  ".join("%-5s" % ("ok" if r[c] else "FAIL") for c in cols),
                                        "PASS" if ok else "FAIL"))
    failed = [r for r in results if r["problems"]]
    for r in failed:
        print("\n%s:" % r["file"])
        for p in r["problems"]:
            print("  - %s" % p)
    print("\ncheck_figs: %d PDF(s), %d failed" % (len(results), len(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
