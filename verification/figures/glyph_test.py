#!/usr/bin/env python3
"""Glyph test that picks the figure font: render every character the figures need, plain and in mathtext, into a
PDF, then read the embedded fonts back with pdffonts.

  /usr/bin/python3 -B paper/figures/glyph_test.py        -> tests Inter and Nimbus Sans, writes
                                                            paper/figures/logs/glyph_test_<family>.pdf and
                                                            paper/figures/logs/glyph_test.txt

A family passes when no glyph is missing (a missing glyph raises: see vdmfig.style.install_glyph_errors) and every
embedded font is that family, embedded, and not Type 3.
"""
import os
import subprocess
import sys
import warnings

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from vdmfig import style  # noqa: E402

CHARS = "→ ← ≥ ≤ − × ± ≈ ∞ Δ ρ σ · • ✓"
DIGITS = "0123456789"
TEXT_LINES = (CHARS, DIGITS, "Constant guess (oracle)  HIT  MISS  1-Temp  View-Head  State-Head  KL-LoRA  P(level ≥ k)",
              "x + q → frozen VLM → z, h   ≈ 0.5   1/K = 0.25   1.0×  0.5×  Σ = 1")
MATH_LINES = (r"$D_1$   $\mathrm{VS}_1$   $\mathrm{VS}_q$   $K$   $\lambda_i$",
              r"$\mathrm{VS}_{\infty}$   $q = 0.5, 1, 2, \infty$   $15\times 15$   $\rho$   $\sigma$   $\Delta$")


def pdffonts(path):
    """Rows of `pdffonts path` as dicts (name, type, emb, sub, uni), parsed by the dashed header's column spans."""
    out = subprocess.run(["pdffonts", path], capture_output=True, text=True, check=True).stdout.splitlines()
    if len(out) < 2:
        return []
    spans, pos = [], 0
    for part in out[1].split(" "):
        spans.append((pos, pos + len(part)))
        pos += len(part) + 1
    keys = [out[0][a:b].strip().lower() for a, b in spans]
    rows = []
    for ln in out[2:]:
        if ln.strip():
            rows.append(dict((k, ln[a:b].strip()) for k, (a, b) in zip(keys, spans)))
    return rows


def run(pdf_path, family=style.FAMILY):
    """Render the test sheet in `family` (default: the house font); return {"family", "errors", "fonts"}."""
    style.setup()
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    rc = {}
    if family != style.FAMILY:
        rc = {"font.family": [family], "font.sans-serif": [family]}
        rc.update(dict(("mathtext." + f, family) for f in ("rm", "it", "sf", "tt", "cal")))
        rc.update({"mathtext.bf": family + ":bold", "mathtext.bfit": family + ":bold"})
    errors = []
    os.makedirs(os.path.dirname(os.path.abspath(pdf_path)), exist_ok=True)
    with mpl.rc_context(rc):
        fig = plt.figure(figsize=(style.TEXT_W, 1.6))
        y = 0.9
        for weight in ("normal", "semibold"):
            for s in TEXT_LINES:
                fig.text(0.02, y, s, fontsize=7, fontweight=weight)
                y -= 0.09
        for s in MATH_LINES:
            fig.text(0.02, y, s, fontsize=8)
            y -= 0.11
        try:
            with warnings.catch_warnings():
                style.install_glyph_errors()
                fig.savefig(pdf_path, format="pdf", metadata={"Title": "glyph_test", "Creator": None,
                                                              "Producer": None, "CreationDate": None})
        except UserWarning as exc:      # MissingGlyphError is a UserWarning too
            errors.append(str(exc))
        plt.close(fig)
    fonts = pdffonts(pdf_path) if os.path.exists(pdf_path) and not errors else []
    if not errors:
        for f in fonts:
            if f.get("type") == "Type 3" or f.get("emb") != "yes":
                errors.append("font %s is %s, embedded %s" % (f.get("name"), f.get("type"), f.get("emb")))
            if not f.get("name", "").split("+")[-1].replace(" ", "").startswith(family.replace(" ", "")):
                errors.append("font %s is not %s" % (f.get("name"), family))
    return {"family": family, "errors": errors, "fonts": fonts}


def main():
    logs = os.path.join(HERE, "logs")
    lines = ["# Glyph test (vdmfig.style), characters: %s | %s" % (CHARS, DIGITS),
             "# mathtext: %s" % "  ".join(MATH_LINES)]
    ok = {}
    for family in (style.FAMILY, "Nimbus Sans"):
        pdf = os.path.join(logs, "glyph_test_%s.pdf" % family.replace(" ", "_"))
        if os.path.exists(pdf):
            os.remove(pdf)
        r = run(pdf, family)
        ok[family] = not r["errors"]
        lines.append("")
        lines.append("## %s: %s" % (family, "PASS" if ok[family] else "FAIL"))
        lines += ["  error: %s" % e for e in r["errors"]]
        lines += ["  font: %(name)s | %(type)s | emb %(emb)s | sub %(sub)s | uni %(uni)s" % f for f in r["fonts"]]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(logs, "glyph_test.txt"), "w") as f:
        f.write(text)
    print(text)
    return 0 if ok[style.FAMILY] else 1


if __name__ == "__main__":
    sys.exit(main())
