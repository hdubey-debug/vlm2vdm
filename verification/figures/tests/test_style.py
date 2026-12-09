"""Tests of vdmfig.style and the glyph test.

Why these matter: the paper's figures must use one embedded TrueType sans family for all text, mathtext included.
Matplotlib does not fail when a glyph is missing: it draws an empty box (text) or a dummy symbol (mathtext), and it
falls back to another font through logging, so a wrong arrow or a stray DejaVu glyph would reach the print PDF
unnoticed. The glyph test renders every character the figures need into a real PDF and reads the embedded fonts
back with pdffonts; a character the font lacks must raise.
"""
import os
import sys
import warnings

import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import glyph_test  # noqa: E402
from vdmfig import style  # noqa: E402


def test_inter_renders_every_needed_glyph_as_embedded_truetype(tmp_path):
    result = glyph_test.run(str(tmp_path / "glyphs.pdf"), family=style.FAMILY)
    assert result["errors"] == []
    assert result["fonts"], "no fonts embedded"
    for f in result["fonts"]:
        assert f["type"] != "Type 3" and f["emb"] == "yes", f
        assert f["name"].split("+")[-1].startswith("Inter"), f


def test_a_missing_glyph_raises_in_text_and_in_mathtext(tmp_path):
    style.setup()
    import matplotlib.pyplot as plt
    for s in ("漢", "$漢$"):                     # a CJK character: not in Inter
        fig = plt.figure(figsize=(1, 1))
        fig.text(0.1, 0.5, s)
        with pytest.raises(UserWarning):
            with warnings.catch_warnings():
                style.install_glyph_errors()
                fig.savefig(str(tmp_path / "missing.pdf"), format="pdf")
        plt.close(fig)


def test_setup_uses_one_family_everywhere_and_no_mathtext_fallback():
    style.setup()
    import matplotlib as mpl
    assert list(mpl.rcParams["font.family"]) == [style.FAMILY]
    assert mpl.rcParams["mathtext.fontset"] == "custom" and mpl.rcParams["mathtext.fallback"] is None
    for face in ("rm", "it", "bf", "sf", "tt", "cal", "bfit"):
        assert mpl.rcParams["mathtext." + face].split(":")[0] == style.FAMILY, face
    assert mpl.rcParams["pdf.fonttype"] == 42 and mpl.rcParams["ps.fonttype"] == 42
    assert mpl.rcParams["savefig.bbox"] is None                # 'standard': never a tight crop


def test_series_names_are_exactly_the_shared_rule_names():
    # SPEC_MAIN_FIGS "Shared rules" (and the supplement spec, which points to it): every legend names the series
    # exactly Direct, 1-Temp, View-Head, State-Head, KL-LoRA, Matched State-Head, Constant guess (oracle) (task 9,
    # 2026-12-08: the paper's names for the two post-hoc heads). A legend that says "Direct readout" in one figure and
    # "Direct" in another, or an old head name in one figure, reads as two different methods.
    assert [style.LABEL[e] for e in style.ENTITIES] == ["Direct", "1-Temp", "View-Head", "State-Head", "KL-LoRA"]
    assert style.series_style("headD")["label"] == "State-Head"
    assert style.series_style("headD", matched=True)["label"] == "Matched State-Head"
    assert style.CONST_LABEL == "Constant guess (oracle)"
