"""Tests of check_figs.py, the last gate before a figure PDF goes into the paper.

Why these matter: a Type 3 font prints blurry and fails venue font checks; a page that is not 6.875 in or 3.25 in
wide gets rescaled by LaTeX, changing every font size; an internal code name or the embedding model's name in a
figure leaks what the paper may not say (pdftotext sees what a reader can copy). The encoder name GME must be
matched as a token: as a plain case-insensitive substring it would flag ordinary words such as "judgment" and
"segment", and a gate that cries wolf gets switched off.
"""
import os
import sys

import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import check_figs  # noqa: E402
from vdmfig import save as fsave  # noqa: E402
from vdmfig import style  # noqa: E402

style.setup()
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


@pytest.fixture
def figdir(tmp_path, monkeypatch):
    monkeypatch.setattr(fsave, "FIG_DIR", str(tmp_path / "fig"))
    monkeypatch.setattr(fsave, "PREVIEW_DIR", str(tmp_path / "preview"))
    return tmp_path / "fig"


def good(name, text="1-Temp and State-Head", width=style.COL_W):
    fig = plt.figure(figsize=(width, 1.0))
    fig.text(0.05, 0.5, text)
    path = fsave.save(fig, name, width, 1.0)
    plt.close(fig)
    return path


def raw(path, text="View-Head", width=style.COL_W, rc=None, metadata=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with mpl.rc_context(rc or {}):
        fig = plt.figure(figsize=(width, 1.0))
        fig.text(0.05, 0.5, text)
        fig.savefig(path, format="pdf", metadata=metadata or {"Title": os.path.basename(path)[:-4],
                                                             "Creator": None, "Producer": None,
                                                             "CreationDate": None})
        plt.close(fig)
    return path


def test_a_toolkit_figure_passes_every_check(figdir):
    r = check_figs.check_pdf(good("figT_ok"))
    assert r["problems"] == [], r


def test_type3_fonts_fail(figdir):
    r = check_figs.check_pdf(raw(str(figdir / "figT_type3.pdf"), rc={"pdf.fonttype": 3}))
    assert not r["fonts"] and any("Type 3" in p for p in r["problems"])


def test_a_page_that_is_neither_paper_width_fails(figdir):
    r = check_figs.check_pdf(raw(str(figdir / "figT_wide.pdf"), width=4.0))
    assert not r["size"]


def test_identifying_metadata_fails(figdir):
    r = check_figs.check_pdf(raw(str(figdir / "figT_meta.pdf"), metadata={"Title": "figT_meta"}))
    assert not r["meta"]                                    # matplotlib's Creator/Producer banner is still there


def test_banned_words_in_text_and_filenames_fail_but_ordinary_words_do_not(figdir):
    assert not check_figs.check_pdf(good("figT_ban1", text="results on film15"))["text"]
    assert not check_figs.check_pdf(good("figT_ban2", text="Constant guess (Blind guess)"))["text"]
    assert not check_figs.check_pdf(good("figT_ban3", text="frames from qWeN"))["text"]
    assert not check_figs.check_pdf(good("figT_ban4", text="the GME encoder"))["text"]
    assert check_figs.check_pdf(good("figT_words", text="judgment on a segment"))["text"]
    r = check_figs.check_pdf(raw(str(figdir / "figT_Noul.pdf")))
    assert not r["name"]


def test_main_exits_1_on_any_failure_and_0_when_clean(figdir, capsys):
    good("figT_ok")
    assert check_figs.main([str(figdir)]) == 0
    raw(str(figdir / "suppl" / "figT_type3.pdf"), rc={"pdf.fonttype": 3})
    assert check_figs.main([str(figdir), str(figdir / "suppl")]) == 1
    out = capsys.readouterr().out
    assert "figT_ok" in out and "figT_type3" in out and "FAIL" in out
