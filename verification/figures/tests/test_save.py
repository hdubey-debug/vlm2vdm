"""Tests of vdmfig.save.

Why these matter: a figure is authored at its final print width so that 7 pt text stays 7 pt on the page. If the
PDF came out at another size (bbox_inches='tight' crops it), LaTeX would place it at a different size or rescale
it, and every font and line width would change. The PDF metadata ships with the paper, so it may carry the figure
name and nothing else (no software banner, no date). Text below 6 pt or text running off the page edge is
unreadable or clipped in print, so save refuses it.
"""
import os
import re
import subprocess
import sys

import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vdmfig import save as fsave  # noqa: E402
from vdmfig import style  # noqa: E402

style.setup()
import matplotlib.pyplot as plt  # noqa: E402


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(fsave, "FIG_DIR", str(tmp_path / "fig"))
    monkeypatch.setattr(fsave, "PREVIEW_DIR", str(tmp_path / "preview"))
    return tmp_path


def pdfinfo(path):
    out = subprocess.run(["pdfinfo", path], capture_output=True, text=True, check=True).stdout
    return dict((k.strip(), v.strip()) for k, v in (ln.split(":", 1) for ln in out.splitlines() if ":" in ln))


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def test_save_writes_the_exact_page_size_title_only_metadata_and_both_previews(dirs):
    fig = plt.figure(figsize=(style.COL_W, 1.2))
    fig.text(0.5, 0.5, "1-Temp", ha="center")
    pdf = fsave.save(fig, "figT_size", style.COL_W, 1.2)
    plt.close(fig)
    assert pdf == str(dirs / "fig" / "figT_size.pdf")
    info = pdfinfo(pdf)
    w, h = [float(x) for x in re.findall(r"[\d.]+", info["Page size"])[:2]]
    assert abs(w / 72 - style.COL_W) < 1e-3 and abs(h / 72 - 1.2) < 1e-3
    assert info["Title"] == "figT_size"
    for key in ("Author", "Creator", "Producer", "CreationDate", "ModDate", "Subject", "Keywords"):
        assert key not in info, key
    assert png_size(str(dirs / "preview" / "figT_size.png")) == (975, 360)          # 300 dpi
    assert png_size(str(dirs / "preview" / "figT_size_x2.png")) == (1950, 720)      # 600 dpi


def test_supplement_figures_go_to_the_suppl_folder(dirs):
    fig = plt.figure(figsize=(style.TEXT_W, 1.0))
    pdf = fsave.save(fig, "figT_suppl", style.TEXT_W, 1.0, suppl=True)
    plt.close(fig)
    assert pdf == str(dirs / "fig" / "suppl" / "figT_suppl.pdf")


def test_save_refuses_a_size_mismatch_and_a_non_paper_width(dirs):
    fig = plt.figure(figsize=(style.TEXT_W, 2.0))
    with pytest.raises(ValueError):
        fsave.save(fig, "figT_bad", style.TEXT_W, 2.3)          # the figure is not the size it claims
    plt.close(fig)
    fig = plt.figure(figsize=(5.0, 2.0))
    with pytest.raises(ValueError):
        fsave.save(fig, "figT_bad", 5.0, 2.0)                   # neither the text width nor the column width
    plt.close(fig)
    assert not os.path.exists(str(dirs / "fig" / "figT_bad.pdf"))


def test_save_refuses_text_below_6pt_and_text_off_the_page(dirs):
    fig = plt.figure(figsize=(style.COL_W, 1.0))
    fig.text(0.5, 0.5, "too small", fontsize=5.5)
    with pytest.raises(ValueError):
        fsave.save(fig, "figT_small", style.COL_W, 1.0)
    plt.close(fig)
    fig = plt.figure(figsize=(style.COL_W, 1.0))
    fig.text(0.98, 0.5, "clipped at the right edge")
    with pytest.raises(ValueError):
        fsave.save(fig, "figT_clip", style.COL_W, 1.0)
    plt.close(fig)


def test_overlapping_text_is_refused_but_stacked_lines_are_not(dirs):
    fig = plt.figure(figsize=(style.COL_W, 1.0))
    fig.text(0.2, 0.5, "View-Head")
    fig.text(0.22, 0.5, "State-Head")
    assert any("overlap" in p for p in fsave.layout_problems(fig))
    with pytest.raises(ValueError):
        fsave.save(fig, "figT_overlap", style.COL_W, 1.0)
    plt.close(fig)
    # Two 7 pt lines set 8 pt apart touch only through their line boxes, not their glyphs: not a collision.
    fig = plt.figure(figsize=(style.COL_W, 1.0))
    fig.text(0.1, 0.5, "View-Head reads z", fontsize=7)
    fig.text(0.1, 0.5 - 8 / 72.0, "State-Head reads h", fontsize=7)
    assert fsave.layout_problems(fig) == []
    plt.close(fig)
