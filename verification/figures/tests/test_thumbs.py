"""Tests of vdmfig.thumbs, the video stills in the figures.

Why these matter: a still must print sharp but the PDF must not carry full 1280x720 frames (a filmstrip of 16 of them
would bloat the paper and the reader gains nothing): the PDF holds each still at 300 dpi of its printed size,
resampled once with Lanczos and embedded without further interpolation. A still drawn into a box of another aspect
would distort the scene, so that is refused. A tone curve, when a clip is too dark, must be one documented global
curve: the helper applies the caller's curve to every pixel the same way.
"""
import os
import re
import subprocess
import sys

import numpy as np
import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vdmfig import save as fsave  # noqa: E402
from vdmfig import style, thumbs  # noqa: E402

style.setup()
import matplotlib.pyplot as plt  # noqa: E402


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(fsave, "FIG_DIR", str(tmp_path / "fig"))
    monkeypatch.setattr(fsave, "PREVIEW_DIR", str(tmp_path / "preview"))
    return tmp_path


def inch_axes(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_axis_off()
    return fig, ax


def frame(h=720, w=1280):
    rng = np.random.RandomState(0)
    return rng.randint(0, 256, size=(h, w, 3)).astype(np.uint8)


def test_the_pdf_holds_each_still_at_300_dpi_of_its_printed_size(dirs):
    fig, ax = inch_axes(style.COL_W, 1.0)
    thumbs.thumbnail(ax, frame(), (0.2, 0.2 + 1.2, 0.1, 0.1 + 0.675))          # 1.2 x 0.675 in, 16:9
    thumbs.thumbnail(ax, frame(), (1.6, 1.6 + 0.8, 0.1, 0.1 + 0.45))           # 0.8 x 0.45 in
    assert ax.get_xlim() == (0.0, style.COL_W) and ax.get_ylim() == (0.0, 1.0)  # the canvas is not rescaled
    pdf = fsave.save(fig, "figT_thumbs", style.COL_W, 1.0)
    plt.close(fig)
    out = subprocess.run(["pdfimages", "-list", pdf], capture_output=True, text=True, check=True).stdout
    rows = [ln.split() for ln in out.splitlines()[2:] if ln.strip()]
    sizes = sorted((int(r[3]), int(r[4])) for r in rows)
    assert sizes == [(240, 135), (360, 202)] or sizes == [(240, 135), (360, 203)]
    for r in rows:
        assert abs(int(r[12]) - 300) <= 2 and abs(int(r[13]) - 300) <= 2, r       # x-ppi, y-ppi


def test_a_box_of_another_aspect_is_refused():
    fig, ax = inch_axes(style.COL_W, 1.0)
    with pytest.raises(ValueError):
        thumbs.thumbnail(ax, frame(), (0.2, 1.2, 0.1, 0.9))                    # 1.0 x 0.8 in for a 16:9 still
    plt.close(fig)


def test_a_tone_curve_is_applied_to_every_pixel_the_same_way():
    fig, ax = inch_axes(style.COL_W, 1.0)
    flat = np.full((90, 160, 3), 64, dtype=np.uint8)
    im = thumbs.thumbnail(ax, flat, (0.2, 1.0, 0.1, 0.55), tone=lambda x: np.sqrt(x))
    arr = np.asarray(im.get_array())
    assert arr.dtype == np.uint8 and arr.min() == arr.max() == 128              # sqrt(64/255) * 255 = 127.7
    plt.close(fig)


def clip(h, dark_top=0, dark_bottom=0, n=3, level=150):
    """n frames of height h, bright except the first dark_top and the last dark_bottom rows (a letterbox)."""
    f = np.full((n, h, 40, 3), level, dtype=np.uint8)
    if dark_top:
        f[:, :dark_top] = 3
    if dark_bottom:
        f[:, h - dark_bottom:] = 3
    return f


def test_the_crop_drops_letterbox_bars_and_the_bottom_band_where_source_logos_sit():
    # The paper never names the video source, and the source logo sits either bottom-left in the picture or in a
    # bottom letterbox bar. One rule per clip (the same rows for every still of it, from the row means over all of its
    # stills): drop the leading and trailing runs of dark rows (mean < 12), and never keep rows below 0.85 H.
    assert thumbs.crop_rows(clip(100)) == (0, 85)                                # no bars: the bottom 15 % goes
    assert thumbs.crop_rows(clip(100, dark_top=10, dark_bottom=10)) == (10, 85)  # bars at 0.10 H each
    assert thumbs.crop_rows(clip(100, dark_top=12, dark_bottom=30)) == (12, 70)  # a tall bottom bar wins
    assert thumbs.crop_rows(clip(720)) == (0, 612)                                # 720-row frames keep 612 rows


def test_with_the_top_band_a_logo_in_a_top_corner_does_not_survive_the_crop():
    # A source logo can also sit in a top corner of the picture with no dark rows above it (Fig. 3's selected clip:
    # rows 38-67 of 720), where the letterbox rule keeps it. Ruling 2026-12-08: when any still of a figure shows a
    # top-corner logo, every still of that figure also loses the top band, r0 = max(r0, ceil(0.10 H)).
    f = clip(720)
    f[:, 38:68, 2:12] = 255                                  # the logo, at the same place in every still
    r0, r1 = thumbs.crop_rows(f)
    assert (r0, r1) == (0, 612) and (f[:, r0:r1] == 255).any()       # the default keeps it: why the band exists
    r0, r1 = thumbs.crop_rows(f, top_band=True)
    assert (r0, r1) == (72, 612)                                     # ceil(0.10 x 720) = 72
    assert not (f[:, r0:r1] == 255).any()                            # no logo pixel is left in any still
    assert thumbs.crop_rows(clip(100, dark_top=4), top_band=True) == (10, 85)    # the band reaches past a thin bar
    assert thumbs.crop_rows(clip(100, dark_top=12), top_band=True) == (12, 85)   # a taller bar keeps its own edge


def test_the_crop_reads_the_row_means_of_all_stills_and_only_the_outer_dark_runs():
    f = clip(100, n=2)
    f[0, :20] = 0                       # one frame dark at the top, the other bright: row mean 75, kept
    f[:, 40:50] = 0                     # a dark band inside the picture is content, not a letterbox
    assert thumbs.crop_rows(f) == (0, 85)
    with pytest.raises(ValueError):
        thumbs.crop_rows(np.zeros((2, 50, 40, 3), dtype=np.uint8))             # nothing but dark rows
