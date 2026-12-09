"""Write a figure at its exact print size, with clean metadata, plus PNG previews rendered from the PDF itself.

  save(fig, name, width_in, height_in, suppl=False)
    -> paper/latex/fig/<name>.pdf (or paper/latex/fig/suppl/<name>.pdf)
       paper/preview_pdf/figures/<name>.png (300 dpi) and <name>_x2.png (600 dpi), rasterised from the PDF by
       pdftoppm, so a preview shows exactly what the PDF contains (embedded fonts included)

The page is the figure canvas (no bbox_inches='tight'); width_in must be the text width (6.875 in) or the column
width (3.25 in). PDF metadata: Title = name and nothing else (no Creator/Producer banner, no date).
Before writing, layout_problems() must come back empty: no text below 6 pt, no text running off the canvas, no two
labels overlapping. Pass check_layout=False only for a reason stated in the figure script.
"""
import os
import re
import subprocess

from . import style

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(os.path.dirname(HERE))
FIG_DIR = os.path.join(PAPER, "latex", "fig")
PREVIEW_DIR = os.path.join(PAPER, "preview_pdf", "figures")
NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")
OVERLAP_TOL_PT = 0.75   # bounding boxes are shrunk by this much on each side before the overlap test


def _texts(fig):
    """The text artists a figure script places: figure texts, axes texts, titles, axis labels, legend texts
    (tick labels are left to matplotlib's tick layout)."""
    out = list(fig.texts)
    for ax in fig.axes:
        out += list(ax.texts) + [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]
        leg = ax.get_legend()
        if leg is not None:
            out += list(leg.get_texts()) + [leg.get_title()]
    leg = getattr(fig, "legends", [])
    for lg in leg:
        out += list(lg.get_texts()) + [lg.get_title()]
    return [t for t in out if t.get_visible() and t.get_text().strip()]


def layout_problems(fig):
    """List of layout defects: text smaller than style.FS_MIN, text outside the canvas, overlapping texts."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px_per_pt = fig.dpi / 72.0
    W, H = fig.bbox.width, fig.bbox.height
    tol = OVERLAP_TOL_PT * px_per_pt
    problems, boxes = [], []
    for t in _texts(fig):
        s = t.get_text().replace("\n", " ")
        if t.get_fontsize() < style.FS_MIN - 1e-9:
            problems.append("text below %.1f pt (%.2f pt): %r" % (style.FS_MIN, t.get_fontsize(), s))
        bb = t.get_window_extent(renderer)
        if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > W + 0.5 or bb.y1 > H + 0.5:
            problems.append("text outside the canvas: %r" % s)
        boxes.append((s, bb))
    for i in range(len(boxes)):
        si, a = boxes[i]
        for j in range(i + 1, len(boxes)):
            sj, b = boxes[j]
            if (min(a.x1, b.x1) - max(a.x0, b.x0) > 2 * tol) and (min(a.y1, b.y1) - max(a.y0, b.y0) > 2 * tol):
                problems.append("text overlap: %r / %r" % (si, sj))
    return problems


def _pdftoppm(pdf, width_in, height_in, dpi, out_base):
    # pdftoppm 21.01 rounds the pixel size up by one (976 px for 3.25 in at 300 dpi, with -r or -scale-to alike);
    # -W/-H crop that partial edge pixel, so the preview is exactly dpi x print size at exactly dpi.
    w, h = int(round(width_in * dpi)), int(round(height_in * dpi))
    subprocess.run(["pdftoppm", "-r", str(dpi), "-W", str(w), "-H", str(h), "-png", "-singlefile", pdf, out_base],
                   check=True)


def save(fig, name, width_in, height_in, suppl=False, check_layout=True):
    """Write the PDF and its two previews; return the PDF path."""
    import matplotlib as mpl

    if not NAME_RE.match(name):
        raise ValueError("figure name must be [A-Za-z0-9_]+, got %r" % (name,))
    if not any(abs(width_in - w) < 1e-9 for w in (style.TEXT_W, style.COL_W)):
        raise ValueError("width %.4f in is neither the text width %.3f nor the column width %.2f"
                         % (width_in, style.TEXT_W, style.COL_W))
    w, h = fig.get_size_inches()
    if abs(w - width_in) > 1e-9 or abs(h - height_in) > 1e-9:
        raise ValueError("figure is %.4f x %.4f in, not the declared %.4f x %.4f in" % (w, h, width_in, height_in))
    if check_layout:
        problems = layout_problems(fig)
        if problems:
            raise ValueError("layout problems in %s:\n  " % name + "\n  ".join(problems))
    out_dir = os.path.join(FIG_DIR, "suppl") if suppl else FIG_DIR
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    pdf = os.path.join(out_dir, name + ".pdf")
    meta = {"Title": name, "Author": None, "Subject": None, "Keywords": None, "Creator": None, "Producer": None,
            "CreationDate": None, "ModDate": None}
    with mpl.rc_context({"savefig.bbox": "standard", "pdf.fonttype": 42}):
        fig.savefig(pdf, format="pdf", metadata=meta)
    _pdftoppm(pdf, width_in, height_in, 300, os.path.join(PREVIEW_DIR, name))
    _pdftoppm(pdf, width_in, height_in, 600, os.path.join(PREVIEW_DIR, name + "_x2"))
    return pdf
