"""Helpers shared by the supplement figure scripts (paper/figures/figS*_*.py). The toolkit (vdmfig) is not edited;
this module only builds on it, with the conventions of the main figures (fig5_mechanisms.py): rungs as categories
0f 4f 8f 16f 30f with a muted 30f label behind a dotted separator, a sideways dodge per entity, inch-based placement.

  Canvas(W, H)               a figure placed in inches: axes_in(x0, y0, w, h), text(x, y, s), a full-canvas overlay
  rung_axis(ax)              the rung categories on x (30f: unseen density)
  series(entity, matched)    Line2D keywords of an entity (vdmfig.style.series_style;
                             Matched State-Head hollow + dashed)
  text_runs(...)             a label with a subscript written as separate text runs (base, then a 6 pt subscript):
                             mathtext would set the subscript at 0.7 x the base size, below 6 pt at 7 pt text
  logo_crop(frames, top_band) the rows kept of a clip's stills so that no source-channel logo remains (task-8 rule)
  append_log(name, ...)      a section appended to logs/<name>_inputs.txt after vn.write_log (e.g. figdata cell ids
                             that VERIFIED_NUMBERS does not hold)
  finish(fig, name, W, H)    save to paper/latex/fig/suppl/<name>.pdf (+ previews) and write the inputs log
"""
import math
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from vdmfig import style, vn  # noqa: E402
from vdmfig import save as fsave  # noqa: E402

INK, MUTED, RULE = style.INK, style.MUTED, style.RULE
FS, FSS, FS_SUB = style.FS, style.FS_SMALL, style.FS_MIN
RUNG_IDS = ("f0", "f4", "f8", "f16", "f30")
RUNG_LABELS = ("0f", "4f", "8f", "16f", "30f")
VARIANTS = ("direct", "temp1", "headA", "headD", "kllora", "mheadD")      # mheadD = Matched State-Head
DODGE = dict(zip(VARIANTS, (-0.2, -0.12, -0.04, 0.04, 0.12, 0.2)))
REF = dict(color=MUTED, lw=0.6, ls=(0, (3.0, 2.0)), zorder=1)            # dashed reference (not the constant guess)

# logo crop (task-8 coordinator rule, 2026-12-08): rows whose mean intensity over the clip's stills is below
# DARK_ROW_MEAN are letterbox; the bottom (1 - BOTTOM_KEEP) of the frame holds the channel logo when there is none
DARK_ROW_MEAN = 12
BOTTOM_KEEP = 0.85
TOP_BAND = 0.10        # top_band=True (rule extension 2026-12-08, a logo in a top corner): r0 >= ceil(0.10 H)


def setup():
    """vdmfig.style.setup(), then pyplot (imported only after the house style is set)."""
    style.setup()
    import matplotlib.pyplot as plt
    return plt


def series(entity, matched=False, **over):
    kw = dict(style.series_style(entity, matched=matched))
    kw.update(over)
    return kw


def entity_of(v):
    """(entity, matched) of a VERIFIED_NUMBERS variant token: mheadD is the matched State-Head."""
    return ("headD", True) if v == "mheadD" else (v, False)


def fmt(t, decimals=2):
    """Tick label: '0' for zero, otherwise the shortest decimal form (at most `decimals`), with a true minus sign."""
    s = "0" if abs(t) < 1e-12 else "%.*f" % (decimals, t)
    if "." in s:                       # strip trailing zeros of the decimals only ("10" must stay "10")
        s = s.rstrip("0").rstrip(".")
    return s.replace("-", "−")


def thousands(t):
    return "{:,}".format(int(round(t)))


class Canvas(object):
    """A W x H inch figure on which axes and texts are placed in inches from the bottom-left corner."""

    def __init__(self, plt, W, H):
        self.W, self.H = W, H
        self.fig = plt.figure(figsize=(W, H))
        self.over = self.fig.add_axes([0, 0, 1, 1], zorder=-1)      # overlay for lines drawn in inches
        self.over.set_axis_off()
        self.over.set_xlim(0, W)
        self.over.set_ylim(0, H)

    def axes_in(self, x0, y0, w, h, **kw):
        return self.fig.add_axes([x0 / self.W, y0 / self.H, w / self.W, h / self.H], **kw)

    def text(self, x, y, s, size=FS, weight="normal", color=INK, ha="left", va="baseline", **kw):
        return self.fig.text(x / self.W, y / self.H, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va,
                             **kw)

    def panel(self, x, y, letter, title=None):
        """Panel letter '(a)' at FS_PANEL semibold, an optional short title after it (as in the main figures)."""
        t = self.text(x, y, "(%s)" % letter, size=style.FS_PANEL, weight="semibold")
        if title:
            self.text(x + 0.25, y, title)
        return t


def rung_axis(ax, labels=True, n=5):
    """Rung categories 0f ... on x = 0, 1, ...; with all five rungs, 30f gets a muted label behind a dotted line."""
    ax.set_xlim(-0.45, n - 0.55)
    ax.set_xticks(range(n))
    ax.set_xticklabels(RUNG_LABELS[:n] if labels else [])
    if n == 5:
        if labels:
            ax.get_xticklabels()[-1].set_color(MUTED)
        ax.axvline(3.5, color=RULE, lw=0.35, ls=(0, (1.5, 1.5)), zorder=0)


def text_runs(ax, x, y, runs, ha="left", va="baseline", transform=None, color=INK, weight="normal", zorder=5):
    """Draw runs [(text, size_pt, rise_pt)] side by side, the group anchored at (x, y) by ha (left / center / right).
    A subscript is a run with a smaller size (>= 6 pt) and a negative rise. Returns the Text objects."""
    from matplotlib.transforms import offset_copy
    fig = ax.figure
    trans = transform if transform is not None else ax.transData
    renderer = fig.canvas.get_renderer()
    widths = []
    for s, size, _ in runs:
        if size < style.FS_MIN - 1e-9:
            raise ValueError("text run %r below %.1f pt" % (s, style.FS_MIN))
        t = fig.text(0, 0, s, fontsize=size, fontweight=weight)
        widths.append(t.get_window_extent(renderer).width * 72.0 / fig.dpi)
        t.remove()
    total = sum(widths)
    dx = {"left": 0.0, "center": -total / 2.0, "right": -total}[ha]
    out = []
    for (s, size, rise), w in zip(runs, widths):
        tr = offset_copy(trans, fig=fig, x=dx, y=rise, units="points")
        out.append(ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha="left", va=va, transform=tr,
                           zorder=zorder))
        dx += w
    return out


def sub(base, index, size=FS, rise=-1.6):
    """Runs for 'base' with the subscript 'index' (6 pt), e.g. sub('D', '1') for D with subscript 1."""
    return [(base, size, 0.0), (index, FS_SUB, rise)]


def logo_crop(frames, top_band=False):
    """(r0, r1): rows [r0, r1) kept at full width for every still of one clip. rowmean = mean intensity per row over
    all the frames passed (those the figure shows); r0 = end of the leading run of rows with rowmean < 12 (0 if
    none); b = start of the trailing run (H if none); r1 = min(b, floor(0.85 H)). top_band=True (set for every clip
    of a figure in which any still shows a top-corner logo) also sets r0 = max(r0, ceil(0.10 H)). No tone change."""
    import numpy as np
    frames = np.asarray(frames)
    H = frames.shape[1]
    rowmean = frames.astype(np.float64).mean(axis=(0, 2, 3))
    dark = rowmean < DARK_ROW_MEAN
    r0 = 0
    while r0 < H and dark[r0]:
        r0 += 1
    b = H
    while b > r0 and dark[b - 1]:
        b -= 1
    if top_band:
        r0 = max(r0, int(math.ceil(TOP_BAND * H)))
    r1 = min(b, int(math.floor(BOTTOM_KEEP * H)))
    if r1 <= r0:
        raise ValueError("logo crop leaves no rows (r0 %d, r1 %d)" % (r0, r1))
    return r0, r1


def append_log(name, title, lines):
    """Append '## title (n)' and the lines to logs/<name>_inputs.txt (call after vn.write_log)."""
    path = os.path.join(vn.LOG_DIR, "%s_inputs.txt" % name)
    with open(path, "a") as f:
        f.write("\n## %s (%d)\n" % (title, len(lines)))
        for ln in lines:
            f.write(ln + "\n")
    return path


def finish(fig, name, W, H, extra_log=None):
    """Save the supplement figure (exact size, layout check, previews) and write its inputs log; extra_log: a list of
    (title, lines) sections appended to the log."""
    pdf = fsave.save(fig, name, W, H, suppl=True)
    log = vn.write_log(name)
    for title, lines in (extra_log or []):
        append_log(name, title, lines)
    print(pdf)
    print(log)
    return pdf, log
