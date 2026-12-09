"""Glyphs shared across figures, so that Fig. 2(a) and Fig. 4 (and the supplement) draw them identically.

  frame_ticks(ax, xs, y, inside)  frames as upright ticks: filled ink where the frame lies inside the evidence span
                                  (a HIT), hollow (white with an ink outline) otherwise (a MISS)
  evidence_span(ax, x0, x1, ...)  the evidence span: a #fff1b3 wash over [x0, x1] and a #c1a00a bracket above it

Sizes are in points, positions in data coordinates, so the glyphs look the same on any axes. Gold and the wash are
below 3:1 contrast on white: the bracket is always a shape, never the only carrier of a label (label it in ink).
"""
import numpy as np
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path
from matplotlib.patches import Rectangle

from . import style

TICK_ASPECT = 0.36              # width / height of a frame tick
TICK_H_PT = 6.0                 # default tick height
TICK_EDGE_PT = 0.5              # outline of a tick
BRACKET_LW_PT = 1.0
BRACKET_DROP_PT = 2.5           # length of the bracket's end ticks

_CODES5 = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]
# A custom marker path is scaled so that its largest |coordinate| is 0.5 marker sizes. The centred tick spans
# y in [-0.5, 0.5] (height = markersize); the base tick spans y in [0, 1] (height = markersize / 2) and stands on y.
_TICK_CENTER = MarkerStyle(Path([(-TICK_ASPECT / 2, -0.5), (TICK_ASPECT / 2, -0.5), (TICK_ASPECT / 2, 0.5),
                                 (-TICK_ASPECT / 2, 0.5), (-TICK_ASPECT / 2, -0.5)], _CODES5))
_TICK_BASE = MarkerStyle(Path([(-TICK_ASPECT / 2, 0.0), (TICK_ASPECT / 2, 0.0), (TICK_ASPECT / 2, 1.0),
                               (-TICK_ASPECT / 2, 1.0), (-TICK_ASPECT / 2, 0.0)], _CODES5))
_DROP = MarkerStyle(Path([(0.0, 0.0), (0.0, -1.0)], [Path.MOVETO, Path.LINETO]))   # hangs below its point


def frame_ticks(ax, xs, y, inside, height_pt=TICK_H_PT, color=style.INK, anchor="base", zorder=4):
    """Draw one tick per frame at x = xs[i]; filled where inside[i] is true, hollow otherwise. anchor "base": the
    ticks stand on y (a timeline); "center": they are centred on y."""
    xs = np.asarray(xs, dtype=float)
    inside = np.asarray(inside, dtype=bool)
    if xs.shape != inside.shape:
        raise ValueError("xs and inside differ in length")
    if anchor not in ("base", "center"):
        raise ValueError("anchor must be 'base' or 'center'")
    mk, ms = (_TICK_BASE, 2.0 * height_pt) if anchor == "base" else (_TICK_CENTER, height_pt)
    common = dict(linestyle="none", marker=mk, markersize=ms, markeredgewidth=TICK_EDGE_PT,
                  markeredgecolor=color, zorder=zorder)
    if inside.any():
        ax.plot(xs[inside], np.full(inside.sum(), y), markerfacecolor=color, **common)
    if (~inside).any():
        ax.plot(xs[~inside], np.full((~inside).sum(), y), markerfacecolor="white", **common)


def evidence_span(ax, x0, x1, y0=None, y1=None, bracket_y=None, lw=BRACKET_LW_PT, drop_pt=BRACKET_DROP_PT,
                  zorder=1):
    """Wash over [x0, x1] x [y0, y1] (omitted when y0 is None) and a bracket at bracket_y (omitted when None)."""
    if x1 <= x0:
        raise ValueError("evidence span needs x0 < x1")
    if y0 is not None:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=style.WASH, edgecolor="none", zorder=zorder))
    if bracket_y is not None:
        ax.plot([x0, x1], [bracket_y, bracket_y], color=style.GOLD, linewidth=lw, solid_capstyle="projecting",
                zorder=zorder + 1)
        ax.plot([x0, x1], [bracket_y, bracket_y], linestyle="none", marker=_DROP, markersize=2 * drop_pt,
                markeredgewidth=lw, markeredgecolor=style.GOLD, zorder=zorder + 1)
