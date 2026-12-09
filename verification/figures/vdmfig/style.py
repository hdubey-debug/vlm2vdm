"""House style of the paper's figures: one font, sizes, line widths, the fixed palette and markers.

Call setup() once, before any figure is created. Font: Inter (static TrueType, weights 300-600, from ~/.fonts),
chosen by the glyph test in ../glyph_test.py over every character the figures need; Nimbus Sans, the other
candidate, has no check mark and only CFF outlines. Inter ships no italic here, so every mathtext face (it and bfit
included) is upright Inter. Mathtext subscripts render at 0.7 x the base size: a 7 pt label has 4.9 pt subscripts.
Inter has no glyph for: U+2208-2209 (element of), U+2282 U+2286 U+222A U+2229 (subset, union, intersection),
U+2207 U+2261 U+221D U+223C U+2243 U+2245 U+226A U+226B, angle brackets and floor/ceiling brackets, U+2714 U+21A6.
Write "q = 0.5, 1, 2, inf" rather than an element-of sign; a missing glyph raises (install_glyph_errors).

Colours and markers are fixed by entity (never by rank or plotting order). Sky blue (View-Head) and gold (evidence
span) are below 3:1 contrast on white: always pair them with a marker, a label in ink, or both, and never set text
in them.
"""
import logging
import os
import warnings

TEXT_W = 6.875          # in: CVPR text width (figure*)
COL_W = 3.25            # in: one column (figure)

FAMILY = "Inter"
FONT_DIR = os.path.expanduser("~/.fonts")
FONT_FILES = ("inter-300.ttf", "inter-400.ttf", "inter-500.ttf", "inter-600.ttf")

# text sizes (pt); 6 pt is the absolute minimum anywhere
FS = 7.0                # body text of a figure
FS_SMALL = 6.5          # tick labels, legends, secondary labels
FS_PANEL = 8.0          # panel letters (a), (b)
FS_MIN = 6.0

# line widths (pt)
LW_DATA = 1.25
LW_AXIS = 0.5
LW_CONST = 0.75
LW_RULE = 0.5

INK = "#222222"
MUTED = "#555555"       # secondary text (7.5:1 on white)
RULE = "#9a9a9a"        # thin rules and scaffolding lines (not for text)
FILL = "#f3f3f3"        # light box fill
GOLD = "#c1a00a"        # evidence span bracket
WASH = "#fff1b3"        # evidence span wash

ENTITIES = ("direct", "temp1", "headA", "headD", "kllora")
COLOR = {"direct": "#222222", "temp1": "#009E73", "headA": "#56B4E9", "headD": "#0072B2", "kllora": "#D55E00"}
MARKER = {"direct": "o", "temp1": "^", "headA": "v", "headD": "D", "kllora": "s"}
LABEL = {"direct": "Direct", "temp1": "1-Temp", "headA": "View-Head", "headD": "State-Head", "kllora": "KL-LoRA"}   # legend names
CONST_LABEL = "Constant guess (oracle)"
CONST_STYLE = {"color": INK, "linestyle": (0, (4.0, 2.0)), "linewidth": LW_CONST}
HIT, MISS = "HIT", "MISS"

_registered = False


def series_style(entity, matched=False):
    """Line2D keyword arguments for one entity; a matched control keeps the parent colour, hollow marker, dashed."""
    c = COLOR[entity]
    kw = {"color": c, "marker": MARKER[entity], "linewidth": LW_DATA, "markersize": 4.0, "markeredgewidth": 0.9,
          "markerfacecolor": c, "markeredgecolor": c, "linestyle": "-", "label": LABEL[entity]}
    if matched:
        kw.update(markerfacecolor="white", linestyle=(0, (3.0, 1.6)), label="Matched " + LABEL[entity])
    return kw


class MissingGlyphError(UserWarning):
    """A glyph is missing or a font fell back (matplotlib only logs these)."""


class _RaiseOnFallback(logging.Handler):
    # matplotlib reports a missing mathtext glyph (matplotlib.mathtext) and a font-family fallback
    # (matplotlib.font_manager) through logging, not warnings; raising in emit propagates to the drawing call.
    PATTERNS = ("does not have a glyph for", "not found. Falling back")

    def emit(self, record):
        msg = record.getMessage()
        if any(p in msg for p in self.PATTERNS):
            raise MissingGlyphError(msg)


_HANDLER = _RaiseOnFallback(level=logging.WARNING)


def install_glyph_errors():
    """Make every missing glyph raise: text (a matplotlib warning, made an error in the current warnings context)
    and mathtext glyphs and font fallbacks (matplotlib log records, raised by a handler installed once)."""
    warnings.filterwarnings("error", message=r"Glyph \d+ .*missing from font")
    for name in ("matplotlib.mathtext", "matplotlib.font_manager"):
        logger = logging.getLogger(name)
        if _HANDLER not in logger.handlers:
            logger.addHandler(_HANDLER)


def setup():
    """Register Inter, set every rcParam of the house style, and make missing glyphs raise."""
    global _registered
    import matplotlib as mpl
    from cycler import cycler
    from matplotlib import font_manager as fm

    if not _registered:
        for name in FONT_FILES:
            path = os.path.join(FONT_DIR, name)
            if not os.path.isfile(path):
                raise FileNotFoundError("font file missing: %s" % path)
            fm.fontManager.addfont(path)
        _registered = True
    found = fm.findfont(fm.FontProperties(family=FAMILY), fallback_to_default=False)
    if os.path.basename(found) != "inter-400.ttf":
        raise RuntimeError("Inter regular did not resolve (got %s)" % found)

    mpl.rcParams.update({
        "font.family": [FAMILY], "font.sans-serif": [FAMILY], "font.size": FS, "font.weight": "normal",
        "mathtext.fontset": "custom", "mathtext.rm": FAMILY, "mathtext.it": FAMILY, "mathtext.sf": FAMILY,
        "mathtext.tt": FAMILY, "mathtext.cal": FAMILY, "mathtext.bf": FAMILY + ":bold",
        "mathtext.bfit": FAMILY + ":bold", "mathtext.fallback": None, "mathtext.default": "it",
        "axes.unicode_minus": True,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL,
        "legend.fontsize": FS_SMALL, "legend.title_fontsize": FS_SMALL, "figure.titlesize": FS,
        "axes.linewidth": LW_AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "axes.prop_cycle": cycler(color=[INK]),          # colour comes from the entity, never from plot order
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": LW_AXIS,
        "ytick.major.width": LW_AXIS, "xtick.minor.width": LW_AXIS, "ytick.minor.width": LW_AXIS,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "lines.linewidth": LW_DATA, "lines.markersize": 4.0, "patch.linewidth": LW_RULE,
        "legend.frameon": False, "legend.handlelength": 1.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "standard", "savefig.dpi": 300,
        "figure.constrained_layout.use": False,
    })
    install_glyph_errors()
