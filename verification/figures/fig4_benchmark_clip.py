#!/usr/bin/env python3
"""Fig. 4 (Sec. 4.3-4.4): one benchmark clip (c085), its coverage by the five frame rungs, and three of its items.

  /usr/bin/python3 -B paper/figures/fig4_benchmark_clip.py
  -> paper/latex/fig/fig4_benchmark_clip.pdf (6.875 in wide), previews in paper/preview_pdf/figures/,
     inputs log paper/figures/logs/fig4_benchmark_clip_inputs.txt

No model output appears in this figure. Sources, each logged with its sha256 (vn.source):
  - Scene caption: record.setting of benchmark/main/records/c085.json, verbatim up to the cut (see Caption below).
  - Items, verbatim (text, options, answers, scope, evidence spans): c085-N01 / c085-N02 (the Yes/No twin pair),
    c085-C01 (Choice), c085-S02 (Score/Count), from benchmark/release/film15/data/items.jsonl.
  - Frames: the evaluation's frame cache, i.e. the frames the model saw, with their t_rel_s. The filmstrip and the
    16f / 8f / 4f rows use the 16-frame cache (positions of the evaluation's views table: all 16; 0, 2, ..., 14;
    0, 4, 8, 12); the 30f row uses the 30-frame cache.
  - HIT / MISS: the stored per-row `hit` field of film15_eval/results/preds_noul.npz for c085-N01. The evaluation
    classifies hit/miss only at 8f and 4f (1 = hit, 0 = miss); at 30f, 16f and 0f it stores -1 (not classified).
    The 30f and 16f words therefore use the same rule as the evaluation (eval_bench.hit: some frame time lies in
    [span start - 1/fps, span end + 1/fps], closed, fps = the clip's source frame rate from its 16-frame cache),
    re-implemented in hit() below and asserted to reproduce the stored 8f and 4f values; 0f has no frames.
Ticks: filled when the frame time lies in that closed interval (one source frame of tolerance), hollow otherwise.
Stills: drawn at 300 dpi of their printed size (vdmfig.thumbs), centred on their t_rel_s; no tone curve. Every still
keeps the same rows, thumbs.crop_rows over the 16 stills (main-session rule: drop the outer dark letterbox rows and
everything below 0.85 H, so no source logo remains; logged with vn.design).
Spans: the Yes/No pair's evidence span [1.0, 2.5] s has the wash and the thick bracket, and it is the span the ticks and
HIT/MISS refer to; the Choice item's span [0.0, 3.5] s has a thinner bracket above it.
Caption: record.setting does not fit one line at 7 pt, so it is cut after the last comma that fits, then "…".
Layout: the cards' text is wrapped first; the figure height then follows from the tallest card.
"""
import json
import math
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from vdmfig import glyphs, style, thumbs, vn  # noqa: E402
from vdmfig import save as fsave  # noqa: E402

style.setup()
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

NAME = "fig4_benchmark_clip"
W = style.TEXT_W
INK, MUTED, RULE = style.INK, style.MUTED, style.RULE
FS, FSS = style.FS, style.FS_SMALL
CLIP = "c085"
ITEMS = ("c085-N01", "c085-N02", "c085-C01", "c085-S02")

# ------------------------------------------------------------------------------------------------------- sources
items_path = vn.source("benchmark/release/film15/data/items.jsonl",
                       "items c085-N01, c085-N02, c085-C01, c085-S02: text, options, answer, scope, evidence span")
ITEM = {}
with open(items_path) as f:
    for line in f:
        it = json.loads(line)
        if it["item_id"] in ITEMS:
            ITEM[it["item_id"]] = it
assert sorted(ITEM) == sorted(ITEMS), sorted(ITEM)
with open(vn.source("benchmark/main/records/%s.json" % CLIP, "record.setting (scene caption)")) as f:
    SETTING = json.load(f)["record"]["setting"]
cache = {}
for n in ("n16", "n30"):
    with open(vn.source("film15_eval/frames/%s/film15/%s.json" % (n, CLIP), "t_rel_s and fps of the %s frame cache"
                        % n)) as f:
        cache[n] = json.load(f)
FRAMES16 = np.load(vn.source("film15_eval/frames/n16/film15/%s.npy" % CLIP, "the 16 frames the model saw (stills)"))
CROP = vn.design("stills.%s.crop_rows" % CLIP, thumbs.crop_rows(FRAMES16),
                  "main-session crop rule 2026-12-08 (no source logo): vdmfig.thumbs.crop_rows over the 16 stills")
STILLS = FRAMES16[:, CROP[0]:CROP[1]]
preds = np.load(vn.source("film15_eval/results/preds_noul.npz", "stored per-row hit field of c085-N01"),
                allow_pickle=False)
POS = {"16f": vn.design("rungs.16f.positions", tuple(range(16)), "film15_eval/views_bench.py VIEWS (full_d, n16)"),
       "8f": vn.design("rungs.8f.positions", tuple(range(0, 16, 2)), "film15_eval/views_bench.py VIEWS (full_m, n16)"),
       "4f": vn.design("rungs.4f.positions", (0, 4, 8, 12), "film15_eval/views_bench.py VIEWS (full_s, n16)")}
VIEW = {"30f": "v30", "16f": "full_d", "8f": "full_m", "4f": "full_s", "0f": "none"}   # the npz's view names
RUNGS = ("30f", "16f", "8f", "4f", "0f")

t16 = [float(t) for t in cache["n16"]["t_rel_s"]]
assert len(t16) == FRAMES16.shape[0] == 16 and len(cache["n30"]["t_rel_s"]) == 30
TIMES = {"30f": [float(t) for t in cache["n30"]["t_rel_s"]], "0f": []}
for r in ("16f", "8f", "4f"):
    TIMES[r] = [t16[p] for p in POS[r]]
FPS = float(cache["n16"]["fps"])
pair = ITEM["c085-N01"]
SPAN = tuple(float(x) for x in pair["evidence_span"])
assert tuple(ITEM["c085-N02"]["evidence_span"]) == tuple(pair["evidence_span"])
CLIP_END = float(ITEM["c085-S02"]["evidence_span"][1])          # a global item's span is the whole clip, 0-15 s
assert ITEM["c085-S02"]["scope"] == "global" and float(ITEM["c085-S02"]["evidence_span"][0]) == 0.0


def hit(times, span, fps):
    """eval_bench.hit: True when some frame time lies in [span[0] - 1/fps, span[1] + 1/fps] (closed)."""
    lo, hi = span[0] - 1.0 / fps, span[1] + 1.0 / fps
    return any(lo <= t <= hi for t in times)


def in_span(t):
    return SPAN[0] - 1.0 / FPS <= t <= SPAN[1] + 1.0 / FPS


STORED = {}
for r in RUNGS:
    rows = np.where((preds["item_id"] == "c085-N01") & (preds["view"] == VIEW[r]))[0]
    assert len(rows) == 1, (r, rows)
    STORED[r] = int(preds["hit"][rows[0]])
    assert tuple(preds["evidence_span"][rows[0]]) == SPAN and abs(float(preds["fps"][rows[0]]) - FPS) < 1e-9
assert STORED["8f"] == int(hit(TIMES["8f"], SPAN, FPS)) and STORED["4f"] == int(hit(TIMES["4f"], SPAN, FPS))
assert STORED["30f"] == STORED["16f"] == STORED["0f"] == -1
WORD = {}
for r in RUNGS:
    if not TIMES[r]:
        WORD[r] = None                                     # 0f: no frames
    else:
        WORD[r] = STORED[r] == 1 if STORED[r] in (0, 1) else hit(TIMES[r], SPAN, FPS)

# ------------------------------------------------------------------------------------------------------- canvas
fig = plt.figure(figsize=(W, 3.0))             # provisional height: set once the cards are wrapped
ax = fig.add_axes([0, 0, 1, 1])
ax.set_axis_off()
REND = fig.canvas.get_renderer()


def text(x, y, s, size=FS, weight="normal", color=INK, ha="left", va="baseline", **kw):
    return ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, **kw)


def width_in(s, size=FS, weight="normal"):
    t = text(0, 0, s, size=size, weight=weight)
    w = t.get_window_extent(REND).width / fig.dpi
    t.remove()
    return w


def wrap(s, width, size=FS, weight="normal"):
    lines, cur = [], ""
    for word in s.split():
        trial = (cur + " " + word).strip()
        if cur and width_in(trial, size, weight) > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + ([cur] if cur else [])


def line(xs, ys, color=INK, lw=0.5, ls="-", z=2):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")


# ---------------------------------------------------------------------------- cards (planned: offsets below the top)
CARD_GAP = 0.09
CARD_W = (W - 2 * CARD_GAP - 2.80 - 1.80, 2.80, 1.80)   # Choice: one line per option; Score: a 2-line question
PAD = 0.07
LH = 0.11                                      # line pitch of 7 pt text
HEAD = 0.13                                    # card top to the title baseline
BODY = 0.27                                    # card top to the first body baseline
DESC = 0.03                                    # descender below a baseline
OPT_KEY, OPT_TEXT = 0.09, 0.21                 # option key and option text, right of the marker column


class Card(object):
    """A card's content as drawing operations at offsets below the card top; drawn once the height is known."""

    def __init__(self, x0, w, title, sub):
        self.x0, self.w = x0, w
        tw = width_in(title, FS, "semibold")
        assert tw + 0.07 + width_in(sub, FSS) <= w - 2 * PAD, (title, sub)
        self.ops = [("text", HEAD, x0 + PAD, title, dict(weight="semibold")),
                    ("text", HEAD, x0 + PAD + tw + 0.07, sub, dict(size=FSS, color=MUTED))]
        self.d = BODY - LH                         # baseline of the last line placed

    def para(self, s, x_off=0.0, right=0.0, weight="normal", gap=0.0):
        """A wrapped paragraph, gap below the previous line; returns the offset of its first baseline."""
        d0 = self.d + LH + gap
        for j, ln in enumerate(wrap(s, self.w - 2 * PAD - x_off - right, FS, weight)):
            self.ops.append(("text", d0 + j * LH, self.x0 + PAD + x_off, ln, dict(weight=weight)))
            self.d = d0 + j * LH
        return d0

    def options(self, entries, gap):
        """entries: (key, text, correct); the correct one has a filled marker and semibold text (no colour cue)."""
        for i, (key, body, correct) in enumerate(entries):
            wt = "semibold" if correct else "normal"
            d0 = self.para(body, x_off=OPT_TEXT, weight=wt, gap=gap if i == 0 else 0.008)
            self.ops.append(("marker", d0, self.x0 + PAD + 0.03, None, dict(filled=correct)))
            self.ops.append(("text", d0, self.x0 + PAD + OPT_KEY, key, dict(weight=wt)))

    def depth(self):
        return self.d + DESC + PAD


def fmt_span(it):
    a, b = it["evidence_span"]
    return "%.1f–%.1f s" % (a, b)


x = [0.0, CARD_W[0] + CARD_GAP, CARD_W[0] + CARD_W[1] + 2 * CARD_GAP]
# (1) Yes/No twin pair; its answers right-aligned on the first line of each claim; a gold link to the span (drawn below)
ANS_W = 0.22
c1 = Card(x[0], CARD_W[0], "Yes/No twin pair", "%s · span %s" % (pair["scope"], fmt_span(pair)))
for k, iid in enumerate(("c085-N01", "c085-N02")):
    d0 = c1.para(ITEM[iid]["prompt_text"], right=ANS_W, gap=0.05 if k else 0.0)
    c1.ops.append(("text", d0, x[0] + CARD_W[0] - PAD, ITEM[iid]["answer"], dict(weight="semibold", ha="right")))
# (2) Choice
cq = ITEM["c085-C01"]
c2 = Card(x[1], CARD_W[1], "Choice", "%s · span %s" % (cq["scope"], fmt_span(cq)))
c2.para(cq["prompt_text"])
c2.options([(k, cq["options"][k], k == cq["answer"]) for k in sorted(cq["options"])], gap=0.04)
# (3) Score/Count, global
sq = ITEM["c085-S02"]
c3 = Card(x[2], CARD_W[2], "Score/Count", "%s · whole %g s" % (sq["scope"], CLIP_END))
c3.para(sq["prompt_text"])
c3.options([(k, sq["options"][k], int(k) == int(sq["answer"])) for k in sorted(sq["options"], key=int)], gap=0.04)
CARDS = (c1, c2, c3)

# ------------------------------------------------------------------------------- vertical layout (inches below the top)
LAB_X = 0.24                                   # right edge of the row labels
AX0, AX1 = 0.50, 6.30                          # x of 0 s and of the clip end
TW = 0.36                                      # still width; its height follows the cropped frame
TH = TW * STILLS.shape[1] / STILLS.shape[2]
D_CAP, D_BR_CHOICE, D_BR_YESNO, D_STRIP = 0.105, 0.175, 0.28, 0.335
ROW_PITCH = 0.108
TICK_PT = 5.0
SEP = 0.03                                     # extra room below 30f for the dotted line that sets it off
D_ROW = {"30f": D_STRIP + TH + 0.19}           # tick baselines (room above 30f for the HIT/MISS column header)
for i, r in enumerate(RUNGS[1:]):
    D_ROW[r] = D_ROW["30f"] + SEP + (i + 1) * ROW_PITCH
D_SEP = D_ROW["30f"] + (ROW_PITCH + SEP - TICK_PT / 72.0) / 2.0   # midway between 30f and the 16f tick tops
D_AXIS = D_ROW["0f"] + 0.08
D_CARD = D_AXIS + 0.17
H = math.ceil((D_CARD + max(c.depth() for c in CARDS)) * 100.0) / 100.0
fig.set_size_inches(W, H)
ax.set_xlim(0, W)
ax.set_ylim(0, H)


def X(t):
    return AX0 + (AX1 - AX0) * t / CLIP_END


def Y(d):
    return H - d


WORD_X = AX1 + 0.13

# ------------------------------------------------------------------------------------- caption, span, strip, ticks
avail = W - (LAB_X + 0.02)
cut = SETTING
if width_in(SETTING, FS) > avail:                # after the last comma that fits (else the first colon), then "…"
    fits = [c for c in (",".join(SETTING.split(",")[:k]) + ", …" for k in range(1, SETTING.count(",") + 1))
            if width_in(c, FS) <= avail]
    cut = fits[-1] if fits else SETTING.split(":", 1)[0].rstrip() + "…"
    assert width_in(cut, FS) <= avail, cut
text(0.0, Y(D_CAP), CLIP, size=FSS, color=MUTED)
text(LAB_X + 0.02, Y(D_CAP), cut)

# evidence spans: the Yes/No pair's (wash behind the strip and the tick rows, thick bracket), the Choice item's (thin
# bracket above it); the ticks and HIT/MISS refer to the Yes/No span only
glyphs.evidence_span(ax, X(SPAN[0]), X(SPAN[1]), Y(D_ROW["0f"] + 0.03), Y(D_STRIP - 0.025),
                     bracket_y=Y(D_BR_YESNO), zorder=0)
text(X(SPAN[1]) + 0.06, Y(D_BR_YESNO + 0.025), "Yes/No pair", size=FSS)
CSPAN = tuple(float(v) for v in ITEM["c085-C01"]["evidence_span"])
glyphs.evidence_span(ax, X(CSPAN[0]), X(CSPAN[1]), bracket_y=Y(D_BR_CHOICE), lw=0.6, zorder=0)
text(X(CSPAN[1]) + 0.06, Y(D_BR_CHOICE + 0.025), "Choice", size=FSS)
text(W - 0.005, Y(D_STRIP + TH + 0.095), "Yes/No span", size=FSS, color=MUTED, ha="right")

for i, t in enumerate(t16):
    thumbs.thumbnail(ax, STILLS[i], (X(t) - TW / 2, X(t) + TW / 2, Y(D_STRIP + TH), Y(D_STRIP)), zorder=2)

for r in RUNGS:
    y = Y(D_ROW[r])
    text(LAB_X, y, r, color=MUTED if r == "30f" else INK, ha="right")
    line([AX0, AX1], [y, y], color=RULE, lw=0.5, z=1)
    if TIMES[r]:
        glyphs.frame_ticks(ax, [X(t) for t in TIMES[r]], y, [in_span(t) for t in TIMES[r]], height_pt=TICK_PT)
    if WORD[r] is None:
        text(WORD_X, y, "no frames", size=FSS, color=MUTED)
    else:
        glyphs.frame_ticks(ax, [WORD_X + 0.012], y, [WORD[r]], height_pt=TICK_PT)
        text(WORD_X + 0.06, y, style.HIT if WORD[r] else style.MISS, size=FSS, weight="semibold")
# 30f is the density no variant was trained on: lighter label, dotted separator
line([0.0, W], [Y(D_SEP)] * 2, color=RULE, lw=0.35, ls=(0, (1.5, 1.5)))

line([AX0, AX1], [Y(D_AXIS)] * 2, lw=0.5)
for t in range(0, int(round(CLIP_END)) + 1):
    line([X(t)] * 2, [Y(D_AXIS), Y(D_AXIS + (0.035 if t % 5 == 0 else 0.02))], lw=0.5)
for t in range(0, int(round(CLIP_END)) + 1, 5):
    text(X(t), Y(D_AXIS + 0.11), "%d s" % t if t == int(round(CLIP_END)) else "%d" % t, size=FSS, ha="center")

# ------------------------------------------------------------------------------------------------------- cards
CARD_TOP = Y(D_CARD)
for c in CARDS:
    ax.add_patch(FancyBboxPatch((c.x0, 0.0), c.w, CARD_TOP, boxstyle="round,pad=0,rounding_size=0.03",
                                fc="white", ec=RULE, lw=0.5, zorder=1))
    for kind, d, xx, s, kw in c.ops:
        if kind == "text":
            text(xx, CARD_TOP - d, s, **kw)
        else:
            ax.plot([xx], [CARD_TOP - d + 0.024], marker="o", ms=3.4, mfc=INK if kw["filled"] else "white", mec=INK,
                    mew=0.6, ls="none", zorder=3)
# the gold link from the Yes/No card to the span it is about
xl = X((SPAN[0] + SPAN[1]) / 2)
line([xl, xl], [CARD_TOP, Y(D_ROW["0f"] + 0.03)], color=style.GOLD, lw=1.0, z=1)

fsave.save(fig, NAME, W, H)
print(vn.write_log(NAME))
