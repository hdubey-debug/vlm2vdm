#!/usr/bin/env python3
"""Fig. 1 (page 1 teaser): (a) one clip at four frame budgets, with two mini-panels on confidence without evidence;
(b) log loss in-domain vs. out-of-domain for the five variants, per decision structure.

  /usr/bin/python3 -B paper/figures/fig1_teaser.py
  -> paper/latex/fig/fig1_teaser.pdf (6.875 in wide), previews in paper/preview_pdf/figures/,
     inputs log paper/figures/logs/fig1_teaser_inputs.txt

In-domain rule (spec): the in-domain dataset of each structure is its NExT-QA test set, for Score/Count the NExT-QA
counts test set, pooled over the 10 training views: pub.choice.nextqa.<v>.grid.log_loss,
pub.yesno.nextqa.<v>.grid.log_loss, pub.score.nextqa_counts.<v>.grid.log_loss. Out-of-domain: the 500-clip benchmark
pooled over the four trained rungs 0f-16f, bench.<s>.<v>.pool016.log_loss. <v> = direct, temp1, headA, headD, kllora
(Direct, 1-Temp, View-Head, State-Head, KL-LoRA).
KL-LoRA note: KL-LoRA's in-domain value is its Block-B number on the same NExT-QA test rows as the other four (it is
trained on its own split and selects its checkpoint on a separate panel), so the five in-domain points share one test
set. The constant guess (oracle) is the test rows' own label shares: pub.<s>.<d>.const.grid.log_loss in-domain,
bench.<s>.const.pool016.log_loss on the benchmark; it is a reference, not a method.
Whiskers: 95 % CIs exactly where the entry displays one (vn.ci95): the benchmark values have them, the in-domain pooled
values carry none, so the in-domain points have no whiskers.
Best (the text row under (b)): the rule of Table 4 (paper/verify/make_tables.py guide_cell), re-implemented in best()
and asserted to give the main session's list: lowest display value of the five; equal display values are a tie; a
variant joins the best when a stored paired-difference CI against the best includes 0 (none is stored for any of the six
cells); when the best is not below the constant guess the row says "none". The row is text only: no point is marked.
(a) Frames: the evaluation's 16-frame cache of c351 (the frames the model saw) with their t_rel_s; rows 16f / 8f / 4f
use the cache positions of the evaluation's views table (all 16; 0, 2, ..., 14; 0, 4, 8, 12); 0f has none. Stills are
centred on their t_rel_s at 300 dpi of their printed size, no tone curve, all cropped to the same rows by
thumbs.crop_rows over the 16 stills (main-session rule, no source logo; logged). Clip length: the span of a global item
of c351 (the whole clip).
(i) pub.yesno.nextqa.direct.f{16,8,4,0}.{mean_conf,accuracy}; the four end values are printed from the displays. The
rungs are rows in the strip's order (16f at the top), not an x axis, so the 0f-left rule for rung axes does not apply.
(ii) bench.choice.direct.f0.conf_ge_090.n_rows of bench.items.choice; the bar splits at the value of
bench.choice.direct.f0.conf_ge_090.accuracy and prints its display; the dashed mark is the 0.90 threshold that defines
those rows (a design value, logged). No count or share of wrong answers is printed (no id carries one).
"""
import json
import math
import os
import re
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from vdmfig import style, thumbs, vn  # noqa: E402
from vdmfig import save as fsave  # noqa: E402

style.setup()
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

NAME = "fig1_teaser"
W = style.TEXT_W
INK, MUTED, RULE = style.INK, style.MUTED, style.RULE
FS, FSS = style.FS, style.FS_SMALL
V = style.ENTITIES                                  # direct, temp1, headA, headD, kllora
CLIP = "c351"

# ------------------------------------------------------------------------------------------------------- (a) sources
with open(vn.source("film15_eval/frames/n16/film15/%s.json" % CLIP, "t_rel_s of the 16-frame cache")) as f:
    T16 = [float(t) for t in json.load(f)["t_rel_s"]]
FRAMES16 = np.load(vn.source("film15_eval/frames/n16/film15/%s.npy" % CLIP, "the 16 frames the model saw (stills)"))
assert FRAMES16.shape[0] == len(T16) == 16
CROP = vn.design("stills.%s.crop_rows" % CLIP, thumbs.crop_rows(FRAMES16),
                 "main-session crop rule 2026-12-08 (no source logo): vdmfig.thumbs.crop_rows over the 16 stills")
STILLS = FRAMES16[:, CROP[0]:CROP[1]]
POS = {"16f": vn.design("rungs.16f.positions", tuple(range(16)), "film15_eval/views_bench.py VIEWS (full_d, n16)"),
       "8f": vn.design("rungs.8f.positions", tuple(range(0, 16, 2)), "film15_eval/views_bench.py VIEWS (full_m, n16)"),
       "4f": vn.design("rungs.4f.positions", (0, 4, 8, 12), "film15_eval/views_bench.py VIEWS (full_s, n16)"),
       "0f": ()}
STRIP_RUNGS = ("16f", "8f", "4f", "0f")
with open(vn.source("benchmark/release/film15/data/items.jsonl", "item c351-S01: scope and evidence span (the clip "
                    "length)")) as f:
    GLOBAL = [json.loads(line) for line in f if '"c351-S01"' in line]
assert len(GLOBAL) == 1 and GLOBAL[0]["item_id"] == "c351-S01" and GLOBAL[0]["scope"] == "global"
assert float(GLOBAL[0]["evidence_span"][0]) == 0.0
CLIP_END = float(GLOBAL[0]["evidence_span"][1])
assert max(T16) < CLIP_END

# ------------------------------------------------------------------------------------------- (i) and (ii) values
I_RUNGS = (("16f", "f16"), ("8f", "f8"), ("4f", "f4"), ("0f", "f0"))
CONF = dict((r, vn.value("pub.yesno.nextqa.direct.%s.mean_conf" % k)) for r, k in I_RUNGS)
ACC = dict((r, vn.value("pub.yesno.nextqa.direct.%s.accuracy" % k)) for r, k in I_RUNGS)
assert all(CONF[r] > ACC[r] for r, _ in I_RUNGS)     # the hollow marker is right of the filled one in every row
P090 = "bench.choice.direct.f0.conf_ge_090."
N_HIGH = vn.get(P090 + "n_rows")
ACC_HIGH = vn.get(P090 + "accuracy")
assert ACC_HIGH["n"] == N_HIGH["value"] and ACC_HIGH["k"] / float(ACC_HIGH["n"]) == ACC_HIGH["value"]
THRESH = vn.design("bench.choice.direct.f0.conf_ge_090.threshold", 0.90,
                   "the definition of the bench.choice.direct.f0.conf_ge_090.* rows (paper_term: rows with "
                   "confidence >= 0.9; Sec. 1: stated probability >= 0.90)")

# ------------------------------------------------------------------------------------------------------- (b) values
STRUCT = (("choice", "Choice", "nextqa"), ("yesno", "Yes/No", "nextqa"), ("score", "Score/Count", "nextqa_counts"))


def ll_id(s, d, dom, v):
    return "pub.%s.%s.%s.grid.log_loss" % (s, d, v) if dom == "id" else "bench.%s.%s.pool016.log_loss" % (s, v)


LL, CI = {}, {}
for s, _, d in STRUCT:
    for dom in ("id", "ood"):
        for v in V + ("const",):
            LL[s, dom, v] = vn.value(ll_id(s, d, dom, v))
            CI[s, dom, v] = vn.ci95(ll_id(s, d, dom, v))
assert all(CI[s, "id", v] is None for s, _, _ in STRUCT for v in V)     # the in-domain points have no whiskers


def num(id_):
    """make_tables Book.num: the number of an id's display (its first token), the value the Table 4 rule compares."""
    e = vn.get(id_)
    if isinstance(e["value"], str):
        return None
    return float(re.sub(r"[^0-9.+-]", "", e["display"].split(" ")[0]))


def stored_diff(s, d, dom, a, b):
    """make_tables paired_diff: the stored paired log-loss difference of a and b (either order) with a CI, else None."""
    pairs = ((a, b), (b, a))
    if dom == "id":
        cands = ["pub.%s.%s.diff_%s_%s.grid.log_loss" % (s, d, x, y) for x, y in pairs]
        cands += ["pub.%s.%s.diff_%s_minus_%s.grid.log_loss" % (s, d, x, y) for x, y in pairs]
    else:
        cands = ["bench.%s.%s_minus_%s.pool016.log_loss" % (s, x, y) for x, y in pairs]
        cands += ["bench.%s.diff_%s_minus_%s.pool016.log_loss" % (s, x, y) for x, y in pairs]
    for i in cands:
        try:
            e = vn.get(i)
        except (KeyError, ValueError):          # not stored: the rule moves on, as make_tables does
            continue
        if e.get("ci95"):
            return e
    return None


def best(s, d, dom):
    """(variants named best, True when none beats the constant guess): make_tables guide_cell's rule."""
    n = dict((v, num(ll_id(s, d, dom, v))) for v in V)
    lo = min(n.values())
    top = [v for v in V if n[v] == lo]
    rest = [v for v in V if v not in top]
    extra = []
    if rest:
        lo2 = min(n[v] for v in rest)
        runner = [v for v in rest if n[v] == lo2]
        if any(stored_diff(s, d, dom, a, b) is not None for a in top for b in runner):
            for v in rest:
                hits = [stored_diff(s, d, dom, a, v) for a in top]
                if any(e is not None and e["ci95"][0] <= 0 <= e["ci95"][1] for e in hits):
                    extra.append(v)
    return top + extra, lo >= num(ll_id(s, d, dom, "const"))


BEST = dict(((s, dom), best(s, d, dom)) for s, _, d in STRUCT for dom in ("id", "ood"))
EXPECTED = {("yesno", "id"): (["kllora"], False), ("yesno", "ood"): (["temp1"], False),
            ("choice", "id"): (["kllora"], False), ("choice", "ood"): (["headA", "headD", "kllora"], False),
            ("score", "id"): (["kllora"], False), ("score", "ood"): (["temp1"], True)}   # main session, 2026-12-08
assert BEST == EXPECTED, "the Table 4 rule disagrees with the main session's list: stop and report\n%r" % (BEST,)


def best_text(s, dom):
    names, none = BEST[s, dom]
    if none:
        return "none"
    return style.LABEL[names[0]] if len(names) == 1 else "%d-way tie" % len(names)


# ------------------------------------------------------------------------------------------------------- canvas
fig = plt.figure(figsize=(W, 2.0))             # provisional height: set from the layout below
REND = fig.canvas.get_renderer()


def width_in(s, size=FS, weight="normal"):
    t = fig.text(0, 0, s, fontsize=size, fontweight=weight)
    w = t.get_window_extent(REND).width / fig.dpi
    t.remove()
    return w


def fmt(t):
    """Tick label: '0' for zero, otherwise the shortest decimal form, with a true minus sign."""
    s = "0" if abs(t) < 1e-12 else ("%.2f" % t).rstrip("0").rstrip(".")
    return s.replace("-", "−")


# ------------------------------------------------------------------------------- layout (inches; depths from the top)
A_W = 3.74                                      # (a) block: x in [0, A_W]
BX = 3.90                                       # (b) block: x in [BX, W]
D_HEAD = 0.12                                   # panel headers (baseline)
# (a) strip
LAB_X = 0.20                                    # right edge of the row labels
GAP_T = 0.012                                   # least gap between two stills of the 16f row
MIN_DT = min(b - a for a, b in zip(T16, T16[1:]))
# still width TW: the 16f stills, centred on their times, fill the axis [AX0, AX1] with gaps >= GAP_T, where
# AX0 = LAB_X + 0.03 + TW / 2 and AX1 = A_W - TW / 2 (solved for TW)
SPAN_IN = A_W - LAB_X - 0.03
TW = (MIN_DT * SPAN_IN / CLIP_END - GAP_T) / (1.0 + MIN_DT / CLIP_END)
TH = TW * STILLS.shape[1] / STILLS.shape[2]
AX0, AX1 = LAB_X + 0.03 + TW / 2, A_W - TW / 2
D_ROW0 = 0.18                                   # top of the 16f stills
ROW_PITCH = TH + 0.03
D_ROW = dict((r, D_ROW0 + i * ROW_PITCH) for i, r in enumerate(STRIP_RUNGS))    # top of each row
D_AXIS = D_ROW["0f"] + TH + 0.045
# (i) and (ii)
D_SUB = D_AXIS + 0.26                           # their titles (baseline)
D_KEY = D_SUB + 0.125                           # (i) key / (ii) text line (baseline)
I_PITCH = 0.105
D_IROW = dict((r, D_KEY + 0.075 + i * I_PITCH) for i, (r, _) in enumerate(I_RUNGS))   # (i) row centres
D_IAXIS = D_IROW["0f"] + 0.07
I_X1 = 1.72                                     # (i) block right edge; (ii) starts at II_X0
XI0, XI1, VLO, VHI = 0.34, 1.68, 0.55, 0.95     # (i) value axis
II_X0, II_X1 = 1.97, A_W
D_BAR = D_KEY + 0.075                           # top of the (ii) bar
BAR_H = 0.15
# (b)
PANEL_M = 0.15                                  # room left of each plot (tick labels)
PANEL_GAP = 0.07
RIGHT_M = 0.045                                 # room right of the last plot (its x tick label)
PLOT_W = (W - RIGHT_M - BX - 3 * PANEL_M - 2 * PANEL_GAP) / 3.0
XLIM = (-0.36, 1.30)                            # data x: NExT-QA at 0, 500-clip at 1
DODGE = dict(zip(V, (-0.22, -0.11, 0.0, 0.11, 0.22)))
MS_B = 3.4                                      # marker size (pt) in (b) and its legend
D_LEG = (0.255, 0.37)                           # legend rows (baseline)
D_PTITLE = 0.50
D_PTOP, D_PBOT = 0.555, 1.31
XT_LEN, XT_PAD = 2.5, 1.5                      # x tick length and label pad (pt) of the (b) plots
D_BEST = D_PBOT + 0.245                         # the "best" row (baseline), below the x tick labels
D_FOOT = D_BEST + 0.125
H = math.ceil((max(D_FOOT, D_IAXIS + 0.12, D_BAR + BAR_H + 0.12) + 0.03) * 100.0) / 100.0
fig.set_size_inches(W, H)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_axis_off()
ax.set_xlim(0, W)
ax.set_ylim(0, H)


def Y(d):
    return H - d


def text(x, y, s, size=FS, weight="normal", color=INK, ha="left", va="baseline", **kw):
    return ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, **kw)


def line(xs, ys, color=INK, lw=0.5, ls="-", z=2):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")


def header(x, letter, title):
    text(x, Y(D_HEAD), letter, size=style.FS_PANEL, weight="semibold")
    text(x + 0.25, Y(D_HEAD), title)


# ------------------------------------------------------------------------------------------------- (a) the strip
def X(t):
    return AX0 + (AX1 - AX0) * t / CLIP_END


assert min(X(b) - X(a) for a, b in zip(T16, T16[1:])) - TW >= GAP_T - 1e-9      # no two stills touch
header(0.0, "(a)", "One clip (%s) at four frame budgets" % CLIP)
for r in STRIP_RUNGS:
    top = Y(D_ROW[r])
    mid = top - TH / 2
    text(LAB_X, mid, r, ha="right", va="center")
    if not POS[r]:
        ax.add_patch(Rectangle((X(0.0), top - TH), X(CLIP_END) - X(0.0), TH, fc=style.FILL, ec=RULE, lw=0.5,
                               zorder=1))
        text((X(0.0) + X(CLIP_END)) / 2, mid, "no frames: question text only", size=FSS, color=MUTED, ha="center",
             va="center")
        continue
    line([X(0.0), X(CLIP_END)], [mid, mid], color=RULE, lw=0.4, z=1)
    for p in POS[r]:
        thumbs.thumbnail(ax, STILLS[p], (X(T16[p]) - TW / 2, X(T16[p]) + TW / 2, top - TH, top), zorder=2)
line([X(0.0), X(CLIP_END)], [Y(D_AXIS)] * 2)
for t in range(0, int(round(CLIP_END)) + 1):
    line([X(t)] * 2, [Y(D_AXIS), Y(D_AXIS + (0.035 if t % 5 == 0 else 0.02))])
for t in range(0, int(round(CLIP_END)) + 1, 5):
    text(X(t), Y(D_AXIS + 0.11), "%d s" % t if t == int(round(CLIP_END)) else "%d" % t, size=FSS, ha="center")

# ----------------------------------------------------------------------------- (i) NExT-QA Yes/No, direct readout
def XI(v):
    return XI0 + (XI1 - XI0) * (v - VLO) / (VHI - VLO)


MK = dict(marker="o", ms=3.6, mew=0.8, mec=INK, ls="none", zorder=3)
text(0.0, Y(D_SUB), "(i)", weight="semibold")
text(0.17, Y(D_SUB), "NExT-QA Yes/No, direct readout")
kx = 0.17
ax.plot([kx + 0.03], [Y(D_KEY) + 0.022], mfc=INK, **MK)
text(kx + 0.08, Y(D_KEY), "accuracy", size=FSS)
kx += 0.08 + width_in("accuracy", FSS) + 0.14
ax.plot([kx + 0.03], [Y(D_KEY) + 0.022], mfc="white", **MK)
text(kx + 0.08, Y(D_KEY), "mean confidence", size=FSS)
for r, k in I_RUNGS:
    y = Y(D_IROW[r])
    text(LAB_X, y, r, size=FSS, ha="right", va="center")
    line([XI(ACC[r]), XI(CONF[r])], [y, y], color=RULE, lw=0.75, z=2)
    ax.plot([XI(ACC[r])], [y], mfc=INK, **MK)
    ax.plot([XI(CONF[r])], [y], mfc="white", **MK)
    if r in ("16f", "0f"):
        text(XI(ACC[r]) - 0.05, y, vn.display("pub.yesno.nextqa.direct.%s.accuracy" % k), size=FSS, ha="right",
             va="center")
        text(XI(CONF[r]) + 0.05, y, vn.display("pub.yesno.nextqa.direct.%s.mean_conf" % k), size=FSS, va="center")
line([XI0, XI1], [Y(D_IAXIS)] * 2)
for t in (0.6, 0.7, 0.8, 0.9):
    line([XI(t)] * 2, [Y(D_IAXIS), Y(D_IAXIS + 0.03)])
    text(XI(t), Y(D_IAXIS + 0.115), fmt(t), size=FSS, ha="center")

# ----------------------------------------------------------------------------------- (ii) 500-clip Choice at 0f
text(II_X0, Y(D_SUB), "(ii)", weight="semibold")
text(II_X0 + 0.2, Y(D_SUB), "500-clip Choice at 0f")
text(II_X0, Y(D_KEY), "%s of %s answers stated ≥ %.2f" % (N_HIGH["display"], vn.display("bench.items.choice"),
                                                           THRESH), size=FSS)
B0, B1 = II_X0, II_X1 - 0.02


def XB(share):
    return B0 + (B1 - B0) * share


acc_h = ACC_HIGH["value"]
ax.add_patch(Rectangle((XB(0.0), Y(D_BAR + BAR_H)), XB(acc_h) - XB(0.0), BAR_H, fc=INK, ec=INK, lw=0.6, zorder=2))
ax.add_patch(Rectangle((XB(acc_h), Y(D_BAR + BAR_H)), XB(1.0) - XB(acc_h), BAR_H, fc="white", ec=INK, lw=0.6,
                       zorder=2))
ymid = Y(D_BAR + BAR_H / 2)
text((XB(0.0) + XB(acc_h)) / 2, ymid, "right", size=FSS, color="white", ha="center", va="center", zorder=3)
text((XB(acc_h) + XB(THRESH)) / 2, ymid, "wrong", size=FSS, ha="center", va="center", zorder=3)
line([XB(THRESH)] * 2, [Y(D_BAR - 0.035), Y(D_BAR + BAR_H + 0.035)], lw=0.75, ls=(0, (2.5, 1.5)), z=4)
text((XB(0.0) + XB(acc_h)) / 2, Y(D_BAR + BAR_H + 0.11), ACC_HIGH["display"], size=FSS, ha="center")
text(XB(1.0), Y(D_BAR + BAR_H + 0.11), "≥ %.2f if calibrated" % THRESH, size=FSS, ha="right")

# ------------------------------------------------------------------------------------------------------- (b)
header(BX, "(b)", "In-domain vs. out-of-domain log loss")
text(W - 0.01, Y(D_HEAD), "lower is better", size=FSS, color=MUTED, ha="right")
# legend: the five variants and the constant guess, read down the columns (the two post-hoc heads share a column; with
# the task-9 head names a 4 + 2 row layout runs past the right edge); a column starts after the widest entry before it
# that has a successor in its row
LEG = (("direct", "headA", "kllora"), ("temp1", "headD", "const"))
LEG_NAME = dict(style.LABEL, const=style.CONST_LABEL)
LEG_X = [BX + 0.02]
for j in range(len(LEG[0]) - 1):
    w = max(width_in(LEG_NAME[row[j]], FSS) for row in LEG if j + 1 < len(row))
    LEG_X.append(LEG_X[-1] + 0.25 + w + 0.14)
for row, d in zip(LEG, D_LEG):
    for j, v in enumerate(row):
        x0 = LEG_X[j]
        y = Y(d) + 0.022
        if v == "const":
            ax.plot([x0, x0 + 0.2], [y, y], zorder=3, **style.CONST_STYLE)
            text(x0 + 0.25, Y(d), style.CONST_LABEL, size=FSS)
        else:
            kw = style.series_style(v)
            kw.update(markersize=MS_B, markeredgewidth=0.8)
            ax.plot([x0, x0 + 0.2], [y, y], color=kw["color"], lw=0.8, zorder=3, solid_capstyle="butt")
            ax.plot([x0 + 0.1], [y], ls="none", zorder=4, **dict((k, kw[k]) for k in kw if k.startswith("marker")))
            text(x0 + 0.25, Y(d), style.LABEL[v], size=FSS)

YLIM = {"choice": (0.6, 1.75), "yesno": (0.35, 0.95), "score": (0.7, 2.45)}
YTICKS = {"choice": (0.8, 1.2, 1.6), "yesno": (0.4, 0.6, 0.8), "score": (1.0, 1.5, 2.0)}
PX = [BX + PANEL_M + i * (PANEL_M + PLOT_W + PANEL_GAP) for i in range(len(STRUCT))]     # left edges of the plots
for (s, sname, d), px in zip(STRUCT, PX):
    pax = fig.add_axes([px / W, Y(D_PBOT) / H, PLOT_W / W, (D_PBOT - D_PTOP) / H])
    pax.set_xlim(*XLIM)
    pax.set_ylim(*YLIM[s])
    pax.set_xticks([0, 1])
    pax.set_xticklabels(["NExT-QA", "500-clip"])
    pax.tick_params(axis="x", length=XT_LEN, pad=XT_PAD)
    pax.tick_params(axis="y", length=XT_LEN, pad=XT_PAD)
    pax.set_yticks(YTICKS[s])
    pax.set_yticklabels([fmt(t) for t in YTICKS[s]])
    lo, hi = YLIM[s]
    for dom, x in (("id", 0.0), ("ood", 1.0)):
        c = LL[s, dom, "const"]
        assert lo < c < hi
        pax.plot([x - 0.29, x + 0.29], [c, c], zorder=1, **style.CONST_STYLE)
    for v in V:
        col = style.COLOR[v]
        xs = [0.0 + DODGE[v], 1.0 + DODGE[v]]
        ys = [LL[s, "id", v], LL[s, "ood", v]]
        pax.plot(xs, ys, color=col, lw=0.8, zorder=2, solid_capstyle="butt", clip_on=False)
        ci = CI[s, "ood", v]
        if ci is not None:
            assert lo < ci[0] and ci[1] < hi
            pax.plot([xs[1]] * 2, ci, color=col, lw=0.6, zorder=2, solid_capstyle="butt", clip_on=False)
        kw = style.series_style(v)
        kw.update(markersize=MS_B, markeredgewidth=0.8)
        kw.pop("linestyle")
        kw.pop("label")
        kw.pop("linewidth")
        pax.plot(xs, ys, ls="none", zorder=4 if v == "direct" else 3, clip_on=False, **kw)
    text(px + PLOT_W / 2, Y(D_PTITLE), sname, size=FSS, weight="semibold", ha="center")

# the "best" row (Table 4's rule, text only; this block is the whole of it)
for (s, _, _), px in zip(STRUCT, PX):
    for dom, x in (("id", 0.0), ("ood", 1.0)):
        text(px + PLOT_W * (x - XLIM[0]) / (XLIM[1] - XLIM[0]), Y(D_BEST), best_text(s, dom), size=FSS, ha="center")
x_first = PX[0] + PLOT_W * (0.0 - XLIM[0]) / (XLIM[1] - XLIM[0]) - width_in(best_text(STRUCT[0][0], "id"), FSS) / 2
text(x_first - 0.05, Y(D_BEST), "best", size=FSS, color=MUTED, ha="right")
text(W - RIGHT_M, Y(D_FOOT), "none: no method beats the constant guess", size=FSS, color=MUTED, ha="right")

fsave.save(fig, NAME, W, H)
print(vn.write_log(NAME))
