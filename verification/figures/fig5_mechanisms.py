#!/usr/bin/env python3
"""Fig. 5 (Sec. 5): mechanisms by frame rung on the 500-clip benchmark, and NExT-QA's 4-frame hit/miss windows.

  /usr/bin/python3 -B paper/figures/fig5_mechanisms.py
  -> paper/latex/fig/fig5_mechanisms.pdf (6.875 in wide), previews in paper/preview_pdf/figures/,
     inputs log paper/figures/logs/fig5_mechanisms_inputs.txt

Every plotted value is a VERIFIED_NUMBERS id (vn.value / vn.ci95), all of them listed in the inputs log:
  (a) bench.choice.<v>.f{0,4,8,16,30}.bias: signed bias = mean confidence minus accuracy, Choice, 1,507 items per rung.
  (b) bench.yesno.<v>.f*.yes_rate; the dashed balance line is bench.pairs.yesno / bench.items.yesno (957 twin pairs,
      one true and one false claim each, over 1,914 claims = 0.5, asserted). 1-Temp's yes-rate equals Direct's at
      every rung (a temperature never moves a yes/no probability across 0.5; asserted), so the figure says so.
  (c) top: bench.score.direct.f*.mean_expected with the dashed true mean bench.score.label_mean; bottom:
      bench.score.direct.f*.spearman; badge: bench.score.kllora.f*.n_pred0 over bench.items.score rows per rung
      ("at every rung" is printed only because every rung's id is 0).
  (d) pub.{yesno,choice}.nextqa.<v>.hitmiss4.{d_acc,d_conf} (hit minus miss, NExT-QA test, 4-frame windows) with
      95 % CI crosses where the entry displays a CI (vn.ci95), and the dashed y = x, named by a key (a short dashed
      sample) before its label "confidence tracks accuracy".
<v> = direct, temp1, headA, headD, kllora (Direct, 1-Temp, View-Head, State-Head, KL-LoRA). Rungs are categories, left
to right 0f 4f 8f 16f 30f; 30f, the density no variant was trained on, has a muted label behind a dotted separator.
Points in (a) and (b) are dodged sideways by up to 0.2 rung so that equal values stay visible; (d) is not dodged.
"""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from vdmfig import style, vn  # noqa: E402
from vdmfig import save as fsave  # noqa: E402

style.setup()
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

NAME = "fig5_mechanisms"
W, H = style.TEXT_W, 2.0
INK, MUTED, RULE = style.INK, style.MUTED, style.RULE
FS, FSS = style.FS, style.FS_SMALL
V = style.ENTITIES                                  # direct, temp1, headA, headD, kllora
RUNG_IDS = ("f0", "f4", "f8", "f16", "f30")
RUNG_LABELS = ("0f", "4f", "8f", "16f", "30f")
XR = np.arange(len(RUNG_IDS), dtype=float)
DODGE = dict(zip(V, (-0.2, -0.1, 0.0, 0.1, 0.2)))
REF = dict(color=MUTED, lw=0.6, ls=(0, (3.0, 2.0)), zorder=1)      # dashed reference lines (not the constant guess)
HALO = dict(boxstyle="square,pad=0.12", fc="white", ec="none")     # white box: the 30f separator stops at a label


bias = dict((v, [vn.value("bench.choice.%s.%s.bias" % (v, r)) for r in RUNG_IDS]) for v in V)
yes = dict((v, [vn.value("bench.yesno.%s.%s.yes_rate" % (v, r)) for r in RUNG_IDS]) for v in V)
assert yes["temp1"] == yes["direct"]
balance = float(vn.value("bench.pairs.yesno")) / vn.value("bench.items.yesno")
assert balance == 0.5
mean_exp = [vn.value("bench.score.direct.%s.mean_expected" % r) for r in RUNG_IDS]
spear = [vn.value("bench.score.direct.%s.spearman" % r) for r in RUNG_IDS]
true_mean = vn.value("bench.score.label_mean")
n_pred0 = [vn.value("bench.score.kllora.%s.n_pred0" % r) for r in RUNG_IDS]
assert all(n == 0 for n in n_pred0)                 # "at every rung" below depends on this
win = {}
for s in ("yesno", "choice"):
    for v in V:
        base = "pub.%s.nextqa.%s.hitmiss4." % (s, v)
        win[s, v] = (vn.value(base + "d_acc"), vn.value(base + "d_conf"), vn.ci95(base + "d_acc"),
                     vn.ci95(base + "d_conf"))

# ------------------------------------------------------------------------------------------------------- canvas
fig = plt.figure(figsize=(W, H))


def axes_in(x0, y0, w, h):
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])


def ftext(x, y, s, size=FS, weight="normal", color=INK, ha="left", va="baseline", **kw):
    return fig.text(x / W, y / H, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, **kw)


def rung_axis(ax, labels=True):
    ax.set_xlim(-0.45, 4.45)
    ax.set_xticks(XR)
    ax.set_xticklabels(RUNG_LABELS if labels else [])
    if labels:
        ax.get_xticklabels()[-1].set_color(MUTED)
    ax.axvline(3.5, color=RULE, lw=0.35, ls=(0, (1.5, 1.5)), zorder=0)


def plot_rungs(ax, vals):
    for v in V:
        ax.plot(XR + DODGE[v], vals[v], clip_on=False, **style.series_style(v))


def fmt(t):
    """Tick label: '0' for zero, otherwise the shortest decimal form, with a true minus sign."""
    s = "0" if abs(t) < 1e-12 else ("%.2f" % t).rstrip("0").rstrip(".")
    return s.replace("-", "−")


# ------------------------------------------------------------------------------------------- panel geometry (in)
PLOT_W = (1.13, 1.38, 1.15, 1.22)                # plot widths of (a)-(d)
MARGIN = (0.42, 0.45, 0.48, 0.55)                # room left of each plot: tick labels and the y label
LEFT = []
x = 0.0
for m, w in zip(MARGIN, PLOT_W):
    LEFT.append(x + m)
    x += m + w
TOP, BOT = 1.53, 0.40                            # plot area top and bottom
SUB_H = 0.505                                    # a stacked sub-panel; the gap between the two is TOP-BOT-2*SUB_H
TITLE_Y = 1.67
for i, (letter, title) in enumerate((("(a)", "Choice: signed bias"), ("(b)", "Yes/No: yes-rate"),
                                     ("(c)", "Score/Count, Direct"), ("(d)", "NExT-QA, 4-frame windows"))):
    x0 = LEFT[i] - MARGIN[i] + 0.02
    ftext(x0, TITLE_Y, letter, size=style.FS_PANEL, weight="semibold")
    ftext(x0 + 0.25, TITLE_Y, title)

# (a) Choice signed bias
ax = axes_in(LEFT[0], BOT, PLOT_W[0], TOP - BOT)
rung_axis(ax)
ax.axhline(0.0, color=RULE, lw=0.5, zorder=0)
plot_rungs(ax, bias)
ax.set_ylim(-0.13, 0.39)
ax.set_yticks([-0.1, 0.0, 0.1, 0.2, 0.3])
ax.set_yticklabels([fmt(t) for t in ax.get_yticks()])
ax.set_ylabel("confidence − accuracy", fontsize=FSS, labelpad=2)
ax.text(4.4, 0.37, "overconfident", fontsize=FSS, color=MUTED, ha="right", va="top", bbox=HALO)
ax.text(-0.3, -0.115, "underconfident", fontsize=FSS, color=MUTED, ha="left", va="bottom")

# (b) Yes/No yes-rate
ax = axes_in(LEFT[1], BOT, PLOT_W[1], TOP - BOT)
rung_axis(ax)
ax.axhline(balance, **REF)
plot_rungs(ax, yes)
ax.set_ylim(0.25, 0.92)
ax.set_yticks([0.3, 0.5, 0.7, 0.9])
ax.set_yticklabels(["%d" % round(100 * t) for t in ax.get_yticks()])
ax.set_ylabel("answered yes (%)", fontsize=FSS, labelpad=2)
ax.text(4.4, balance - 0.02, "balanced: half the\nclaims are true", fontsize=FSS, color=MUTED, ha="right", va="top",
        linespacing=1.1, bbox=HALO)
ax.text(-0.3, 0.27, "1-Temp = Direct", fontsize=FSS, color=MUTED, ha="left", va="bottom")

# (c) Score/Count, direct readout: mean expected count (top), Spearman (bottom); badge below
axt = axes_in(LEFT[2], TOP - SUB_H, PLOT_W[2], SUB_H)
rung_axis(axt, labels=False)
axt.axhline(true_mean, **REF)
axt.plot(XR, mean_exp, clip_on=False, **style.series_style("direct"))
axt.set_ylim(0.95, 2.05)
axt.set_yticks([1.0, 1.5, 2.0])
axt.set_yticklabels([fmt(t) for t in axt.get_yticks()])
axt.text(4.4, true_mean - 0.05, "true mean %s" % vn.display("bench.score.label_mean"), fontsize=FSS, color=MUTED,
         ha="right", va="top", bbox=HALO, zorder=2.4)    # under the spines (2.5): the box would cut the bottom spine
axt.set_ylabel("mean\nexpected count", fontsize=FSS, linespacing=1.0, labelpad=2)
axb = axes_in(LEFT[2], BOT, PLOT_W[2], SUB_H)
rung_axis(axb)
axb.plot(XR, spear, clip_on=False, **style.series_style("direct"))
axb.set_ylim(0.0, 0.85)
axb.set_yticks([0.0, 0.4, 0.8])
axb.set_yticklabels([fmt(t) for t in axb.get_yticks()])
axb.set_ylabel("Spearman", fontsize=FSS, labelpad=2)
badge = "KL-LoRA top-1 count 0: %s/%s at every rung" % (vn.display("bench.score.kllora.f0.n_pred0"),
                                                       vn.display("bench.items.score"))
ftext(LEFT[2] + PLOT_W[2] / 2, 0.075, badge, size=FSS, ha="center",
      bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.2", fc="white", ec=style.COLOR["kllora"], lw=0.6))

# (d) NExT-QA hit/miss windows: Yes/No (top), Choice (bottom)
for j, (s, name) in enumerate((("yesno", "Yes/No"), ("choice", "Choice"))):
    ax = axes_in(LEFT[3], TOP - SUB_H if j == 0 else BOT, PLOT_W[3], SUB_H)
    ax.set_xlim(-0.03, 0.21)
    ax.set_ylim(-0.045, 0.075)
    ax.set_xticks([0.0, 0.1, 0.2])
    ax.set_yticks([-0.04, 0.0, 0.04])
    ax.set_xticklabels([fmt(t) for t in ax.get_xticks()] if j == 1 else [])
    ax.set_yticklabels([fmt(t) for t in ax.get_yticks()])
    ax.axhline(0.0, color=RULE, lw=0.35, zorder=0)
    ax.axvline(0.0, color=RULE, lw=0.35, zorder=0)
    ax.plot([-0.03, 0.075], [-0.03, 0.075], **REF)        # y = x, up to the top of the panel
    for v in V:
        x, y, xci, yci = win[s, v]
        c = style.COLOR[v]
        if xci is not None:
            ax.plot(xci, [y, y], color=c, lw=0.6, zorder=2, solid_capstyle="butt")
        if yci is not None:
            ax.plot([x, x], yci, color=c, lw=0.6, zorder=2, solid_capstyle="butt")
        kw = style.series_style(v)
        kw.pop("linestyle")
        ax.plot([x], [y], ls="none", zorder=4 if v == "direct" else 3, **kw)
    ax.text(-0.027, 0.07, name, fontsize=FSS, weight="semibold", ha="left", va="top")
    if j == 0:
        ax.text(0.205, 0.072, "confidence\ntracks accuracy", fontsize=FSS, color=MUTED, ha="right", va="top",
                linespacing=1.1)
        # a key: a short sample of the dashed y = x line before "confidence" names the line, not the region (the word
        # "dashed:" does not fit here: on line 1 it crosses the y = x line, on a line of its own the text meets a CI)
        probe = ax.text(0.205, 0.072, "confidence", fontsize=FSS, ha="right", va="top")
        bb = probe.get_window_extent(fig.canvas.get_renderer())
        probe.remove()
        key_x1 = bb.x0 - 0.035 * fig.dpi                    # 0.035 in before the word
        key_x0 = key_x1 - 8.0 / 72.0 * fig.dpi              # 8 pt long: three dashes of the REF pattern
        key_y = (bb.y0 + bb.y1) / 2.0
        (kx0, ky), (kx1, _) = ax.transData.inverted().transform([(key_x0, key_y), (key_x1, key_y)])
        ax.plot([kx0, kx1], [ky, ky], **REF)
    else:
        ax.set_xlabel("Δ accuracy (hit − miss)", fontsize=FSS, labelpad=1.5)
ftext(LEFT[3] - 0.40, (TOP + BOT) / 2, "Δ confidence (hit − miss)", size=FSS, rotation=90, ha="center", va="center")

# shared legend, once, at the top; the dotted separator explained next to it
handles = [Line2D([], [], **style.series_style(v)) for v in V]
fig.legend(handles, [h.get_label() for h in handles], loc="upper left", bbox_to_anchor=(0.04 / W, 1.0), ncol=5,
           fontsize=FSS, handlelength=2.0, columnspacing=1.4, borderaxespad=0.0, frameon=False)
ax0 = fig.add_axes([0, 0, 1, 1], zorder=-1)
ax0.set_axis_off()
ax0.set_xlim(0, W)
ax0.set_ylim(0, H)
ax0.plot([W - 1.02] * 2, [H - 0.155, H - 0.045], color=RULE, lw=0.35, ls=(0, (1.5, 1.5)))
ftext(W - 0.96, H - 0.13, "30f: unseen density", size=FSS, color=MUTED)

fsave.save(fig, NAME, W, H)
print(vn.write_log(NAME))
