#!/usr/bin/env python3
"""Fig. S8 (supplement): Score/Count predictions against the true counts on the 500-clip benchmark (Check C7).

  /usr/bin/python3 -B paper/figures/figS8_score_counts.py
  -> paper/latex/fig/suppl/figS8_score_counts.pdf (6.875 in wide), previews in paper/preview_pdf/figures/,
     inputs log paper/figures/logs/figS8_score_counts_inputs.txt

DEVIATION FROM THE SPEC (stated, not hidden): the spec asks for the predicted count distribution 0-4 (most probable
level) per rung and variant. Neither VERIFIED_NUMBERS nor figdata holds that distribution; per rung and variant they
hold only n_pred0 (items whose most probable level is 0) and mean_expected (mean expected count), plus mean_argmax
for Direct and KL-LoRA. Computing the distribution from the stored predictions would print numbers that no verified
id carries, so this figure shows the two quantities that exist, which carry the same two findings (no zero predicted
by KL-LoRA, predictions drifting above the true counts):
  (a) the true counts: bench.score.label{0..4}.share (shares of bench.items.score items)
  (b) items whose most probable level is 0: bench.score.<v>.<r>.n_pred0, against bench.score.label0.n_items (dashed)
  (c) mean expected count: bench.score.<v>.<r>.mean_expected, against bench.score.label_mean (dashed)
<v> = direct, temp1, headA, headD, kllora, mheadD (Matched State-Head: hollow, dashed); <r> = f0 ... f30.
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import vdmfig_suppl as su  # noqa: E402
from vdmfig import style, vn  # noqa: E402

plt = su.setup()
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

NAME = "figS8_score_counts"
W, H = style.TEXT_W, 2.10
INK, MUTED, RULE, FS, FSS = su.INK, su.MUTED, su.RULE, su.FS, su.FSS
XR = np.arange(len(su.RUNG_IDS), dtype=float)
LEVELS = range(5)

shares = [100.0 * vn.value("bench.score.label%d.share" % k) for k in LEVELS]
n_items = vn.display("bench.items.score")
zeros = vn.value("bench.score.label0.n_items")
true_mean = vn.value("bench.score.label_mean")
pred0 = dict((v, [vn.value("bench.score.%s.%s.n_pred0" % (v, r)) for r in su.RUNG_IDS]) for v in su.VARIANTS)
mexp = dict((v, [vn.value("bench.score.%s.%s.mean_expected" % (v, r)) for r in su.RUNG_IDS]) for v in su.VARIANTS)
assert all(n == 0 for n in pred0["kllora"])           # "never predicts 0" below depends on this

cv = su.Canvas(plt, W, H)
fig = cv.fig
BOT, TOP = 0.32, 1.58
GEOM = ((0.50, 1.25), (2.38, 1.95), (4.88, 1.92))       # (left, width) of (a), (b), (c)
TITLES = (("a", "true counts"), ("b", "items predicted 0"), ("c", "mean expected count"))
for (letter, title), (x0, _) in zip(TITLES, GEOM):
    cv.panel(x0 - 0.44, TOP + 0.14, letter, title)

# (a) true count distribution
a = cv.axes_in(GEOM[0][0], BOT, GEOM[0][1], TOP - BOT)
a.bar(list(LEVELS), shares, width=0.62, color="white", edgecolor=INK, linewidth=0.75, zorder=2)
a.set_xticks(list(LEVELS))
a.set_xticklabels(["0", "1", "2", "3", "4"])
a.set_xlim(-0.6, 4.6)
a.set_xlabel("count", fontsize=FSS, labelpad=2)
a.set_ylabel("share of %s items (%%)" % n_items, fontsize=FSS, labelpad=3)
a.set_ylim(0, 45)
a.set_yticks([0, 10, 20, 30, 40])
a.text(0.0, shares[0] + 1.2, vn.display("bench.score.label0.n_items"), fontsize=FSS, ha="center", va="bottom")

# (b) predicted zeros
b = cv.axes_in(GEOM[1][0], BOT, GEOM[1][1], TOP - BOT)
su.rung_axis(b)
for v in su.VARIANTS:
    ent, matched = su.entity_of(v)
    b.plot(XR + su.DODGE[v], pred0[v], clip_on=False, zorder=3, **su.series(ent, matched))
b.axhline(zeros, **su.REF)
b.text(3.4, zeros - 7, "true count 0: %s items" % vn.display("bench.score.label0.n_items"), fontsize=FSS,
       color=MUTED, ha="right", va="top")
b.text(-0.3, 160, "KL-LoRA: 0 at every rung", fontsize=FSS, color=MUTED, ha="left", va="top")
b.set_ylim(0, 210)
b.set_yticks([0, 50, 100, 150, 200])
b.set_ylabel("items (of %s per rung)" % n_items, fontsize=FSS, labelpad=3)

# (c) mean expected count
c = cv.axes_in(GEOM[2][0], BOT, GEOM[2][1], TOP - BOT)
su.rung_axis(c)
for v in su.VARIANTS:
    ent, matched = su.entity_of(v)
    c.plot(XR + su.DODGE[v], mexp[v], clip_on=False, zorder=3, **su.series(ent, matched))
c.axhline(true_mean, **su.REF)
c.text(3.4, true_mean + 0.06, "true mean %s" % vn.display("bench.score.label_mean"), fontsize=FSS, color=MUTED,
       ha="right", va="bottom")
c.set_ylim(1.0, 2.8)
c.set_yticks([1.0, 1.5, 2.0, 2.5])
c.yaxis.set_major_formatter(plt.FuncFormatter(lambda t, _: su.fmt(t, 1)))
c.set_ylabel("count", fontsize=FSS, labelpad=3)

handles = [Line2D([], [], **su.series(*su.entity_of(v))) for v in su.VARIANTS]
fig.legend(handles, [h.get_label() for h in handles], loc="upper left", bbox_to_anchor=(0.04 / W, 1.0), ncol=6,
           fontsize=FSS, handlelength=2.0, columnspacing=1.3, borderaxespad=0.0, frameon=False)
cv.over.plot([W - 1.02] * 2, [H - 0.155, H - 0.045], color=RULE, lw=0.35, ls=(0, (1.5, 1.5)))
cv.text(W - 0.96, H - 0.13, "30f: unseen density", size=FSS, color=MUTED)

su.finish(fig, NAME, W, H)
