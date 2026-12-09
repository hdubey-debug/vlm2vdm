#!/usr/bin/env python3
"""Fig. S7 (supplement): Yes/No twin-pair consistency on the 500-clip benchmark, by rung and variant (Check C8).

  /usr/bin/python3 -B paper/figures/figS7_twins.py
  -> paper/latex/fig/suppl/figS7_twins.pdf (6.875 in wide), previews in paper/preview_pdf/figures/,
     inputs log paper/figures/logs/figS7_twins_inputs.txt

Every plotted value is a VERIFIED_NUMBERS id (vn.value), shares of the bench.pairs.yesno twin pairs (one true and one
false claim about the same clip each):
  (a) bench.yesno.<v>.<r>.twins_true_higher.share  the true claim gets the higher p(yes)
  (b) bench.yesno.<v>.<r>.twins_yes_both.share     both claims answered Yes
<v> = direct, temp1, headA, headD, kllora, mheadD (Matched State-Head: hollow, dashed, parent colour); <r> = f0 ... f30.
bench.yesno.<v>.<r>.twins_ties.n_pairs is 0 for every cell (asserted), so "higher" is strict. Equal series are drawn
(dodged sideways) and said to be equal only where the ids are equal (asserted): 1-Temp = Direct in both panels,
View-Head = Direct in (a). The figure states no comparison in words; KL-LoRA against Direct reads off the points.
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

NAME = "figS7_twins"
W, H = style.TEXT_W, 2.10
INK, MUTED, RULE, FS, FSS = su.INK, su.MUTED, su.RULE, su.FS, su.FSS
XR = np.arange(len(su.RUNG_IDS), dtype=float)

KEYS = ("twins_true_higher", "twins_yes_both")
val = {}
for v in su.VARIANTS:
    for k in KEYS:
        val[v, k] = [100.0 * vn.value("bench.yesno.%s.%s.%s.share" % (v, r, k)) for r in su.RUNG_IDS]
    assert all(vn.value("bench.yesno.%s.%s.twins_ties.n_pairs" % (v, r)) == 0 for r in su.RUNG_IDS), v
SAME_A = [v for v in ("temp1", "headA") if val[v, KEYS[0]] == val["direct", KEYS[0]]]
SAME_B = [v for v in ("temp1", "headA") if val[v, KEYS[1]] == val["direct", KEYS[1]]]
assert SAME_A == ["temp1", "headA"] and SAME_B == ["temp1"], (SAME_A, SAME_B)
pairs = vn.display("bench.pairs.yesno")
half = float(vn.value("bench.pairs.yesno")) / vn.value("bench.items.yesno")        # one true claim in two
assert half == 0.5

cv = su.Canvas(plt, W, H)
fig = cv.fig
PW, BOT, TOP = 2.72, 0.32, 1.58
LEFT = (0.52, 3.98)
TITLES = (("a", "true claim gets the higher p(yes)"), ("b", "both claims answered Yes"))
for (letter, title), x0 in zip(TITLES, LEFT):
    cv.panel(x0 - 0.46, TOP + 0.14, letter, title)

axes = []
for j, (k, x0) in enumerate(zip(KEYS, LEFT)):
    ax = cv.axes_in(x0, BOT, PW, TOP - BOT)
    su.rung_axis(ax)
    for v in su.VARIANTS:
        ent, matched = su.entity_of(v)
        ax.plot(XR + su.DODGE[v], val[v, k], clip_on=False, zorder=3, **su.series(ent, matched))
    ax.set_ylabel("share of %s pairs (%%)" % pairs, fontsize=FSS, labelpad=3)
    axes.append(ax)
a, b = axes
a.set_ylim(45, 90)
a.set_yticks([50, 60, 70, 80, 90])
a.axhline(100.0 * half, **su.REF)
a.text(3.42, 100.0 * half + 1.0, "coin flip", fontsize=FSS, color=MUTED, ha="right", va="bottom")
a.text(3.42, 86.5, "1-Temp and View-Head: same values as Direct", fontsize=FSS, color=MUTED, ha="right", va="top")
b.set_ylim(0, 90)
b.set_yticks([0, 20, 40, 60, 80])
b.text(3.42, 4.0, "1-Temp: same values as Direct", fontsize=FSS, color=MUTED, ha="right", va="bottom")

handles = [Line2D([], [], **su.series(*su.entity_of(v))) for v in su.VARIANTS]
fig.legend(handles, [h.get_label() for h in handles], loc="upper left", bbox_to_anchor=(0.04 / W, 1.0), ncol=6,
           fontsize=FSS, handlelength=2.0, columnspacing=1.3, borderaxespad=0.0, frameon=False)
cv.over.plot([W - 1.02] * 2, [H - 0.155, H - 0.045], color=RULE, lw=0.35, ls=(0, (1.5, 1.5)))
cv.text(W - 0.96, H - 0.13, "30f: unseen density", size=FSS, color=MUTED)

su.finish(fig, NAME, W, H)
