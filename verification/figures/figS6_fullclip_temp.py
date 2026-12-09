#!/usr/bin/env python3
"""Fig. S6 (supplement): a 1-Temp fitted on full-clip views only against the all-view 1-Temp, by rung (Check C2).

  /usr/bin/python3 -B paper/figures/figS6_fullclip_temp.py
  -> paper/latex/fig/suppl/figS6_fullclip_temp.pdf (6.875 in wide), previews in paper/preview_pdf/figures/,
     inputs log paper/figures/logs/figS6_fullclip_temp_inputs.txt

Every plotted value is a VERIFIED_NUMBERS id (vn.value) with its 95 % CI (vn.ci95), the paired difference
full-clip-only 1-Temp minus all-view 1-Temp (positive log loss: the full-clip fit is worse; positive bias: it is more
overconfident):
  NExT-QA test  pub.<s>.<d>.diff_fulltemp1_minus_temp1.<r>.{log_loss,bias}   video-resampled CIs; no 30f view exists
  500-clip      bench.<s>.diff_fulltemp1_minus_temp1.<r>.{log_loss,bias}      clip-resampled CIs
<s>/<d> = choice/nextqa, yesno/nextqa, score/nextqa_counts (the in-domain rule of Fig. 1(b): Score uses NExT-QA
counts); <r> = f0 f4 f8 f16 (f30 on the benchmark only). Score is included although the paper's full-clip paragraph
names only Choice and Yes/No: its ids exist and the spec's id families cover it. The validation-refit variants
(diff_fulltemp1_val_minus_temp1_val) are not plotted. Both series are the same method (1-Temp): they share its colour
and marker and differ by line style (solid: NExT-QA, dotted: 500-clip) and a small sideways dodge.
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
from matplotlib.ticker import FuncFormatter  # noqa: E402

NAME = "figS6_fullclip_temp"
W, H = style.TEXT_W, 2.90
INK, MUTED, RULE, FS, FSS = su.INK, su.MUTED, su.RULE, su.FS, su.FSS
STRUCT = (("choice", "nextqa", "Choice"), ("yesno", "nextqa", "Yes/No"), ("score", "nextqa_counts", "Score/Count"))
METRICS = (("log_loss", "Δ log loss"), ("bias", "Δ bias"))
SETS = (("pub", "NExT-QA test (in-domain; Score: NExT-QA counts)", "-", -0.07),
        ("bench", "%s-clip benchmark (out-of-domain)" % vn.display("bench.clips"), (0, (1.0, 1.4)), 0.07))


def ids(src, s, d, m):
    if src == "pub":
        return [(i, "pub.%s.%s.diff_fulltemp1_minus_temp1.%s.%s" % (s, d, r, m)) for i, r in enumerate(su.RUNG_IDS[:4])]
    return [(i, "bench.%s.diff_fulltemp1_minus_temp1.%s.%s" % (s, r, m)) for i, r in enumerate(su.RUNG_IDS)]


cv = su.Canvas(plt, W, H)
fig = cv.fig
PW, GAP, X0 = 1.78, 0.42, 0.62
ROWS = ((1.47, 0.86), (0.33, 0.86))          # (bottom, height) of the log-loss row and the bias row
base = su.series("temp1")
base.pop("label")
for c, (s, d, sname) in enumerate(STRUCT):
    x0 = X0 + c * (PW + GAP)
    cv.text(x0 + PW / 2, H - 0.47, sname, weight="semibold", ha="center")
    for rr, (m, mname) in enumerate(METRICS):
        y0, h = ROWS[rr]
        ax = cv.axes_in(x0, y0, PW, h)
        su.rung_axis(ax, labels=(rr == 1))
        ax.axhline(0.0, color=RULE, lw=0.5, zorder=0)
        lo_all, hi_all = [], []
        for src, _, ls, dx in SETS:
            pts = ids(src, s, d, m)
            xs = np.array([i for i, _ in pts], dtype=float) + dx
            ys = np.array([vn.value(i) for _, i in pts])
            ci = [vn.ci95(i) for _, i in pts]
            assert all(t is not None for t in ci), (src, s, m)
            lo = np.array([t[0] for t in ci])
            hi = np.array([t[1] for t in ci])
            lo_all += list(lo)
            hi_all += list(hi)
            ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="none", ecolor=base["color"], elinewidth=0.6, capsize=0,
                        zorder=2)
            ax.plot(xs, ys, clip_on=False, zorder=3, **dict(base, linestyle=ls))
        span = max(hi_all) - min(min(lo_all), 0.0)
        top = max(max(hi_all), 0.0) + 0.08 * span
        bot = min(min(lo_all), 0.0) - 0.08 * span
        ax.set_ylim(bot, top)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _: su.fmt(t, 2)))
        if c == 0:
            ax.set_ylabel(mname, fontsize=FS, labelpad=3)
cv.text(0.06, H - 0.29, "Each point: full-clip-only 1-Temp minus all-view 1-Temp, with its 95 % CI", size=FSS,
        color=MUTED)
handles = [Line2D([], [], **dict(base, linestyle=ls)) for _, _, ls, _ in SETS]
fig.legend(handles, [lab for _, lab, _, _ in SETS], loc="upper left", bbox_to_anchor=(0.04 / W, 1.0), ncol=2,
           fontsize=FSS, handlelength=2.4, columnspacing=1.3, borderaxespad=0.0, frameon=False)
cv.over.plot([W - 1.02] * 2, [0.03, 0.14], color=RULE, lw=0.35, ls=(0, (1.5, 1.5)))
cv.text(W - 0.96, 0.055, "30f: unseen density", size=FSS, color=MUTED)

su.finish(fig, NAME, W, H)
