#!/usr/bin/env python3
"""Fig. S1 (supplement): KL-LoRA's validation curve and its caption drift over training.

  /usr/bin/python3 -B paper/figures/figS1_lora_drift.py
  -> paper/latex/fig/suppl/figS1_lora_drift.pdf (3.25 in wide: two short series over ten validations read fully at
     column width), previews in paper/preview_pdf/figures/, inputs log paper/figures/logs/figS1_lora_drift_inputs.txt

Inputs: figdata/lora_curve.json gives the ten validations (training rows seen) and, for each, the ids of its values;
every plotted value is read through vn.value of that id (asserted equal to the figdata copy):
  top     train.lora.row<N>.panel_log_loss  validation panel log loss (the checkpoint-selection metric)
  bottom  train.lora.row<N>.drift           caption NLL drift, nats per token (NLL minus the NLL at row 0)
Marks: the selected checkpoint train.lora.selected.row (a dotted line through both panels, its drift
config.lora.selected.drift printed beside it). The pre-registered limit config.lora.drift_limit lies far above the
curve, so it is stated with an upward arrow ("off scale") instead of squashing the curve to show it.
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import vdmfig_suppl as su  # noqa: E402
from vdmfig import style, vn  # noqa: E402

plt = su.setup()
from matplotlib.ticker import FuncFormatter  # noqa: E402

NAME = "figS1_lora_drift"
W, H = style.COL_W, 2.30
INK, MUTED, RULE, FSS = su.INK, su.MUTED, su.RULE, su.FSS

curve = vn.figdata("lora_curve.json")
rows = [r["row"] for r in curve["rows"]]
ll = [vn.value(r["id_panel_log_loss"]) for r in curve["rows"]]
drift = [vn.value(r["id_drift"]) for r in curve["rows"]]
for r, a, b in zip(curve["rows"], ll, drift):
    assert abs(r["panel_log_loss"] - a) < 1e-12 and abs(r["drift"] - b) < 1e-12, r["row"]
SEL = vn.value("train.lora.selected.row")
LIMIT = vn.value("config.lora.drift_limit")
assert SEL == curve["selected_row"] and SEL in rows and abs(LIMIT - curve["drift_limit"]) < 1e-12
assert max(drift) < LIMIT / 4.0                    # the limit really is off any honest scale of this curve
i_sel = rows.index(SEL)

cv = su.Canvas(plt, W, H)
fig = cv.fig
X0, PW = 0.56, 2.56
kw = su.series("kllora")
kw.pop("label")
fmt_rows = FuncFormatter(lambda t, _: su.thousands(t))

# top: validation panel log loss
a1 = cv.axes_in(X0, 1.40, PW, 0.72)
a1.plot(rows, ll, clip_on=False, **kw)
a1.set_ylabel("panel log loss", fontsize=FSS, labelpad=3)
a1.set_ylim(0.6, 1.2)
a1.set_yticks([0.6, 0.8, 1.0, 1.2])
a1.yaxis.set_major_formatter(FuncFormatter(lambda t, _: su.fmt(t, 1)))
a1.tick_params(labelbottom=False)

# bottom: caption drift
a2 = cv.axes_in(X0, 0.40, PW, 0.80)
a2.plot(rows, drift, clip_on=False, **kw)
a2.axhline(0.0, color=RULE, lw=0.5, zorder=0)
a2.set_ylabel("caption drift\n(nats per token)", fontsize=FSS, labelpad=3, linespacing=1.15)
a2.set_ylim(-0.002, 0.018)
a2.set_yticks([0.0, 0.005, 0.01, 0.015])
a2.yaxis.set_major_formatter(FuncFormatter(lambda t, _: su.fmt(t, 3)))
a2.set_xlabel("training rows seen", fontsize=FSS, labelpad=2)
for ax in (a1, a2):
    ax.set_xlim(-600, 21600)
    ax.set_xticks([0, 5000, 10000, 15000, 20000])
    ax.xaxis.set_major_formatter(fmt_rows)
SEL_LINE = dict(color=MUTED, lw=0.6, ls=(0, (1.2, 1.6)), zorder=0)
a2.axvline(SEL, **SEL_LINE)
lab = a1.text(SEL, 1.16, "selected: %s rows" % vn.display("train.lora.selected.row"), fontsize=FSS, color=INK,
              ha="center", va="bottom")
# top panel: the line stops 0.03 in below the label's bottom edge instead of running into the label
y_end = lab.get_window_extent(fig.canvas.get_renderer()).y0 - 0.03 * fig.dpi
a1.axvline(SEL, ymax=a1.transAxes.inverted().transform((0.0, y_end))[1], **SEL_LINE)
a2.text(SEL - 450, drift[i_sel] - 0.0016, vn.display("config.lora.selected.drift"), fontsize=FSS, color=INK,
        ha="right", va="top")
# the pre-registered limit, far above the plotted range
a2.annotate("", xy=(3900, 0.0178), xytext=(3900, 0.0128),
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6, mutation_scale=6, shrinkA=0, shrinkB=0))
a2.text(4500, 0.0165, "limit %s, off scale" % vn.display("config.lora.drift_limit"), fontsize=FSS, color=INK,
        ha="left", va="center")

su.finish(fig, NAME, W, H)
