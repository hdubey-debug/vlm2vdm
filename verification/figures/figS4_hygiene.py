#!/usr/bin/env python3
"""Fig. S4 (supplement): benchmark hygiene checks on the 500-clip benchmark.

  /usr/bin/python3 -B paper/figures/figS4_hygiene.py
  -> paper/latex/fig/suppl/figS4_hygiene.pdf (6.875 in wide), previews in paper/preview_pdf/figures/,
     inputs log paper/figures/logs/figS4_hygiene_inputs.txt

(a) Evidence-span starts and ends of the local items (Yes/No and Choice; Score has none), 0.5 s bins, from
    figdata/span_hist.json (structures.local; its n_items asserted equal to bench.local_span.n_items). The dashed line
    is the median time of the last 4f frame, bench.rung.f4.last_frame_s (the figdata copy asserted equal). Not drawn:
    the counts of items whose evidence starts after their own clip's last 4f frame (bench.{yesno,choice}.f4.
    late_local.n_items under the evaluation's rule, bench.*.local_span.start_ge_f4_last.n_items literally); they
    depend on each clip's frame times, so they cannot be read off the median line.
(b) Word-length parity: bench.yesno.twins.words_{true,false}.mean (the paired difference
    bench.yesno.twins.diff_words_true_false.mean and its CI printed), bench.choice.words_{correct,distractor}.mean.
(c) Option length as a cue. "pick longest" = accuracy of the rule "pick the option with the most words, a tie to the
    later option" (bench.choice.longest_rule.accuracy, printed as a percentage of its value), against
    1 / bench.choice.n_options: a choice that ignores the video is right 1 in 4 times when the correct letters are
    balanced (bench.choice.answer_{a,b,c,d}.n_items, asserted within 1 point of a quarter each). "strictly longest /
    shortest" = bench.choice.correct_{longest,shortest}.share; items whose longest (shortest) length is tied count as
    neither, so these two shares are compared with each other, not with 1 in 4: the dashed reference crosses only
    the rule's row. (The spec's "longest option rate against 1/4": the strict share is below 1/4 because of ties, the
    rule is above it; the rule is the comparable number.)
(d) Choice items right at 0f (text-solvable): lenient = under the direct readout (bench.choice.textsolvable_raw.*),
    strict = under both the direct readout and KL-LoRA (textsolvable_strict.*), by operator and by annotation-brief
    version; group sizes are the n of each share id. Dashed: 1 / bench.choice.n_options, a guess's rate.
Panel letters: (a)-(d) (the spec's (b) is split into (b), (c), (d)).
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import vdmfig_suppl as su  # noqa: E402
from vdmfig import style, vn  # noqa: E402

plt = su.setup()
import numpy as np  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

NAME = "figS4_hygiene"
W, H = style.TEXT_W, 2.40
INK, MUTED, RULE, FS, FSS = su.INK, su.MUTED, su.RULE, su.FS, su.FSS
BAR = "#bdbdbd"

span = vn.figdata("span_hist.json")
loc = span["structures"]["local"]
assert loc["n_items"] == vn.value("bench.local_span.n_items")
t4 = vn.value("bench.rung.f4.last_frame_s")
assert abs(span["median_last_4f_frame_s"] - t4) < 1e-12 and span["median_last_4f_frame_id"] == "bench.rung.f4.last_frame_s"
edges = np.array(span["bin_edges_s"], dtype=float)
assert np.allclose(np.diff(edges), 0.5), "the y label says items per 0.5 s"
n_opt = vn.value("bench.choice.n_options")

cv = su.Canvas(plt, W, H)
fig = cv.fig
BOT, TOP = 0.36, 1.96
TITLE_Y = TOP + 0.26

# ---------------------------------------------------------------- (a) spans
AX, AW = 0.50, 1.76
cv.panel(0.04, TITLE_Y, "a", "evidence spans, %s local items" % vn.display("bench.local_span.n_items"))
sub_h = (TOP - BOT - 0.22) / 2.0
for j, (key, name) in enumerate((("start_hist", "start"), ("end_hist", "end"))):
    y0 = TOP - (j + 1) * sub_h - j * 0.22
    ax = cv.axes_in(AX, y0, AW, sub_h)
    ax.bar(edges[:-1], loc[key], width=np.diff(edges), align="edge", color=BAR, edgecolor="white", linewidth=0.3,
           zorder=2)
    ax.axvline(t4, color=INK, lw=0.75, ls=(0, (3.0, 2.0)), zorder=3)
    ax.set_xlim(0, 15)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_ylim(0, 230)
    ax.set_yticks([0, 100, 200])
    ax.text(0.7, 222, name, fontsize=FSS, ha="left", va="top")
    if j == 0:
        ax.tick_params(labelbottom=False)
        ax.text(t4 - 0.25, 222, "last 4f frame\n(median) %s s" % vn.display("bench.rung.f4.last_frame_s"),
                fontsize=FSS, ha="right", va="top", linespacing=1.1)
    else:
        ax.set_xlabel("clip time (s)", fontsize=FSS, labelpad=2)
cv.text(0.12, (TOP + BOT) / 2.0, "items per 0.5 s", size=FSS, rotation=90, ha="center", va="center")

# ---------------------------------------------------------------- (b) word-length parity
BX, BW = 3.08, 1.30
cv.panel(2.56, TITLE_Y, "b", "mean words")
bh = 0.74
b = cv.axes_in(BX, 1.30, BW, bh)
rows = (("bench.yesno.twins.words_true.mean", "true claim", True),
        ("bench.yesno.twins.words_false.mean", "false claim", False),
        ("bench.choice.words_correct.mean", "correct option", True),
        ("bench.choice.words_distractor.mean", "distractor", False))
ys = [3.5, 2.7, 0.95, 0.15]
for (i, lab, filled), y in zip(rows, ys):
    v = vn.value(i)
    b.barh(y, v, height=0.62, color=INK if filled else "white", edgecolor=INK, linewidth=0.6, zorder=2)
    b.text(v + 0.5, y, vn.display(i), fontsize=FSS, ha="left", va="center")
    b.text(-0.6, y, lab, fontsize=FSS, ha="right", va="center")
b.text(-0.6, 4.4, "Yes/No pairs", fontsize=FSS, weight="semibold", ha="right", va="center")
b.text(-0.6, 1.75, "Choice", fontsize=FSS, weight="semibold", ha="right", va="center")
d = "bench.yesno.twins.diff_words_true_false.mean"
# on the Yes/No header line, so it cannot be read as a Choice difference
b.text(0.0, 4.4, "true \u2212 false: %s %s" % (vn.display(d), vn.get(d)["display_ci"]), fontsize=FSS, color=MUTED,
       ha="left", va="center")
b.set_xlim(0, 26)
b.set_ylim(-0.5, 4.7)
# its own thin word axis, so the bars cannot be read on (c)'s "% of items" axis below; the unit follows the last
# tick label (a label line would collide with (c)'s title)
b.set_xticks([0, 10, 20])
b.spines["bottom"].set_bounds(0, 20)
b.text(21.4, -(plt.rcParams["xtick.major.size"] + plt.rcParams["xtick.major.pad"]) / 72.0 / bh, "words",
       transform=blended_transform_factory(b.transData, b.transAxes), fontsize=FSS, ha="left", va="top")
b.set_yticks([])
b.spines["left"].set_visible(False)

# ---------------------------------------------------------------- (c) longest / shortest option
letters = [vn.value("bench.choice.answer_%s.n_items" % k) for k in "abcd"]
assert len(letters) == n_opt and max(abs(n / float(sum(letters)) - 1.0 / n_opt) for n in letters) < 0.01, letters
rule = vn.get("bench.choice.longest_rule.accuracy")
assert abs(rule["value"] - float(rule["k"]) / rule["n"]) < 1e-12
cv.panel(2.56, BOT + 0.59, "c", None)
c = cv.axes_in(BX, BOT, BW, 0.46)
RULE_Y = 2.05
for y, v, txt, lab in ((RULE_Y, 100.0 * rule["value"], "%.1f %%" % (100.0 * rule["value"]), "pick longest"),
                       (0.9, 100.0 * vn.value("bench.choice.correct_longest.share"),
                        vn.display("bench.choice.correct_longest.share").split(" (")[0], "strictly longest"),
                       (0.1, 100.0 * vn.value("bench.choice.correct_shortest.share"),
                        vn.display("bench.choice.correct_shortest.share").split(" (")[0], "strictly shortest")):
    c.barh(y, v, height=0.55, color=BAR, edgecolor="none", zorder=2)
    inside = v > 15.0
    c.text(v - 0.8 if inside else v + 0.8, y, txt, fontsize=FSS, ha="right" if inside else "left", va="center")
    c.text(-1.5, y, lab, fontsize=FSS, ha="right", va="center")
c.plot([100.0 / n_opt] * 2, [RULE_Y - 0.35, RULE_Y + 0.35], color=INK, lw=0.75, ls=(0, (3.0, 2.0)), zorder=3)
c.text(100.0 / n_opt, RULE_Y + 0.42, "1 in %s" % vn.display("bench.choice.n_options"), fontsize=FSS, ha="center",
       va="bottom")
c.set_xlim(0, 40)
c.set_ylim(-0.35, 2.55)
c.set_xticks([0, 10, 20, 30, 40])
c.set_yticks([])
c.spines["left"].set_visible(False)
c.set_xlabel("% of items", fontsize=FSS, labelpad=2)
cv.text(2.81, BOT + 0.59, "correct option, by length", size=FS)

# ---------------------------------------------------------------- (d) text-solvable at 0f
DX, DW = 5.42, 1.40
cv.panel(4.44, TITLE_Y, "d", "right at 0f (Choice)")
dax = cv.axes_in(DX, BOT, DW, TOP - BOT)
groups = [("operator_order", "order"), ("operator_transition", "transition"), ("operator_role", "role"),
          ("operator_causal", "causal"), (None, None), ("brief_v3", "brief v3"), ("brief_v4", "brief v4"),
          ("brief_v5b", "brief v5b")]
GAP = 0.7                                    # extra space between the operator and the brief groups
y = len(groups) - 1.0
for key, lab in groups:
    if key is None:
        y_gap = y + 0.5 - GAP / 2.0              # midway between the last operator row and the first brief row
        y -= GAP
        continue
    raw = vn.get("bench.choice.textsolvable_raw.%s.share" % key)
    strict = vn.get("bench.choice.textsolvable_strict.%s.share" % key)
    assert raw["n"] == strict["n"]
    dax.barh(y + 0.17, 100.0 * raw["value"], height=0.32, color="white", edgecolor=INK, linewidth=0.6, zorder=2)
    dax.barh(y - 0.17, 100.0 * strict["value"], height=0.32, color=INK, edgecolor=INK, linewidth=0.6, zorder=2)
    dax.text(-2.0, y, "%s (%s)" % (lab, "{:,}".format(raw["n"])), fontsize=FSS, ha="right", va="center")
    y -= 1.0
dax.axvline(100.0 / n_opt, color=INK, lw=0.75, ls=(0, (3.0, 2.0)), zorder=3)
dax.set_xlim(0, 80)
dax.set_xticks([0, 25, 50, 75])
dax.set_ylim(y + 0.45, len(groups) - 0.4)
dax.text(100.0 / n_opt + 1.5, y_gap, "1 in %s (a guess)" % vn.display("bench.choice.n_options"), fontsize=FSS,
         ha="left", va="center")
dax.set_yticks([])
dax.spines["left"].set_visible(False)
dax.set_xlabel("% of items", fontsize=FSS, labelpad=2)
for lx, face, lab in ((DX - 0.10, "white", "lenient %s" % vn.display("bench.choice.textsolvable_raw.n_items")),
                      (DX + 0.70, INK, "strict %s" % vn.display("bench.choice.textsolvable_strict.n_items"))):
    cv.over.add_patch(plt.Rectangle((lx, TOP + 0.05), 0.09, 0.06, facecolor=face, edgecolor=INK, linewidth=0.6))
    cv.text(lx + 0.13, TOP + 0.05, lab, size=FSS)

su.finish(fig, NAME, W, H)
