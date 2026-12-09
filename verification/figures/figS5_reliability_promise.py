#!/usr/bin/env python3
"""Fig. S5 (supplement): reliability and promise vs delivery on the 500-clip benchmark, pooled 0f-16f (Check C3).

  /usr/bin/python3 -B paper/figures/figS5_reliability_promise.py
  -> paper/latex/fig/suppl/figS5_reliability_promise.pdf (6.875 in wide), previews in paper/preview_pdf/figures/,
     inputs log paper/figures/logs/figS5_reliability_promise_inputs.txt

Per structure, Direct against the best calibrated variant. Best = the lowest pooled 0f-16f benchmark log loss
(bench.<s>.<v>.pool016.log_loss) among 1-Temp, View-Head, State-Head and KL-LoRA, compared at display precision. On
the Choice three-way tie (View-Head, State-Head and KL-LoRA all display 1.046) the spec's rule takes State-Head.
Yes/No and Score/Count: 1-Temp. On Score/Count no variant beats the constant guess (bench.score.const.pool016.log_loss);
1-Temp is the least bad. All three picks and the constant-guess facts are asserted, so the text here cannot drift from
VN.

(a) Reliability: figdata/reliability_bench.json, 10 equal-width bins of the top-label confidence; x = mean confidence
    in the bin, y = accuracy in the bin; empty bins are not drawn. Each series' ECE from the bins is asserted equal to
    its stored id (bench.<s>.<v>.pool016.ece, printed) and its bin counts to bench.<s>.pool016.n_rows. Underneath,
    the bin counts (rows) as thin bars, Direct left and the best variant right in each bin. No top-label confidence
    is below 1/5, so x starts at 0.2 (asserted: those bins are empty).
(b) Promise vs delivery: figdata/promise_bench.json (cell pool016): accuracy among the rows whose top-label
    confidence is at least t, for t = 0.5, 0.7, 0.8, 0.9; dashed: accuracy = t. Points share t, so the two series
    are dodged sideways by 0.008. A point resting on fewer than 100 rows is drawn hollow and labelled with its n
    (rule fixed here; the label sits below the point, above it for a series' last point). Hollow here marks a small
    sample on a solid line; no matched control appears in this figure.
    Ids that VERIFIED_NUMBERS holds go through vn.get (value asserted equal); the others are listed with their file
    and value in an appended log section.
"""
import math
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import vdmfig_suppl as su  # noqa: E402
from vdmfig import style, vn  # noqa: E402

plt = su.setup()
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

NAME = "figS5_reliability_promise"
W, H = style.TEXT_W, 4.00
INK, MUTED, RULE, FS, FSS = su.INK, su.MUTED, su.RULE, su.FS, su.FSS
STRUCT = (("choice", "Choice"), ("yesno", "Yes/No"), ("score", "Score/Count"))
CANDIDATES = ("temp1", "headA", "headD", "kllora")
TIE_PICK = "headD"                     # the spec's rule for the Choice three-way tie
SMALL_N = 100                          # promise points on fewer rows are labelled with their n
DODGE = 0.008
X_MIN = 0.2


def best_variant(s):
    disp = dict((v, vn.display("bench.%s.%s.pool016.log_loss" % (s, v))) for v in CANDIDATES)
    val = dict((v, vn.value("bench.%s.%s.pool016.log_loss" % (s, v))) for v in CANDIDATES)
    tied = [v for v in CANDIDATES if disp[v] == disp[min(val, key=val.get)]]
    if len(tied) > 1:
        assert TIE_PICK in tied, (s, tied)
        return TIE_PICK, tied, val
    return tied[0], tied, val


best, ties = {}, {}
for s, _ in STRUCT:
    b, tied, val = best_variant(s)
    best[s], ties[s] = b, tied
    const = vn.value("bench.%s.const.pool016.log_loss" % s)
    assert (val[b] < const) == (s != "score"), (s, val[b], const)
assert best == {"choice": "headD", "yesno": "temp1", "score": "temp1"}, best
assert ties["choice"] == ["headA", "headD", "kllora"], ties

rel = vn.figdata("reliability_bench.json")["structures"]
prom_cells = vn.figdata("promise_bench.json")["cells"]
cells = dict(((c["structure"], c["variant"], c["threshold"], c["metric"]), c) for c in prom_cells
             if c["cell"] == "pool016")
THRESH = sorted(set(c["threshold"] for c in prom_cells))
assert THRESH == [0.5, 0.7, 0.8, 0.9], THRESH
not_in_vn = []


def promise_value(c):
    """The value of a promise_bench cell: through vn.get when VERIFIED_NUMBERS holds its id (asserted equal)."""
    if c["in_vn"]:
        assert abs(vn.get(c["id"])["value"] - c["value"]) < 1e-12, c["id"]
    else:
        not_in_vn.append("%s = %r (%s)" % (c["id"], c["value"], c["file"]))
    return c["value"]


cv = su.Canvas(plt, W, H)
fig = cv.fig
X0, PW, GAP = 0.52, 1.70, 0.56
REL_Y, REL_H = 2.22, 1.16
HIST_Y, HIST_H = 1.86, 0.30
PROM_Y, PROM_H = 0.38, 0.88
cv.panel(0.04, 3.66, "a", "reliability: 10 equal-width confidence bins, %s-clip benchmark, pooled 0f–16f"
         % vn.display("bench.clips"))
cv.panel(0.04, 1.40, "b", "promise vs delivery: accuracy among answers at or above a confidence")

for col, (s, sname) in enumerate(STRUCT):
    x0 = X0 + col * (PW + GAP)
    pair = ("direct", best[s])
    cv.text(x0 + PW / 2, 3.48, "%s: Direct vs %s" % (sname, style.LABEL[best[s]]), weight="semibold", ha="center")

    # ---- (a) reliability diagram + bin counts
    ax = cv.axes_in(x0, REL_Y, PW, REL_H)
    hx = cv.axes_in(x0, HIST_Y, PW, HIST_H)
    ax.plot([X_MIN, 1.0], [X_MIN, 1.0], **su.REF)
    n_rows = vn.value("bench.%s.pool016.n_rows" % s)
    top = 0
    for j, v in enumerate(pair):
        e = rel[s][v]
        assert abs(e["ece_from_bins"] - vn.value(e["ece_id"])) < 1e-9, e["ece_id"]
        assert sum(b["n"] for b in e["bins"]) == e["n_rows"] == n_rows, (s, v)
        assert all(b["n"] == 0 for b in e["bins"] if b["lo"] < X_MIN - 1e-9), (s, v)
        assert len(e["bins"]) == 10 and all(abs(b["hi"] - b["lo"] - 0.1) < 1e-9 for b in e["bins"]), (s, v)  # header
        full = [b for b in e["bins"] if b["n"] > 0]
        ax.plot([b["mean_conf"] for b in full], [b["accuracy"] for b in full], clip_on=False, zorder=3,
                **su.series(v))
        kw = su.series(v)
        hx.bar([b["lo"] + 0.005 + j * 0.045 for b in e["bins"]], [b["n"] for b in e["bins"]], width=0.045,
               align="edge", color=kw["color"], edgecolor="none", zorder=2)
        top = max(top, max(b["n"] for b in e["bins"]))
        ax.text(X_MIN + 0.02, 0.97 - 0.11 * j, "%s: ECE %s" % (style.LABEL[v], vn.display(e["ece_id"])),
                fontsize=FSS, ha="left", va="top")
    for a in (ax, hx):
        a.set_xlim(X_MIN, 1.0)
        a.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(labelbottom=False)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _: su.fmt(t, 1)))
    hx.xaxis.set_major_formatter(FuncFormatter(lambda t, _: su.fmt(t, 1)))
    hx.set_ylim(0, top * 1.05)
    hx.yaxis.set_major_locator(MaxNLocator(2, integer=True))
    hx.yaxis.set_major_formatter(FuncFormatter(lambda t, _: su.thousands(t)))
    hx.set_xlabel("top-label confidence", fontsize=FSS, labelpad=2)
    if col == 0:
        ax.set_ylabel("accuracy in the bin", fontsize=FSS, labelpad=3)
        hx.set_ylabel("rows", fontsize=FSS, labelpad=3)
    if s == "yesno":                   # the diagonal's label where no Yes/No confidence falls (below 1/2)
        ang = math.degrees(math.atan((REL_H / 1.0) / (PW / (1.0 - X_MIN))))
        ax.text(0.27, 0.30, "accuracy = confidence", fontsize=FSS, color=MUTED, rotation=ang, rotation_mode="anchor",
                ha="left", va="bottom")

    # ---- (b) promise vs delivery
    px = cv.axes_in(x0, PROM_Y, PW, PROM_H)
    px.plot([0.45, 0.95], [0.45, 0.95], **su.REF)
    for j, v in enumerate(pair):
        acc = [promise_value(cells[(s, v, t, "accuracy")]) for t in THRESH]
        n = [promise_value(cells[(s, v, t, "n_rows")]) for t in THRESH]
        assert all(cells[(s, v, t, "accuracy")]["n"] == k for t, k in zip(THRESH, n))
        xs = [t + (2 * j - 1) * DODGE for t in THRESH]
        px.plot(xs, acc, clip_on=False, zorder=3, **su.series(v))
        kw = su.series(v)
        for i, (x, y, k) in enumerate(zip(xs, acc, n)):
            if k < SMALL_N:
                px.plot([x], [y], ls="none", marker=kw["marker"], markersize=kw["markersize"],
                        markeredgewidth=kw["markeredgewidth"], markerfacecolor="white", markeredgecolor=kw["color"],
                        clip_on=False, zorder=4)
                last = i == len(xs) - 1
                px.text(x, y + (0.035 if last else -0.035), "n = %s" % su.thousands(k), fontsize=FSS, color=MUTED,
                        ha="center", va="bottom" if last else "top")
    px.set_xlim(0.45, 0.97)
    px.set_xticks(THRESH)
    px.xaxis.set_major_formatter(FuncFormatter(lambda t, _: su.fmt(t, 1)))
    px.set_ylim(0.35, 1.0)
    px.set_yticks([0.4, 0.6, 0.8, 1.0])
    px.yaxis.set_major_formatter(FuncFormatter(lambda t, _: su.fmt(t, 1)))
    px.set_xlabel("confidence at least", fontsize=FSS, labelpad=2)
    if col == 0:
        px.set_ylabel("accuracy", fontsize=FSS, labelpad=3)
    if s == "score":                   # above the diagonal, where no Score/Count point lies
        ang = math.degrees(math.atan((PROM_H / 0.65) / (PW / 0.52)))
        px.text(0.56, 0.585, "accuracy = threshold", fontsize=FSS, color=MUTED, rotation=ang, rotation_mode="anchor",
                ha="left", va="bottom")

handles = [Line2D([], [], **su.series(v)) for v in ("direct", "temp1", "headD")]
fig.legend(handles, [h.get_label() for h in handles], loc="upper right", bbox_to_anchor=(1.0 - 0.10 / W, 1.0),
           ncol=3, fontsize=FSS, handlelength=2.0, columnspacing=1.3, borderaxespad=0.0, frameon=False)

su.finish(fig, NAME, W, H, extra_log=[("promise_bench cells plotted, ids not in VERIFIED_NUMBERS", not_in_vn),
                                      ("best-variant rule", ["%s: %s (display ties: %s)" % (s, best[s], ", ".join(ties[s]))
                                                             for s, _ in STRUCT]),
                                      ("figure rule (design, not data)",
                                       ["small n: a promise point on fewer than %d rows is drawn hollow and labelled 'n = k'" % SMALL_N])])
