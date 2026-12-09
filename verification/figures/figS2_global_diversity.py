#!/usr/bin/env python3
"""Fig. S2 (supplement): what the global diversity selection does, against random extensions and a top-D_1 set.

  /usr/bin/python3 -B paper/figures/figS2_global_diversity.py
  -> paper/latex/fig/suppl/figS2_global_diversity.pdf (6.875 in wide), previews in paper/preview_pdf/figures/,
     inputs log paper/figures/logs/figS2_global_diversity_inputs.txt

Sets (S2-only colours): Selected 500 = ink; the 100 random extensions of the 194-clip base by 306 films = grey
#999999, a thin 0.75 pt line (a band in (c)); the top-500 local D_1 set, at most one section per film = #CC79A7, dashed, x markers. Title-free; panel
letters only. Subscripts (D_1, VS_1) are separate 6 pt text runs (mathtext would set them below 6 pt).

(a) Pairwise cosine (every off-diagonal pair of a set) and nearest-neighbour cosine (each clip's highest cosine to
    another clip of the set), figdata/div_cosine.json. Bins of 0.01 merged in pairs to 0.02 (NN: 500 values per set);
    y = share of the set's pairs (clips) per 0.02 bin, drawn from each set's first to its last non-empty bin. Random: the counts summed over the 100 sets over the summed
    totals, i.e. the mean histogram. The spec's band (mean +/- SD of the 100 histograms) cannot be drawn: the figdata
    file stores only the summed counts. The histogram means are asserted within half a bin of
    sel.audit.{selected,topd1}.{paircos,nncos}_mean and sel.audit.random.*.mean.mean (cross-check of file and ids).
(b) 2-D UMAP of the 13,551-section pool (figdata/div_umap.npz, its meta: cosine, 15 neighbours, min_dist 0.1, seed 0)
    in light grey, the Selected 500 and the top-500 D_1 set on top (8 sections in both; asserted against
    sel.audit.topd1_selected.shared_sections). Equal aspect, no axes (UMAP coordinates carry no unit).
(c) Top: D_1 of all 120,000 corpus sections (figdata/div_d1_hist.json, bins of 0.1) as an outline, the part below the
    floor sel.floor.value shaded up to the exact floor (the bin holding the floor is cut at it), with
    sel.floor.percentile. Bottom: round-2 VS_1 (figdata/div_trajectory.json): the base, the 306 greedy additions,
    the 42 ascent steps (dotted line between), and the released 500 as a separate marker after them; the anchors are
    asserted equal to sel.round2.{base,greedy,selected}_score and sel.release.score and printed from them; the band
    is sel.random_ext.mean +/- sel.random_ext.sd.
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import vdmfig_suppl as su  # noqa: E402
from vdmfig import style, vn  # noqa: E402

plt = su.setup()
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from matplotlib.transforms import offset_copy  # noqa: E402

NAME = "figS2_global_diversity"
W, H = style.TEXT_W, 2.95
INK, MUTED, RULE, FS, FSS = su.INK, su.MUTED, su.RULE, su.FS, su.FSS
SEL, RND, TOP, POOL = "#222222", "#999999", "#CC79A7", "#c4c4c4"
SHADE = "#d6d6d6"
LW = 1.25
STY = {"selected": dict(color=SEL, lw=LW, ls="-", zorder=4),
       "random": dict(color=RND, lw=0.75, ls="-", zorder=2),           # thin: the reference sets
       "topd1": dict(color=TOP, lw=LW, ls=(0, (3.0, 1.6)), zorder=3)}
MERGE = 2                                    # 0.01 bins merged in pairs

cos = vn.figdata("div_cosine.json")
umap = vn.figdata("div_umap.npz")
d1h = vn.figdata("div_d1_hist.json")
traj = vn.figdata("div_trajectory.json")

# ---------------------------------------------------------------- checks of the files against the ids
n_sets = cos["random"]["n_sets"]
assert n_sets == vn.value("sel.random_ext.n_sets")
edges = np.array(cos["bin_edges"], dtype=float)
assert np.allclose(np.diff(edges), 0.01), "the y labels say per 0.02: 0.01 bins merged in pairs"
centres = (edges[:-1] + edges[1:]) / 2.0
for key, idk in (("pair", "paircos_mean"), ("nn", "nncos_mean")):
    for s in ("selected", "topd1", "random"):
        h = np.array(cos[s][key], dtype=float)
        ref = vn.value("sel.audit.random.%s.mean" % idk if s == "random" else "sel.audit.%s.%s" % (s, idk))
        assert abs((h * centres).sum() / h.sum() - ref) < 0.005 + 1e-9, (s, key)
n_pool = len(umap["xy"])
assert n_pool == vn.value("sel.pool.sections")
sel, top = umap["selected"].astype(bool), umap["topd1"].astype(bool)
assert sel.sum() == top.sum() == vn.value("sel.release.clips")
assert (sel & top).sum() == vn.value("sel.audit.topd1_selected.shared_sections")
floor = vn.value("sel.floor.value")
assert d1h["floor_id"] == "sel.floor.value" and abs(d1h["floor"] - floor) < 1e-12
assert d1h["n_all"] == sum(d1h["all"]) == vn.value("sel.corpus.sections")
assert d1h["n_below_floor"] * 100 == vn.value("sel.floor.percentile") * d1h["n_all"]
anchors = {"base": traj["base"], "greedy_end": traj["greedy"][-1], "ascent_end": traj["ascent"][-1],
           "release": traj["release"]}
for k, v in anchors.items():
    assert abs(v - vn.value(traj["anchors"][k])) < 1e-9, k
n_set = vn.display("sel.release.clips")

cv = su.Canvas(plt, W, H)
fig = cv.fig

# ---------------------------------------------------------------- legend (manual: one entry has a subscript)
LEG_Y = H - 0.11
items = [("selected", [("Selected %s" % n_set, FSS, 0.0)]),
         ("random", [("random extensions (%s sets)" % vn.display("sel.random_ext.n_sets"), FSS, 0.0)]),
         ("topd1", [("top-%s " % n_set, FSS, 0.0)] + su.sub("D", "1", size=FSS) + [(", one per film", FSS, 0.0)]),
         ("pool", [("pool, %s sections" % vn.display("sel.pool.sections"), FSS, 0.0)])]
x = 0.30
renderer = fig.canvas.get_renderer()
for key, runs in items:
    if key == "pool":
        cv.over.plot([x + 0.11], [LEG_Y + 0.03], ls="none", marker="o", ms=2.2, mfc=POOL, mec="none")
    else:
        kw = dict(STY[key])
        kw.pop("zorder")
        cv.over.plot([x, x + 0.22], [LEG_Y + 0.03] * 2, solid_capstyle="butt", **kw)
        if key == "selected":
            cv.over.plot([x + 0.11], [LEG_Y + 0.03], ls="none", marker="o", ms=2.6, mfc=SEL, mec="none")
        if key == "topd1":
            cv.over.plot([x + 0.11], [LEG_Y + 0.03], ls="none", marker="x", ms=3.4, mew=0.7, color=TOP)
    ts = su.text_runs(cv.over, x + 0.28, LEG_Y, runs)
    x = max(t.get_window_extent(renderer).x1 for t in ts) / fig.dpi + 0.22

# ---------------------------------------------------------------- (a) cosine distributions
AX, AW = 0.56, 1.62
ROW_TOP, ROW_BOT, RH = 1.66, 0.40, 0.86
cv.panel(0.04, 2.62, "a")
e2 = edges[::MERGE]
for r, (key, xlab, ylab) in enumerate((("pair", "pairwise cosine", "% of pairs per 0.02"),
                                       ("nn", "nearest-neighbor cosine", "% of clips per 0.02"))):
    ax = cv.axes_in(AX, ROW_TOP if r == 0 else ROW_BOT, AW, RH)
    top_y = 0.0
    for s in ("random", "topd1", "selected"):
        h = np.add.reduceat(np.array(cos[s][key], dtype=float), np.arange(0, len(edges) - 1, MERGE))
        share = 100.0 * h / h.sum()
        nz = np.nonzero(h)[0]                    # drawn from the first to the last non-empty bin
        ax.stairs(share[nz[0]:nz[-1] + 1], e2[nz[0]:nz[-1] + 2], baseline=None, **STY[s])
        top_y = max(top_y, share.max())
    ax.set_xlim(-0.2, 0.8)
    ax.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _: su.fmt(t, 1)))
    ax.set_ylim(0, top_y * 1.08)
    ax.yaxis.set_major_locator(plt.MaxNLocator(3))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _: su.fmt(t, 0)))
    ax.set_xlabel(xlab, fontsize=FSS, labelpad=2)
    ax.set_ylabel(ylab, fontsize=FSS, labelpad=3)

# ---------------------------------------------------------------- (b) UMAP
BX, BW = 2.40, 1.98
cv.panel(2.30, 2.62, "b")
bx = cv.axes_in(BX, ROW_BOT, BW, ROW_TOP + RH - ROW_BOT)
xy = umap["xy"]
bx.scatter(xy[:, 0], xy[:, 1], s=0.3, c=POOL, marker="o", linewidths=0, zorder=1)
bx.scatter(xy[sel, 0], xy[sel, 1], s=1.4, c=SEL, marker="o", linewidths=0, zorder=3)
bx.scatter(xy[top, 0], xy[top, 1], s=3.0, c=TOP, marker="x", linewidths=0.45, zorder=4)
bx.set_aspect("equal", adjustable="datalim")
bx.set_xticks([])
bx.set_yticks([])
for side in ("left", "bottom"):
    bx.spines[side].set_visible(False)
bx.text(0.0, 0.0, "2-D UMAP of the pool", transform=bx.transAxes, fontsize=FSS, color=MUTED, ha="left", va="bottom")

# ---------------------------------------------------------------- (c) D_1 histogram + VS_1 trajectory
CX, CW = 4.98, 1.82
cv.panel(4.52, 2.62, "c")
c1 = cv.axes_in(CX, ROW_TOP, CW, RH)
he = np.array(d1h["bin_edges"], dtype=float)
assert np.allclose(np.diff(he), 0.1), "the y label says sections per 0.1"
hc = np.array(d1h["all"], dtype=float)
k = int(np.searchsorted(he, floor, side="right")) - 1          # the bin holding the floor
assert he[k] <= floor < he[k + 1]
c1.stairs(hc[:k + 1], np.r_[he[:k + 1], floor], fill=True, color=SHADE, linewidth=0, zorder=1)
c1.stairs(hc, he, baseline=0, color=MUTED, lw=0.6, zorder=2)
c1.axvline(floor, color=INK, lw=0.75, ls=(0, (3.0, 2.0)), zorder=3)
c1.set_xlim(0, 14)
c1.set_xticks([0, 5, 10])
c1.set_ylim(0, hc.max() * 1.28)
c1.yaxis.set_major_locator(plt.MaxNLocator(3))
c1.yaxis.set_major_formatter(FuncFormatter(lambda t, _: su.thousands(t)))
c1.set_ylabel("sections per 0.1", fontsize=FSS, labelpad=3)
c1.text((he[np.nonzero(hc)[0][0]] + floor) / 2.0, hc.max() * 1.17, "removed", fontsize=FSS, ha="center", va="center")
c1.text(floor + 0.35, hc.max() * 1.26, "floor %s\n(%sth percentile)" % (vn.display("sel.floor.value"),
        vn.display("sel.floor.percentile")), fontsize=FSS, ha="left", va="top", linespacing=1.1)
su.text_runs(c1, 0.5, 0.0, su.sub("D", "1", size=FSS) + [(" of a corpus section", FSS, 0.0)], ha="center", va="top",
             transform=offset_copy(c1.transAxes, fig=fig, x=0, y=-15, units="points"))
c1.text(13.8, hc.max() * 0.55, "all %s sections" % vn.display("sel.corpus.sections"), fontsize=FSS, color=MUTED,
        ha="right", va="center")

c2 = cv.axes_in(CX, ROW_BOT, CW, RH)
g, a = list(traj["greedy"]), list(traj["ascent"])
xs = np.arange(0, len(g) + len(a) + 1)
ys = np.array([traj["base"]] + g + a)
rel_x = len(g) + len(a) + 22
mean, sd = vn.value("sel.random_ext.mean"), vn.value("sel.random_ext.sd")
c2.axhspan(mean - sd, mean + sd, color=RND, alpha=0.35, lw=0, zorder=1)
c2.axhline(mean, color=RND, lw=0.75, zorder=1)
c2.plot([len(g) + 0.5] * 2, [200, 236], color=RULE, lw=0.35, ls=(0, (1.5, 1.5)), zorder=0)   # greedy | ascent
c2.plot(xs, ys, color=SEL, lw=LW, zorder=3, solid_capstyle="butt")
MK = {"base": dict(marker="o", mfc="white"), "greedy_end": dict(marker="o", mfc=SEL),
      "ascent_end": dict(marker="s", mfc=SEL), "release": dict(marker="D", mfc="white")}
pos = {"base": 0, "greedy_end": len(g), "ascent_end": len(g) + len(a), "release": rel_x}
for kk in MK:
    c2.plot([pos[kk]], [anchors[kk]], ls="none", ms=3.6, mec=SEL, mew=0.8, zorder=5, clip_on=False, **MK[kk])
c2.set_xlim(-12, rel_x + 14)
c2.set_ylim(120, 236)
c2.set_xticks([0, 100, 200, 300])
c2.set_yticks([125, 150, 175, 200, 225])
c2.set_xlabel("step: greedy additions, then ascent swaps", fontsize=FSS, labelpad=2)
su.text_runs(c2, 0.0, 1.0, [("VS", FSS, 0.0), ("1", su.FS_SUB, -1.4)], ha="center", va="bottom",
             transform=offset_copy(c2.transAxes, fig=fig, x=0, y=3, units="points"))
c2.text(14, 128, "base, %s clips: %s" % (vn.display("sel.round2.base_clips"), vn.display("sel.round2.base_score")),
        fontsize=FSS, ha="left", va="center")
c2.text(len(g) + 4, 227, "ascent", fontsize=FSS, color=MUTED, ha="left", va="bottom")
LEGX = 8                                     # marker key of the three end values, above the rising curve
for yy, (kk, lab, idk) in zip((230, 217, 204), (("greedy_end", "greedy end", "sel.round2.greedy_score"),
                                                ("ascent_end", "ascent end", "sel.round2.selected_score"),
                                                ("release", "release", "sel.release.score"))):
    c2.plot([LEGX], [yy], ls="none", ms=3.6, mec=SEL, mew=0.8, zorder=5, **MK[kk])
    c2.text(LEGX + 10, yy, "%s %s" % (lab, vn.display(idk)), fontsize=FSS, ha="left", va="center")
c2.text(rel_x + 10, mean - sd - 3, "random extensions:\n%s ± %s" % (vn.display("sel.random_ext.mean"),
        vn.display("sel.random_ext.sd")), fontsize=FSS, color=INK, ha="right", va="top", linespacing=1.1)

su.finish(fig, NAME, W, H)
