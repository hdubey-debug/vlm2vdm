#!/usr/bin/env python3
"""Fig. 3 (Sec. 4.2): intra-clip diversity D_1 of a section rejected by the floor and of a clip in the benchmark.

  /usr/bin/python3 -B paper/figures/fig3_vendi_local.py
  -> paper/latex/fig/fig3_vendi_local.pdf (3.25 in wide), previews in paper/preview_pdf/figures/,
     inputs log paper/figures/logs/fig3_vendi_local_inputs.txt

Data: figdata/fig3_examples.json (per example: the 15 frames, the frame embeddings' own 1-fps samples; the 15 x 15 raw
cosine matrix K of the unit frame embeddings; its eigenvalues normalised to sum 1, descending) and its 30 jpgs. The jpg
names and the json carry source-video ids: they are never printed, and the log names every jpg by a neutral label
(vn.figdata(name, label=...)). D_1 is printed from sel.example.{rejected,selected}.d1 and the floor from
sel.floor.value; the script asserts that D_1 = exp(entropy) of the plotted eigenvalues reproduces each D_1 id.
Each row: the frames at sample indices 0, 3, 7, 11, 14; K as a heatmap on one light-to-ink ramp with the same limits
[0, 1] in both rows (a design value, logged; each cell drawn as a 20 x 20 pixel block so no viewer blurs it); the 15
normalised eigenvalues as thin bars on one shared scale.
Frame times are the embeddings' sample times (about 1.01 s apart, not whole seconds); none is printed.
Stills: 300 dpi of their printed size, no tone curve; per example every still keeps the same rows, thumbs.crop_rows
over its five displayed frames (main-session rule: drop the outer dark letterbox rows and everything below 0.85 H;
logged with vn.design). The selected example's stills carry a logo in their top-left corner (rows 38-67 of 720), so
every still of this figure also loses the top band, rows above ceil(0.10 H) (ruling 2026-12-08: one crop per figure).
"""
import math
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from vdmfig import style, thumbs, vn  # noqa: E402
from vdmfig import save as fsave  # noqa: E402

style.setup()
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402

NAME = "fig3_vendi_local"
W = style.COL_W
INK, MUTED, RULE = style.INK, style.MUTED, style.RULE
FS, FSS = style.FS, style.FS_SMALL
SHOW = (0, 3, 7, 11, 14)                        # sample indices shown, of the 15 (spec)
TOP_BAND = True                                 # a top-corner logo in the selected stills: the band goes in both rows
EXAMPLES = (("rejected", "Rejected (below the floor)"), ("selected", "Selected (clip in the benchmark)"))

# ------------------------------------------------------------------------------------------------------- sources
DATA = vn.figdata("fig3_examples.json")
FLOOR = vn.get("sel.floor.value")
K_LIM = vn.design("fig3.K_colour_limits", (0.0, 1.0), "Fig. 3 spec: the same vmin/vmax for both rows (cosine scale)")
EX = {}
for kind, _ in EXAMPLES:
    e = DATA[kind]
    assert e["kind"] == kind and len(e["frames"]) == 15
    K = np.array(e["K"], dtype=float)
    lam = np.array(e["eigenvalues"], dtype=float)
    assert K.shape == (15, 15) and np.allclose(K, K.T) and np.allclose(np.diag(K), 1.0)
    assert K_LIM[0] <= K.min() and K.max() <= K_LIM[1] + 1e-9
    assert abs(lam.sum() - 1.0) < 1e-9 and np.all(np.diff(lam) <= 1e-12)
    assert np.allclose(np.sort(np.linalg.eigvalsh(K))[::-1] / 15.0, lam, atol=1e-9)      # eigenvalues of K, sum 1
    d1 = vn.get("sel.example.%s.d1" % kind)
    p = lam[lam > 1e-15]
    assert abs(math.exp(-(p * np.log(p)).sum()) - d1["value"]) < 1e-6                     # D_1 from the bars
    frames = np.stack([np.asarray(Image.open(vn.figdata(e["frames"][i], label="fig3 %s frame, sample %d of 15"
                                                        % (kind, i + 1))).convert("RGB")) for i in SHOW])
    crop = vn.design("stills.fig3_%s.crop_rows" % kind, thumbs.crop_rows(frames, top_band=TOP_BAND),
                     "main-session crop rule 2026-12-08 (no source logo) with the top band (ruling 2026-12-08: the "
                     "selected example shows a top-corner logo, so every Fig. 3 still loses the top band): "
                     "vdmfig.thumbs.crop_rows(top_band=True) over the five displayed frames")
    EX[kind] = dict(K=K, lam=lam, d1=d1, stills=frames[:, crop[0]:crop[1]])
assert EX["rejected"]["d1"]["value"] < FLOOR["value"] < EX["selected"]["d1"]["value"]

# ------------------------------------------------------------------------------------------------------- layout
GAP_F = 0.03                                    # between two frames
FW = (W - 4 * GAP_F) / 5.0                      # frame width
D_LABEL = 0.12                                  # first row label (baseline), depth from the top
KS = 0.50                                       # K heatmap side
SPEC_X0 = KS + 0.30                             # spectrum plot, from its y tick labels to the right edge
SPEC_W = W - SPEC_X0 - 0.02
CB_D, CB_H = 0.07, 0.04                         # colour bar under the lower K: depth below K, height
LAM_MAX = 0.8                                   # shared spectrum scale
GAP_K = (0.13, 0.06)                            # strip to K: room for the column headers in the first row only
blocks, d = {}, D_LABEL
for row, (kind, _) in enumerate(EXAMPLES):
    th = FW * EX[kind]["stills"].shape[1] / EX[kind]["stills"].shape[2]
    blocks[kind] = dict(label=d, strip=d + 0.045, th=th, k=d + 0.045 + th + GAP_K[row])
    d = blocks[kind]["k"] + KS + 0.155
H = math.ceil((blocks["selected"]["k"] + KS + 0.26) * 100.0) / 100.0

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_axis_off()
ax.set_xlim(0, W)
ax.set_ylim(0, H)
REND = fig.canvas.get_renderer()
RAMP = LinearSegmentedColormap.from_list("light_to_ink", ["#ffffff", INK])


def Y(dd):
    return H - dd


def text(x, y, s, size=FS, weight="normal", color=INK, ha="left", va="baseline", **kw):
    return ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, **kw)


def width_in(s, size=FS):
    t = text(0, 0, s, size=size)
    w = t.get_window_extent(REND).width / fig.dpi
    t.remove()
    return w


def d1_label(x, y, rest, ha="left", color=INK):
    """'D', a subscript '1' as its own 6 pt run, then rest; x is the left or the right end (ha)."""
    parts = (("D", FS, 0.0), ("1", style.FS_MIN, -0.022), (rest, FS, 0.0))
    widths = [width_in(s, size) for s, size, _ in parts]
    x0 = x - sum(widths) - 0.008 if ha == "right" else x
    for (s, size, dy), w in zip(parts, widths):
        text(x0, y + dy, s, size=size, color=color)
        x0 += w + 0.004


def axes_in(x0, y0, w, h):
    a = fig.add_axes([x0 / W, y0 / H, w / W, h / H])
    a.patch.set_alpha(0.0)
    return a


for row, (kind, label) in enumerate(EXAMPLES):
    b, ex = blocks[kind], EX[kind]
    text(0.0, Y(b["label"]), label, weight="semibold")
    if row == 0:
        text(W, Y(b["label"]), "5 of the 15 frames sampled 1 per second", size=FSS, color=MUTED, ha="right")
    for j in range(len(SHOW)):
        x0 = j * (FW + GAP_F)
        thumbs.thumbnail(ax, ex["stills"][j], (x0, x0 + FW, Y(b["strip"] + b["th"]), Y(b["strip"])), zorder=2)
    # K heatmap
    kax = axes_in(0.0, Y(b["k"] + KS), KS, KS)
    # each cell repeated 20 x 20 so that a viewer's image smoothing cannot blur the cells (300 px over KS)
    kax.imshow(np.kron(ex["K"], np.ones((20, 20))), cmap=RAMP, vmin=K_LIM[0], vmax=K_LIM[1], interpolation="none",
               aspect="equal")
    kax.set_xticks([])
    kax.set_yticks([])
    for sp in kax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.5)
        sp.set_color(RULE)
    # eigenvalue spectrum
    sax = axes_in(SPEC_X0, Y(b["k"] + KS), SPEC_W, KS)
    sax.bar(np.arange(1, 16), ex["lam"], width=0.4, color=INK, linewidth=0)
    sax.set_xlim(0.3, 15.7)
    sax.set_ylim(0.0, LAM_MAX)
    sax.set_yticks([0.0, 0.4, 0.8])
    sax.set_yticklabels(["0", "0.4", "0.8"])
    sax.set_xticks([1, 5, 10, 15])
    sax.set_xticklabels(["1", "5", "10", "15"] if row == len(EXAMPLES) - 1 else [])
    sax.tick_params(length=2.5, pad=1.5)
    d1_label(SPEC_X0 + SPEC_W, Y(b["k"] + 0.10), " = %s" % ex["d1"]["display"], ha="right")
    if kind == "rejected":
        text(SPEC_X0 + SPEC_W, Y(b["k"] + 0.22), "floor %s" % FLOOR["display"], size=FSS, color=MUTED, ha="right")
    if row == 0:
        text(0.0, Y(b["k"] - 0.03), "K, cosine", size=FSS, color=MUTED)
        text(SPEC_X0 + SPEC_W / 2, Y(b["k"] - 0.03), "eigenvalues of K, sum 1", size=FSS, color=MUTED,
             ha="center")
    else:
        # the colour bar, once, under the lower K: same ramp and limits as both heatmaps
        cax = axes_in(0.0, Y(b["k"] + KS + CB_D + CB_H), KS, CB_H)
        cax.imshow(np.linspace(K_LIM[0], K_LIM[1], 64)[None, :], cmap=RAMP, vmin=K_LIM[0], vmax=K_LIM[1],
                   interpolation="none", aspect="auto")
        cax.set_xticks([])
        cax.set_yticks([])
        for sp in cax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.5)
            sp.set_color(RULE)
        yb = Y(b["k"] + KS + CB_D + CB_H + 0.095)
        text(0.0, yb, "%g" % K_LIM[0], size=FSS)
        text(KS / 2, yb, "cosine", size=FSS, color=MUTED, ha="center")
        text(KS, yb, "%g" % K_LIM[1], size=FSS, ha="right")
        sax.set_xlabel("eigenvalue rank", fontsize=FSS, labelpad=1.5)

fsave.save(fig, NAME, W, H)
print(vn.write_log(NAME))
