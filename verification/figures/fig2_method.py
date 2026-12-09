#!/usr/bin/env python3
"""Fig. 2 (Sec. 3, method): (a) evidence-conditional training views, (b) the single-pass VLM -> VDM access ladder.

  /usr/bin/python3 -B paper/figures/fig2_method.py
  -> paper/latex/fig/fig2_method.pdf (6.875 in wide), previews in paper/preview_pdf/figures/,
     inputs log paper/figures/logs/fig2_method_inputs.txt

A vector diagram drawn with matplotlib patches, lines and text through vdmfig, on one axes in inch coordinates. No
data is plotted. Printed numbers come from VERIFIED_NUMBERS ids (vn.display) or, where the method text fixes a design
value that has no id (the 3x3 + 0f view grid with its frame positions and loss weights, "0 parameters", "four
view-metadata scalars", Yes/No as L = 2), from vn.design with its source; the inputs log lists both. Terms follow
sec/3_method.tex.

(a) A schematic clip with the evidence span in its right half; the 3x3 grid (rows: temporal span, columns: sampling
    rate) and the 0f view. Each cell draws its frames on the clip's full time axis (16-frame base grid, frames at
    i/15 of the clip): a filled tick for a frame inside the span, a hollow tick otherwise (vdmfig.glyphs, shared
    with Fig. 4). Cells whose view hides the span are veiled grey; under the shared full-clip label the honest
    answer there is uncertainty (Yes/No ~0.5, Choice ~1/K), which the key states; the 0f cell says "prior".
(b) The shared single-pass path runs bottom to top (video view x + query q -> frozen VLM -> hidden state h -> candidate
    logits z -> output form: nominal softmax or cumulative ordinal gates). The three paradigms are rungs, top to
    bottom in order of increasing access, each level with the path stage it reads or changes: direct readout at the
    output, the post-hoc heads at z and h, KL-LoRA at the VLM's weights (orange adapters) with its KL tether to the
    LoRA-off reference.
"""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from vdmfig import glyphs, style, vn  # noqa: E402
from vdmfig import save as fsave  # noqa: E402

style.setup()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Arc, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

NAME = "fig2_method"
W, H = style.TEXT_W, 2.40
INK, MUTED, RULE, FILL = style.INK, style.MUTED, style.RULE, style.FILL
FS, FSS = style.FS, style.FS_SMALL
ORANGE = style.COLOR["kllora"]
VEIL = "#ebebeb"                                     # cells whose view hides the span

# ------------------------------------------------------------------------------------------------ numbers and design
SRC_GRID = ("sec/3_method.tex Sec. 3.2 (view grid, frame counts, loss weights); frame positions: "
            "vcdm_typed/views_grid.py GRID_VIEWS (16-frame base sequence)")
SPANS = ("full", "left", "right")
RATES = ("dense", "mid", "sparse")
POSITIONS = {("full", "dense"): tuple(range(16)), ("full", "mid"): tuple(range(0, 16, 2)),
             ("full", "sparse"): (0, 4, 8, 12), ("left", "dense"): tuple(range(8)), ("left", "mid"): (0, 2, 4, 6),
             ("left", "sparse"): (0, 4), ("right", "dense"): tuple(range(8, 16)), ("right", "mid"): (8, 10, 12, 14),
             ("right", "sparse"): (8, 12)}
for _k in sorted(POSITIONS):
    vn.design("views.%s.%s.positions" % _k, POSITIONS[_k], SRC_GRID)
WEIGHT = dict((s, vn.design("views.%s.weight" % s, w, SRC_GRID))
              for s, w in (("full", 1.0), ("left", 0.5), ("right", 0.5), ("none", 1.0)))
GRID_N = vn.design("views.base_frames", 16, SRC_GRID)
SPAN = vn.design("schematic.span_fraction", (9.5 / 15.0, 12.5 / 15.0),
                 "schematic choice: inside the right half (spec: e.g. 9.5-12 s of 15 s), both edges half a frame "
                 "from a base-grid frame (frames 10, 11, 12 inside); not printed")
P_YESNO = vn.design("targets.hidden_span.yesno", 0.5, "1/2 for a binary claim (spec); sec/3_method.tex Sec. 3.1")
P_CHOICE = vn.design("targets.hidden_span.choice",
                     "1/K (K options; 5 on NExT-QA, %d on the benchmark)" % vn.value("bench.choice.n_options"),
                     "printed as 1/K without a number (main-session ruling 2026-12-08): panel (a) shows training "
                     "views, whose Choice items are NExT-QA with 5 options (every item of vcdm_lora/data/"
                     "items_exp2_choice_nextqa_val.jsonl has 5), while the benchmark has bench.choice.n_options")
N_PARAM_DIRECT = vn.design("paradigms.direct.parameters", 0,
                           "sec/3_method.tex Sec. 3.3, Paradigm 1 (0 trainable parameters)")
N_SCALARS_A = vn.design("paradigms.headA.view_scalars", 4,
                        "sec/3_method.tex Sec. 3.3, 2b (four view-metadata scalars)")
L_YESNO = vn.design("forms.yesno.levels", 2, "sec/3_method.tex Sec. 3.1 (Binary Yes/No is the special case L = 2)")
PCA = vn.display("config.heads.pca_dims")

# ---------------------------------------------------------------------------------------------------------- helpers
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_axis_off()


def text(x, y, s, size=FS, weight="normal", color=INK, ha="left", va="baseline", **kw):
    return ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, **kw)


def rbox(x0, y0, w, h, fc="white", ec=RULE, lw=0.5, r=0.025, ls="-", z=1):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=%g" % r, fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=z))


def arrow(x0, y0, x1, y1, color=INK, lw=0.6, z=3):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=2.8,head_width=1.6",
                                 mutation_scale=1, lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=z,
                                 joinstyle="miter"))


def line(xs, ys, color=INK, lw=0.5, ls="-", z=2):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt", dash_capstyle="butt")


def lock(x, y, h, color=INK):
    """A padlock of height h (in) whose body's lower-left corner is at (x, y)."""
    bw, bh = 0.80 * h, 0.56 * h
    ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0,rounding_size=%g" % (0.10 * h), fc=color,
                                ec=color, lw=0.3, zorder=6))
    sw = 0.50 * h                                   # shackle: a half ring on two short legs
    ax.add_patch(Arc((x + bw / 2, y + bh + 0.10 * h), sw, 0.62 * h, theta1=0, theta2=180, color=color, lw=0.85,
                     zorder=6))
    for dx in (-sw / 2, sw / 2):
        line([x + bw / 2 + dx] * 2, [y + bh - 0.02 * h, y + bh + 0.10 * h], color=color, lw=0.85, z=6)
    ax.add_patch(Rectangle((x + bw / 2 - 0.05 * h, y + 0.13 * h), 0.10 * h, 0.24 * h, fc="white", ec="none",
                           zorder=7))
    return bw


def marker(x, y, ent, ms=4.2):
    ax.plot([x], [y], marker=style.MARKER[ent], ms=ms, color=style.COLOR[ent], mec=style.COLOR[ent], ls="none",
            zorder=5)


def frac_x(x0, w, f):
    return x0 + w * f


# ----------------------------------------------------------------------------------------------- (a) training views
LAB_X = 0.0
C0, CW, CG = 0.52, 0.70, 0.06                       # first cell x, cell width, gap between cells
COLS = [C0 + i * (CW + CG) for i in range(3)]
GRID_X1 = COLS[-1] + CW
WT_X = 3.00                                         # right edge of the weight column
TICK_PT = 5.5
TICK_IN = TICK_PT / 72.0

text(0.0, H - 0.12, "(a)", size=style.FS_PANEL, weight="semibold")
text(0.25, H - 0.12, "Training views", weight="semibold")

# the clip: thin bar, span bracket over a wash, the full-clip label
BAR_Y, BAR_H = 1.95, 0.045
bx0, bw = C0, GRID_X1 - C0
s0, s1 = frac_x(bx0, bw, SPAN[0]), frac_x(bx0, bw, SPAN[1])
rbox(bx0, BAR_Y, bw, BAR_H, fc="white", ec=INK, lw=0.5, r=0.012, z=3)
glyphs.evidence_span(ax, s0, s1, BAR_Y, BAR_Y + BAR_H, bracket_y=BAR_Y + BAR_H + 0.065, zorder=4)
line([bx0 + bw / 2] * 2, [BAR_Y - 0.03, BAR_Y], lw=0.5)
text((s0 + s1) / 2, BAR_Y + BAR_H + 0.10, "evidence span", size=FSS, ha="center")
text(LAB_X, BAR_Y - 0.005, "Clip")
text(bx0 + bw / 2, BAR_Y - 0.135, "all views share the full-clip label y", size=FSS, color=MUTED, ha="center")

HEAD_Y = 1.655
for i, r in enumerate(RATES):
    text(COLS[i] + CW / 2, HEAD_Y, r.capitalize(), weight="semibold", ha="center")
text(WT_X, HEAD_Y, "weight", size=FSS, color=MUTED, ha="right")

ROW_Y = {"full": 1.40, "left": 1.09, "right": 0.78, "none": 0.47}      # timeline baseline of each row
ROW_LAB = {"full": "Full", "left": "Left half", "right": "Right half", "none": "Text only"}
COVER = {"full": (0.0, 1.0), "left": (0.0, 0.5), "right": (0.5, 1.0), "none": (0.0, 0.0)}


def cell(x0, ty, span, rate):
    pos = POSITIONS[(span, rate)] if span != "none" else ()
    hidden = span in ("left", "none")
    c0, c1 = COVER[span]
    if hidden:                                       # veil: this view never shows the span
        rbox(x0 - 0.035, ty - 0.045, CW + 0.07, 0.235, fc=VEIL, ec="none", r=0.03, z=0)
    else:                                            # wash behind the frames that fall in the span
        glyphs.evidence_span(ax, frac_x(x0, CW, SPAN[0]), frac_x(x0, CW, SPAN[1]), ty, ty + TICK_IN + 0.012,
                             zorder=1)
    line([x0, x0 + CW], [ty, ty], color=RULE, lw=0.5, z=2)                    # the whole clip, faint
    if c1 > c0:
        line([frac_x(x0, CW, c0), frac_x(x0, CW, c1)], [ty, ty], color=INK, lw=0.8, z=3)   # the part it covers
    if pos:
        fr = [p / float(GRID_N - 1) for p in pos]
        glyphs.frame_ticks(ax, [frac_x(x0, CW, f) for f in fr], ty,
                           [SPAN[0] <= f <= SPAN[1] for f in fr], height_pt=TICK_PT)
    text(frac_x(x0, CW, c0), ty + 0.115, "%df" % len(pos), size=FSS)
    if span == "none":
        text(x0 + CW, ty + 0.115, "prior", size=FSS, ha="right")


for s in SPANS + ("none",):
    ty = ROW_Y[s]
    text(LAB_X, ty + 0.012, ROW_LAB[s])
    for i, r in enumerate(RATES if s != "none" else RATES[:1]):
        cell(COLS[i], ty, s, r)
    text(WT_X, ty + 0.012, "%.1f×" % WEIGHT[s], size=FSS, ha="right")

# key: the two frame glyphs and the veil, then what a hidden span implies under the shared full-clip label
KEY1, KEY2 = 0.205, 0.065
kx = LAB_X + 0.02
for inside, lab in ((True, "frame in span"), (False, "frame outside")):
    glyphs.frame_ticks(ax, [kx], KEY1 - 0.005, [inside], height_pt=TICK_PT)
    t = text(kx + 0.05, KEY1, lab, size=FSS)
    kx = t.get_window_extent(fig.canvas.get_renderer()).x1 / fig.dpi + 0.20
rbox(kx - 0.03, KEY1 - 0.025, 0.15, 0.115, fc=VEIL, ec="none", r=0.02, z=0)
text(kx + 0.17, KEY1, "span hidden", size=FSS)
text(LAB_X, KEY2, "span hidden → honest uncertainty: Yes/No ≈ %.1f, Choice ≈ 1/K" % P_YESNO, size=FSS)

# ---------------------------------------------------------------------------------------------- (b) access ladder
PX0, PX1 = 3.20, 4.59                               # shared path column
PXC = (PX0 + PX1) / 2
RX0, RX1 = 4.71, W - 0.005                          # rungs
MARK_DX, NAME_DX, DESC_DX = 0.07, 0.14, 0.875       # one description column for all rungs
DOT = (0, (1.0, 1.2))

text(PX0, H - 0.12, "(b)", size=style.FS_PANEL, weight="semibold")
text(PX0 + 0.25, H - 0.12, "Single-pass VLM → VDM access ladder", weight="semibold")

# Rungs, top to bottom in order of increasing access. Each path stage sits level with the rung line it feeds.
R1, R2, R3 = (1.77, 2.05), (1.02, 1.68), (0.35, 0.94)
Y_DIRECT = (R1[0] + R1[1]) / 2
Y_TEMP, Y_HEADA, Y_HEADD = 1.44, 1.30, 1.16          # marker centres of the three post-hoc heads
Y_KL, Y_TETHER = 0.80, 0.50
TXT_DY = 0.024                                       # baseline below a marker centre


def rung_box(y0, y1):
    rbox(RX0, y0, RX1 - RX0, y1 - y0, fc="white", ec=RULE, lw=0.5, r=0.03, z=1)


rung_box(*R1)
marker(RX0 + MARK_DX, Y_DIRECT, "direct")
text(RX0 + NAME_DX, Y_DIRECT - TXT_DY, "Direct readout", weight="semibold")
text(RX0 + DESC_DX, Y_DIRECT - TXT_DY, "reads z · %d parameters" % N_PARAM_DIRECT, size=FSS)

rung_box(*R2)
lock(RX0 + MARK_DX - 0.8 * 0.095 / 2, R2[1] - 0.135, 0.095)
text(RX0 + NAME_DX, R2[1] - 0.125, "Frozen VLM + post-hoc head", weight="semibold")
for ent, name, desc, yy in (("temp1", "1-Temp", "reads z", Y_TEMP),
                            ("headA", "View-Head", "z + %d view-metadata scalars" % N_SCALARS_A, Y_HEADA),
                            ("headD", "State-Head", "z + PCA-%s of h" % PCA, Y_HEADD)):
    marker(RX0 + MARK_DX, yy, ent)
    text(RX0 + NAME_DX, yy - TXT_DY, name)
    text(RX0 + DESC_DX, yy - TXT_DY, desc, size=FSS)

rung_box(*R3)
marker(RX0 + MARK_DX, Y_KL, "kllora")
text(RX0 + NAME_DX, Y_KL - TXT_DY, "KL-LoRA", weight="semibold")
text(RX0 + DESC_DX, Y_KL - TXT_DY, "low-rank adapters on the", size=FSS)
text(RX0 + DESC_DX, Y_KL - TXT_DY - 0.10, "language-model layers", size=FSS)
REF_X0, REF_W, REF_H = RX0 + 0.90, 0.95, 0.15
rbox(REF_X0, Y_TETHER - REF_H / 2, REF_W, REF_H, fc="white", ec=INK, lw=0.5, ls=(0, (2.0, 1.2)), r=0.02, z=2)
text(REF_X0 + REF_W / 2, Y_TETHER - 0.024, "LoRA-off reference", size=FSS, ha="center")
text(RX0 + 0.45, Y_TETHER + 0.04, "KL tether", size=FSS, ha="center")

# Path, bottom to top: inputs -> frozen VLM -> hidden state h -> candidate logits z -> output form.
IN_Y0, IN_H = 0.09, 0.15
cw1, cw2, cg = 0.66, 0.46, 0.08
cx1 = PXC - (cw1 + cw2 + cg) / 2
cx2 = cx1 + cw1 + cg
rbox(cx1, IN_Y0, cw1, IN_H, fc="white", ec=INK, lw=0.5, r=0.02)
text(cx1 + cw1 / 2, IN_Y0 + 0.048, "video view x", size=FSS, ha="center")
rbox(cx2, IN_Y0, cw2, IN_H, fc="white", ec=INK, lw=0.5, r=0.02)
text(cx2 + cw2 / 2, IN_Y0 + 0.048, "query q", size=FSS, ha="center")

VX0, VX1, VY0, VY1 = PX0 + 0.06, PX1 - 0.06, 0.40, 0.88
arrow(cx1 + cw1 / 2, IN_Y0 + IN_H, cx1 + cw1 / 2, VY0)
arrow(cx2 + cw2 / 2, IN_Y0 + IN_H, cx2 + cw2 / 2, VY0)
rbox(VX0, VY0, VX1 - VX0, VY1 - VY0, fc=FILL, ec=INK, lw=0.6, r=0.04, z=1)
LK_H, TITLE_W = 0.105, 0.569
gx = (VX0 + VX1) / 2 - (0.8 * LK_H + 0.05 + TITLE_W) / 2 - 0.03
lock(gx, 0.655, LK_H)
text(gx + 0.8 * LK_H + 0.05, 0.665, "Frozen VLM", weight="semibold")
text((VX0 + VX1) / 2 - 0.03, 0.50, "one forward pass", size=FSS, color=MUTED, ha="center")
AD_X, AD_S = VX1 - 0.075, 0.045                     # LoRA adapters (only KL-LoRA adds them)
for i in range(3):
    yc = Y_KL - i * 0.085
    ax.add_patch(Rectangle((AD_X, yc - AD_S / 2), AD_S, AD_S, fc=ORANGE, ec="none", zorder=4))
line([AD_X + AD_S, RX0], [Y_KL, Y_KL], color=ORANGE, lw=0.75)
line([VX1, REF_X0], [Y_TETHER, Y_TETHER], color=ORANGE, lw=0.9, ls=(0, (2.2, 1.4)))

H_BASE = Y_HEADD - TXT_DY - 0.005
text(PXC, H_BASE, "hidden state h", size=FSS, ha="center")
text(PXC, H_BASE - 0.085, "at the answer position", size=style.FS_MIN, color=MUTED, ha="center")
arrow(PXC, VY1, PXC, H_BASE - 0.11)
line([PXC + 0.34, RX0], [Y_HEADD, Y_HEADD], lw=0.5, ls=DOT)
Z_BASE = Y_TEMP - TXT_DY - 0.005
text(PXC, Z_BASE, "candidate logits z", size=FSS, ha="center")
arrow(PXC, H_BASE + 0.085, PXC, Z_BASE - 0.025)
line([PXC + 0.41, RX0], [Y_TEMP, Y_TEMP], lw=0.5, ls=DOT)

# output form: a box with the two head forms, each named with the structures it serves
OB0, OB1 = 1.605, 2.185
arrow(PXC, Z_BASE + 0.085, PXC, OB0)
rbox(PX0, OB0, PX1 - PX0, OB1 - OB0, fc="white", ec=INK, lw=0.6, r=0.04, z=1)
line([PX1, RX0], [Y_DIRECT, Y_DIRECT], lw=0.5, ls=DOT)
gx0, GW, GLYPH_H = PX0 + 0.06, 0.048, 0.11
TX = gx0 + 4 * GW + 0.045                           # text column right of the glyphs
bars = (0.58, 0.22, 0.12, 0.08)                     # probabilities of 4 options: they sum to 1
B0 = 1.99
for i, b in enumerate(bars):
    ax.add_patch(Rectangle((gx0 + i * GW, B0), 0.034, GLYPH_H * b / max(bars), fc=INK, ec="none", zorder=3))
line([gx0 - 0.008, gx0 + 4 * GW - 0.006], [B0, B0], lw=0.5)
text(TX, 2.07, "nominal softmax", size=FSS)
text(TX, 1.98, "Choice", size=FSS, color=MUTED)
gates = (0.92, 0.70, 0.42, 0.16)                    # P(level >= k), k = 2..5: non-increasing in k
G0 = 1.73
for i, g in enumerate(gates):
    line([gx0 + i * GW, gx0 + (i + 1) * GW], [G0 + GLYPH_H * g] * 2, lw=1.1)
    if i:
        line([gx0 + i * GW] * 2, [G0 + GLYPH_H * gates[i - 1], G0 + GLYPH_H * g], lw=0.5)
line([gx0 - 0.008, gx0 + 4 * GW + 0.006], [G0, G0], lw=0.5)
text(TX, 1.85, "cumulative ordinal gates", size=FSS)
text(TX, 1.76, "Score/Count", size=FSS, color=MUTED)
text(TX, 1.67, "Yes/No as L = %d" % L_YESNO, size=FSS, color=MUTED)

fsave.save(fig, NAME, W, H)
print(vn.write_log(NAME))
