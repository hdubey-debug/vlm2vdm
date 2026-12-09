#!/usr/bin/env python3
"""Fig. S3 (supplement): three benchmark clips, c050, c372 and c252 (chosen by the main session), with items verbatim.

  /usr/bin/python3 -B paper/figures/figS3_gallery.py
  -> paper/latex/fig/suppl/figS3_gallery.pdf (6.875 in wide), previews in paper/preview_pdf/figures/,
     inputs log paper/figures/logs/figS3_gallery_inputs.txt

No model output and no genre tag appear. Per clip, sources logged with their sha256 (vn.source):
  - Caption: record.setting of benchmark/main/records/<clip>.json, verbatim up to the cut. The spec's rule (cut at the
    first colon) has nothing to cut on: no setting contains a colon. Fig. 4's implemented rule is used unchanged, so
    the sibling figures agree: a setting that does not fit one line is cut after the last comma that fits, then
    ", ..." (else at the first colon, then "...").
  - Strip: the 8f view, i.e. positions 0, 2, ..., 14 of the evaluation's 16-frame cache (the frames the model saw at
    8f), centred on their t_rel_s on a 0-15 s axis; drawn at 300 dpi of their printed size, no tone change.
  - Crop (coordinator rule 2026-12-08, no source logo may remain): rowmean = mean intensity per row over the 8 stills
    shown; r0 = end of the leading run of rows with rowmean < 12, b = start of the trailing run; rows
    [r0, min(b, floor(0.85 H))) kept at full width for every still of the clip (vdmfig_suppl.logo_crop, asserted
    equal to vdmfig.thumbs.crop_rows on the same stills; logged per clip with vn.design).
  - Top corners (coordinator rule extension, 2026-12-08; one crop per figure): if any still shows a top-corner logo,
    every still also loses the top band, r0 = max(r0, ceil(0.10 H)) (logo_crop(..., top_band=True), asserted equal to
    thumbs.crop_rows(..., top_band=True)). Checked on the per-pixel median of each clip's 8 cropped stills (all four
    corners at 4x) and on every still's corners (also high-passed): no top-left logo anywhere; one faint text-like
    mark in the c252 still at 10 s (top right, rows 24-48, within 4 grey levels, block-aligned, absent at the same
    place in the plain-sky frames at 0-2 s). It may be a compression artifact, but its strokes are lighter than the
    sky around them, as the source logos are, so it is treated as a logo and the band is applied to every still.
  - Gold: the evidence span of the clip's local Yes/No twin pair (wash and bracket), the span the first card is about.
  - Cards, verbatim from benchmark/release/film15/data/items.jsonl: the local Yes/No twin pair (lowest item id; both
    claims share pair id and span, are local, and have opposite answers: asserted); one Choice item, the local one with
    the lowest id (each clip has one; asserted local, and the card says "local"); one Score/Count item (c050: c050-S01,
    the count-0 item named by the spec, answer asserted 0; c372 and c252 have one Score item each). The correct
    option has a filled marker and semibold text (no colour cue).
"""
import json
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import vdmfig_suppl as su  # noqa: E402
from vdmfig import glyphs, style, thumbs, vn  # noqa: E402

plt = su.setup()
import math  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

NAME = "figS3_gallery"
W = style.TEXT_W
INK, MUTED, RULE, FS, FSS = su.INK, su.MUTED, su.RULE, su.FS, su.FSS
CLIPS = ("c050", "c372", "c252")
SCORE_PICK = {"c050": "c050-S01"}
POS8 = vn.design("rungs.8f.positions", tuple(range(0, 16, 2)), "film15_eval/views_bench.py VIEWS (full_m, n16)")
TOP_BAND = vn.design("stills.top_band", True,
                      "coordinator rule 2026-12-08 (top-corner logo, one crop per figure): a faint text-like mark, "
                      "lighter than the sky around it, top right of the c252 still at 10 s; band applied to every still")


def kind(it):
    """Y (Yes/No), C (Choice) or S (Score/Count): the letter after the clip id in the item id."""
    return {"N": "Y", "C": "C", "S": "S"}[it["item_id"].split("-")[1][0]]


# ------------------------------------------------------------------------------------------------------- sources
items_path = vn.source("benchmark/release/film15/data/items.jsonl",
                       "items of c050, c372, c252: text, options, answer, scope, evidence span, pair id")
BY_CLIP = dict((c, []) for c in CLIPS)
with open(items_path) as f:
    for ln in f:
        it = json.loads(ln)
        if it["item_id"].split("-")[0] in BY_CLIP:
            BY_CLIP[it["item_id"].split("-")[0]].append(it)

DATA = {}
for c in CLIPS:
    its = sorted(BY_CLIP[c], key=lambda i: i["item_id"])
    yes_local = [i for i in its if kind(i) == "Y" and i["scope"] == "local"]
    pair = [i for i in yes_local if i["pair_id"] == yes_local[0]["pair_id"]]
    assert len(pair) == 2 and pair[0]["evidence_span"] == pair[1]["evidence_span"], c
    assert sorted(i["answer"] for i in pair) == ["no", "yes"], c
    choice = [i for i in its if kind(i) == "C" and i["scope"] == "local"][0]
    if c in SCORE_PICK:
        score = [i for i in its if i["item_id"] == SCORE_PICK[c]][0]
    else:
        score_all = [i for i in its if kind(i) == "S"]
        assert len(score_all) == 1, (c, len(score_all))
        score = score_all[0]
    assert score["scope"] == "global" and [float(v) for v in score["evidence_span"]] == [0.0, 15.0], c
    with open(vn.source("benchmark/main/records/%s.json" % c, "record.setting (scene caption)")) as f:
        setting = json.load(f)["record"]["setting"]
    with open(vn.source("film15_eval/frames/n16/film15/%s.json" % c, "t_rel_s of the 16-frame cache")) as f:
        t16 = [float(t) for t in json.load(f)["t_rel_s"]]
    frames = np.load(vn.source("film15_eval/frames/n16/film15/%s.npy" % c, "the 16 frames the model saw (stills)"))
    assert frames.shape[0] == len(t16) == 16 and frames.dtype == np.uint8
    stills = frames[list(POS8)]
    crop = su.logo_crop(stills, top_band=TOP_BAND)
    assert tuple(crop) == tuple(thumbs.crop_rows(stills, top_band=TOP_BAND)), (c, crop)
    vn.design("stills.%s.crop_rows" % c, tuple(int(r) for r in crop),
              "coordinator crop rule 2026-12-08 (no source logo): vdmfig_suppl.logo_crop over the 8 stills shown, "
              "top_band=%s" % TOP_BAND)
    DATA[c] = dict(pair=pair, choice=choice, score=score, setting=setting, times=[t16[p] for p in POS8],
                   stills=stills[:, crop[0]:crop[1]])
assert int(DATA["c050"]["score"]["answer"]) == 0
CLIP_END = 15.0

# ------------------------------------------------------------------------------------------------------- canvas
fig = plt.figure(figsize=(W, 6.0))             # provisional height: set once the cards are wrapped
ax = fig.add_axes([0, 0, 1, 1])
ax.set_axis_off()
REND = fig.canvas.get_renderer()


def text(x, y, s, size=FS, weight="normal", color=INK, ha="left", va="baseline", **kw):
    return ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, **kw)


def width_in(s, size=FS, weight="normal"):
    t = text(0, 0, s, size=size, weight=weight)
    w = t.get_window_extent(REND).width / fig.dpi
    t.remove()
    return w


def wrap(s, width, size=FS, weight="normal"):
    lines, cur = [], ""
    for word in s.split():
        trial = (cur + " " + word).strip()
        if cur and width_in(trial, size, weight) > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + ([cur] if cur else [])


def line(xs, ys, color=INK, lw=0.5, ls="-", z=2):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")


# --------------------------------------------------------------------- cards (as in Fig. 4: offsets below the top)
CARD_GAP = 0.09
INSET = 0.005                                  # keeps the outer card borders (0.5 pt) wholly on the page
CARD_W = (W - 2 * INSET - 2 * CARD_GAP - 2.80 - 1.80, 2.80, 1.80)
PAD, LH, HEAD, BODY, DESC = 0.07, 0.11, 0.13, 0.27, 0.03
OPT_KEY, OPT_TEXT = 0.09, 0.21


class Card(object):
    def __init__(self, x0, w, title, sub):
        self.x0, self.w = x0, w
        tw = width_in(title, FS, "semibold")
        assert tw + 0.07 + width_in(sub, FSS) <= w - 2 * PAD, (title, sub)
        self.ops = [("text", HEAD, x0 + PAD, title, dict(weight="semibold")),
                    ("text", HEAD, x0 + PAD + tw + 0.07, sub, dict(size=FSS, color=MUTED))]
        self.d = BODY - LH

    def para(self, s, x_off=0.0, right=0.0, weight="normal", gap=0.0):
        d0 = self.d + LH + gap
        for j, ln in enumerate(wrap(s, self.w - 2 * PAD - x_off - right, FS, weight)):
            self.ops.append(("text", d0 + j * LH, self.x0 + PAD + x_off, ln, dict(weight=weight)))
            self.d = d0 + j * LH
        return d0

    def options(self, entries, gap):
        for i, (key, body, correct) in enumerate(entries):
            wt = "semibold" if correct else "normal"
            d0 = self.para(body, x_off=OPT_TEXT, weight=wt, gap=gap if i == 0 else 0.008)
            self.ops.append(("marker", d0, self.x0 + PAD + 0.03, None, dict(filled=correct)))
            self.ops.append(("text", d0, self.x0 + PAD + OPT_KEY, key, dict(weight=wt)))

    def depth(self):
        return self.d + DESC + PAD


def fmt_span(it):
    a, b = it["evidence_span"]
    return "%.1f–%.1f s" % (a, b)


CX = [INSET, INSET + CARD_W[0] + CARD_GAP, INSET + CARD_W[0] + CARD_W[1] + 2 * CARD_GAP]
ANS_W = 0.22
for c in CLIPS:
    d = DATA[c]
    pair, cq, sq = d["pair"], d["choice"], d["score"]
    c1 = Card(CX[0], CARD_W[0], "Yes/No twin pair", "%s · span %s" % (pair[0]["scope"], fmt_span(pair[0])))
    for k, it in enumerate(pair):
        d0 = c1.para(it["prompt_text"], right=ANS_W, gap=0.05 if k else 0.0)
        c1.ops.append(("text", d0, CX[0] + CARD_W[0] - PAD, it["answer"], dict(weight="semibold", ha="right")))
    c2 = Card(CX[1], CARD_W[1], "Choice", "%s · span %s" % (cq["scope"], fmt_span(cq)))
    c2.para(cq["prompt_text"])
    c2.options([(k, cq["options"][k], k == cq["answer"]) for k in sorted(cq["options"])], gap=0.04)
    c3 = Card(CX[2], CARD_W[2], "Score/Count", "%s · whole %g s" % (sq["scope"], CLIP_END))
    c3.para(sq["prompt_text"])
    c3.options([(k, sq["options"][k], int(k) == int(sq["answer"])) for k in sorted(sq["options"], key=int)],
               gap=0.04)
    d["cards"] = (c1, c2, c3)

# ------------------------------------------------------------------------- vertical layout (inches below the top)
LAB_X = 0.24                                   # right edge of the row label; the caption starts just after it
AX0, AX1 = 0.62, 6.70                          # x of 0 s and of 15 s
TW = 0.70                                      # still width; its height follows the clip's cropped frame
D_CAP, D_BR, D_STRIP = 0.10, 0.205, 0.25
BLOCK_GAP = 0.20
tops, d_top = {}, 0.02
for c in CLIPS:
    d = DATA[c]
    d["TH"] = TW * d["stills"].shape[1] / d["stills"].shape[2]
    d["D_AXIS"] = D_STRIP + d["TH"] + 0.045
    d["D_CARD"] = d["D_AXIS"] + 0.17
    tops[c] = d_top
    d_top += d["D_CARD"] + max(k.depth() for k in d["cards"]) + BLOCK_GAP
H = math.ceil((d_top - BLOCK_GAP + 0.02) * 100.0) / 100.0
fig.set_size_inches(W, H)
ax.set_xlim(0, W)
ax.set_ylim(0, H)


def X(t):
    return AX0 + (AX1 - AX0) * t / CLIP_END


avail = W - (LAB_X + 0.02)
for n, c in enumerate(CLIPS):
    d = DATA[c]
    top = tops[c]

    def Y(dd):
        return H - top - dd

    if n:                                      # a hairline between clips
        line([0.0, W], [Y(-BLOCK_GAP / 2.0)] * 2, color=RULE, lw=0.35, ls=(0, (1.5, 1.5)))
    cut = d["setting"]
    if width_in(cut, FS) > avail:              # Fig. 4's rule: after the last comma that fits, else the first colon
        fits = [s for s in (",".join(cut.split(",")[:k]) + ", …" for k in range(1, cut.count(",") + 1))
                if width_in(s, FS) <= avail]
        cut = fits[-1] if fits else cut.split(":", 1)[0].rstrip() + "…"
        assert width_in(cut, FS) <= avail, cut
    d["caption_cut"] = cut
    text(0.0, Y(D_CAP), c, size=FSS, color=MUTED)
    text(LAB_X + 0.02, Y(D_CAP), cut)

    s0, s1 = (float(v) for v in d["pair"][0]["evidence_span"])
    glyphs.evidence_span(ax, X(s0), X(s1), Y(d["D_AXIS"]), Y(D_BR + 0.03), bracket_y=Y(D_BR), zorder=0)
    lab_w = width_in("Yes/No pair", FSS)
    # the label's bottom edge (its descenders) stays 0.025 in clear of the stills below
    if X(s1) + 0.06 + lab_w <= W:
        text(X(s1) + 0.06, Y(D_STRIP - 0.025), "Yes/No pair", size=FSS, va="bottom")
    else:
        text(X(s0) - 0.06, Y(D_STRIP - 0.025), "Yes/No pair", size=FSS, ha="right", va="bottom")

    th = d["TH"]
    for i, t in enumerate(d["times"]):
        thumbs.thumbnail(ax, d["stills"][i], (X(t) - TW / 2, X(t) + TW / 2, Y(D_STRIP + th), Y(D_STRIP)), zorder=2)
    text(LAB_X, Y(D_STRIP + th / 2.0) - 0.025, "8f", ha="right")

    ya = Y(d["D_AXIS"])
    line([AX0, AX1], [ya, ya], lw=0.5)
    for t in range(0, int(CLIP_END) + 1):
        line([X(t)] * 2, [ya, ya - (0.035 if t % 5 == 0 else 0.02)], lw=0.5)
    for t in range(0, int(CLIP_END) + 1, 5):
        text(X(t), ya - 0.11, "%d s" % t if t == int(CLIP_END) else "%d" % t, size=FSS, ha="center")

    card_top = Y(d["D_CARD"])
    depth = max(k.depth() for k in d["cards"])
    for k in d["cards"]:
        ax.add_patch(FancyBboxPatch((k.x0, card_top - depth), k.w, depth, boxstyle="round,pad=0,rounding_size=0.03",
                                    fc="white", ec=RULE, lw=0.5, zorder=1))
        for kd, dd, xx, s, kw in k.ops:
            if kd == "text":
                text(xx, card_top - dd, s, **kw)
            else:
                ax.plot([xx], [card_top - dd + 0.024], marker="o", ms=3.4, mfc=INK if kw["filled"] else "white",
                        mec=INK, mew=0.6, ls="none", zorder=3)

su.finish(fig, NAME, W, H, extra_log=[("captions as printed (cut rule of Fig. 4)",
                                       ["%s: %s" % (c, DATA[c]["caption_cut"]) for c in CLIPS]),
                                      ("items shown", ["%s: %s, %s (%s), %s" % (c, ", ".join(i["item_id"] for i in
                                                       DATA[c]["pair"]), DATA[c]["choice"]["item_id"],
                                                       DATA[c]["choice"]["scope"], DATA[c]["score"]["item_id"])
                                                       for c in CLIPS])])
