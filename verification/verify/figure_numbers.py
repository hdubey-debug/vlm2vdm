"""Figure numbers, part 1 (SPEC_PHASE1_VERIFY.md §1-§3): promotion of the benchmark grid cells the figures plot, the
NExT-QA Yes/No direct readout at 8f and 4f, and the reliability / promise-vs-delivery data.

Writes out/figure_numbers.json (INTERFACE §1 entries), out/figdata/reliability_bench.json and
out/figdata/promise_bench.json; nothing is written unless every anchor holds.
  §1  Verbatim copies (same id, same fields, same status) of cells of out/bench_tables_grid.json and
      out/bench_checks_grid.json, from the explicit list of needed_ids() (structures x variants x cells x metrics,
      plus the Yes/No twin-pair cells per rung), each logged. An id another out/*_numbers.json input holds is skipped
      (checked against those files, not the merged VERIFIED_NUMBERS.json, so a rerun is idempotent). The oracle
      constant guess's cells the benchmark scripts did not define (mean_conf, ece_em, yes_rate, mean_expected,
      spearman, n_pred0) are declared undefined (INTERFACE 2.1: omit, do not invent); any other needed cell missing
      from both grids stops the script.
  §2  pub.yesno.nextqa.direct.{f8,f4}.{mean_conf,accuracy} from vcdm_lora/results/control_same_split/
      probs_exp1_noul.npz (p__raw, set test/nextqa), with public_numbers.py's own row selection. Anchors: the 16f and
      0f values re-derived by this code equal the existing public_numbers.json entries exactly, and every cell equals
      the stored per-view metrics of vcdm_typed/results/mass_nu_20261129/results_typed.json to 1e-12.
  §3  10 equal-width confidence bins (analyze.reliability_bins: bin k = [k/10, (k+1)/10), 1.0 in the last bin) of the
      benchmark's pooled 0f-16f rows per structure for the direct readout and every calibrated variant of the
      prediction files (1-Temp, per-view temperature, Head A, Head D, KL-LoRA, matched Head D; Score also the constant
      per-level head, the only per-level head the benchmark stored). Anchor: the ECE recomputed from the bins equals the
      stored
      bench.<s>.<v>.pool016.ece (1e-12). Promise vs delivery: the conf_ge_* cells (thresholds 0.5, 0.7, 0.8, 0.9 as
      stored) copied with their ids from the checks grid and the numbers files, no recomputation.
Run on a compute node:
  srun --partition=compute --exclude='compute[005-007]' -c 8 --mem=32G -t 90 \
       env PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B paper/verify/figure_numbers.py
"""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vn_common as vc  # noqa: E402
import phase1_common as pc  # noqa: E402

import numpy as np  # noqa: E402

import bench_common as bc  # noqa: E402   (film15_eval/eval_bench.py, vcdm_typed/eval_typed.py, read only)

et = bc.et
SCRIPT = "paper/verify/figure_numbers.py"
NUMBERS = "figure_numbers.json"
OWN = (NUMBERS,)

STRUCTS = ("yesno", "choice", "score")
VARIANTS = ("direct", "temp1", "headA", "headD", "kllora", "mheadD")
CELLS = ("f0", "f4", "f8", "f16", "f30", "pool016", "poolall")
RUNG_CELLS = ("f0", "f4", "f8", "f16", "f30")
METRICS = {"choice": ("bias", "mean_conf", "accuracy", "log_loss", "ece", "ece_em"),
           "yesno": ("yes_rate", "bias", "mean_conf", "accuracy", "log_loss", "ece", "ece_em"),
           "score": ("mean_expected", "spearman", "accuracy", "log_loss", "ece", "ece_em", "n_pred0")}
CONST_UNDEFINED = ("mean_conf", "ece_em", "yes_rate", "mean_expected", "spearman", "n_pred0")
TWINS = ("twins_true_higher.share", "twins_yes_both.share", "twins_no_both.share", "twins_both_right.share",
         "twins_ties.n_pairs")
# promise vs delivery (bench_checks.py C3): every variant and cell the checks grid may hold
PROMISE_VARIANTS = ("direct", "temp1", "pvtemp", "headA", "headD", "mheadD", "kllora", "perlevel")
PROMISE_THR = ("050", "070", "080", "090")
PROMISE_METRICS = ("n_rows", "share_rows", "accuracy", "mean_conf")
# reliability diagrams: the direct readout and every calibrated variant of preds_<structure>.npz (code alias; the
# per-level head Lc_s3 exists for Score only and is named as addendum_numbers.py names it)
RELIABILITY = ("raw", "T_global", "T_view", "A_s3", "D_s3", "E2_s3", "ctrl_D_s3", "Lc_s3")
RELIABILITY_TERM = {"Lc_s3": "constant per-level head (full-train fit)"}


def needed_ids():
    """(ordered id list, ids declared undefined): SPEC §1, enumerated explicitly (no globbing over the grids)."""
    ids, undefined = [], []
    for s in STRUCTS:
        for v in VARIANTS + ("const",):
            for c in CELLS:
                for m in METRICS[s]:
                    i = "bench.%s.%s.%s.%s" % (s, v, c, m)
                    ids.append(i)
                    if v == "const" and m in CONST_UNDEFINED:
                        undefined.append(i)
    for v in VARIANTS:
        for c in RUNG_CELLS:
            for t in TWINS:
                ids.append("bench.yesno.%s.%s.%s" % (v, c, t))
    return ids, undefined


def promise_ids():
    return ["bench.%s.%s.%s.conf_ge_%s.%s" % (s, v, c, thr, m) for s in STRUCTS for v in PROMISE_VARIANTS
            for c in CELLS for thr in PROMISE_THR for m in PROMISE_METRICS]


def ece_from_bins(bins):
    """The unified ECE from reliability bins: sum over bins of (n_b / N) |accuracy_b - mean confidence_b|."""
    n = sum(b["n"] for b in bins)
    return float(sum(b["n"] * abs(b["accuracy"] - b["mean_conf"]) for b in bins if b["n"]) / n)


def value_of(i, held, grid):
    if i in held:
        return held[i][1]
    if i in grid:
        return grid[i]
    raise pc.AnchorError("no file holds %s" % i)


# ---------------------------------------------------------------- §2 NExT-QA direct readout at 8f and 4f

def nextqa(held):
    import public_numbers as pn          # read only: its paths, set selection and cell names
    z = pn.load_npz(pn.NPZ_EXP1 % "noul")
    base = {k: z[k] for k in ("view", "set", "label")}
    p = np.asarray(z["p__raw"], dtype=np.float64)
    st = pn.load_json(pn.FULL["noul"])["types"]["noul"]["sets"]["test/nextqa"]["metrics"]["raw"]
    out, lines = [], []
    for cell in ("f16", "f0", "f8", "f4"):
        view = pn.CELL_VIEW[cell]
        m = pn.set_mask(base, "test/nextqa") & (base["view"] == view)
        rs = et.row_scores(p[m], base["label"][m], "noul")
        k, n = int(rs["correct"].sum()), int(m.sum())
        acc, conf = k / n, float(rs["conf"].mean())
        sv = st[view]
        pc.require(n == sv["n"] == 1200 and abs(acc - sv["accuracy"]) <= 1e-12 and
                   abs(conf - sv["mean_conf"]) <= 1e-12,
                   "NExT-QA %s: %d/%d, conf %.15f vs stored n %s acc %r conf %r" % (cell, k, n, conf, sv["n"],
                                                                                   sv["accuracy"], sv["mean_conf"]))
        if cell in ("f16", "f0"):          # SPEC §2 anchor: the existing entries, exactly
            ea = held["pub.yesno.nextqa.direct.%s.accuracy" % cell][1]
            ec = held["pub.yesno.nextqa.direct.%s.mean_conf" % cell][1]
            pc.require(ea["value"] == acc and ea["k"] == k and ea["n"] == n and ec["value"] == conf,
                       "NExT-QA %s re-derived %r/%r differs from the stored entries %r/%r" % (
                           cell, acc, conf, ea["value"], ec["value"]))
            lines.append("anchor NExT-QA %s: %d/%d = %r, mean conf %r equal the public_numbers.json entries "
                         "exactly" % (cell, k, n, acc, conf))
            continue
        keys = "p__raw rows of set test/nextqa, view %s (%d items)" % (view, n)
        src = vc.rel(pn.path(pn.NPZ_EXP1 % "noul"))
        note = ("same rows and code as the existing 16f and 0f entries (re-derived exactly); equals the stored "
                "types.noul.sets.test/nextqa.metrics.raw.%s of %s to 1e-12" % (view, pn.FULL["noul"]))
        out.append(vc.entry("pub.yesno.nextqa.direct.%s.mean_conf" % cell, conf,
                            "direct readout, Yes/No, NExT-QA test, %s, mean top-label confidence" % pn.CELL_TERM[cell],
                            src, keys, "mean over rows of max(p(yes), p(no))", "measured", "§1.6", SCRIPT, n=n,
                            note=note))
        out.append(vc.entry("pub.yesno.nextqa.direct.%s.accuracy" % cell, acc,
                            "direct readout, Yes/No, NExT-QA test, %s, accuracy" % pn.CELL_TERM[cell], src, keys,
                            "share of rows whose decision (eval_typed.decisions: the more probable answer, a tie to "
                            "yes) is the label", "measured", "§1.6", SCRIPT, n=n, k=k, note=note))
        lines.append("NExT-QA %s: %d/%d = %r, mean conf %r (stored %s metrics equal)" % (cell, k, n, acc, conf, view))
    return out, lines


# ---------------------------------------------------------------- §3 reliability and promise vs delivery

def reliability(held, grid):
    out = {"definition": "10 equal-width bins of the top-label confidence on [0, 1] (bin k = [k/10, (k+1)/10), "
                         "1.0 in the last bin; analyze.reliability_bins, the unified ECE's binning); per bin: count, "
                         "mean confidence, accuracy (decision eval_typed.decisions)",
           "rows": "500-clip benchmark, pooled 0f-16f (the four trained rungs: 16f, 8f, 4f, 0f), every item",
           "source": "film15_eval/results/preds_<structure>.npz (p__<variant>)",
           "anchor": "ECE from the bins equals the stored bench.<structure>.<variant>.pool016.ece to 1e-12",
           "structures": {}}
    lines = []
    for t in bc.TYPES:
        d, p = bc.load_preds(t)
        y = np.asarray(d["label"], dtype=int)
        rows = np.isin(d["view"], bc.TRAINED)
        s = bc.STRUCT[t]
        out["structures"][s] = {}
        for code in RELIABILITY:
            if code not in p:
                pc.require(code == "Lc_s3" and t != "score", "%s: no predictions %s" % (s, code))
                continue
            v = bc.VAR_ID[code]
            pv = np.asarray(p[code], dtype=np.float64)[rows]
            pc.require(np.isfinite(pv).all(), "%s %s: non-finite probabilities in the pooled rows" % (s, v))
            rs = et.row_scores(pv, y[rows], t)
            bins = et.analyze.reliability_bins(rs["conf"], rs["correct"], 10)
            e_bins = ece_from_bins(bins)
            sid = "bench.%s.%s.pool016.ece" % (s, v)
            st = value_of(sid, held, grid)
            pc.require(abs(e_bins - st["value"]) <= 1e-12 and st["n"] in (None, int(rows.sum())),
                       "%s: ECE from the bins %r vs stored %r (n %d vs %s)" % (sid, e_bins, st["value"],
                                                                              rows.sum(), st["n"]))
            out["structures"][s][v] = {"variant_term": RELIABILITY_TERM.get(code, bc.VAR_TERM[code]), "ece_id": sid,
                                       "ece_stored": st["value"],
                                       "ece_from_bins": e_bins, "n_rows": int(rows.sum()), "bins": bins}
            lines.append("anchor %s: ECE from bins %.15f = stored %.15f (%d rows)" % (sid, e_bins, st["value"],
                                                                                  rows.sum()))
    return out, lines


def promise(held, grid):
    ids = promise_ids()
    listed = set(ids)
    stray = sorted(i for i in list(grid) + list(held) if ".conf_ge_" in i and i not in listed)
    pc.require(not stray, "conf_ge cells outside the explicit list (would be dropped): %s" % stray[:5])
    cells = []
    for i in ids:
        if i in grid:
            e, where = grid[i], "bench_checks_grid.json"
        elif i in held:
            e, where = held[i][1], held[i][0]
        else:
            continue
        _, s, v, c, thr, m = i.split(".")
        cells.append({"id": i, "structure": s, "variant": v, "cell": c, "threshold": int(thr[-3:]) / 100.0,
                      "metric": m, "value": e["value"], "n": e["n"], "k": e["k"],
                      "in_vn": where != "bench_checks_grid.json", "file": where})
    out = {"definition": "rows whose top-label confidence is >= the threshold (bench_checks.py C3): count, share of "
                         "the cell's rows, accuracy among them, mean confidence among them; copied with their ids, "
                         "no recomputation",
           "source": "out/bench_checks_grid.json and out/*_numbers.json (in_vn = an id VERIFIED_NUMBERS holds)",
           "n_cells": len(cells), "n_in_vn": sum(1 for x in cells if x["in_vn"]), "cells": cells}
    return out, ["promise vs delivery: %d cells copied (%d of them VN ids)" % (len(cells), out["n_in_vn"])]


def main():
    pc.log("figure_numbers: start")
    grid = pc.load_grids()
    held = pc.other_numbers(OWN)
    pc.log("grids %d cells; other numbers files %d ids" % (len(grid), len(held)))
    ids, undefined = needed_ids()
    promoted, plines = pc.promote(ids, grid, held, undefined)
    for x in plines:
        print("  " + x)
    pc.log("§1: %d needed ids: %d promoted, %d held elsewhere, %d undefined" % (
        len(ids), len(promoted), sum(1 for x in plines if "held by" in x), sum(1 for x in plines if "undefined" in x)))
    nq, nlines = nextqa(held)
    rel, rlines = reliability(held, grid)
    prom, mlines = promise(held, grid)
    for x in nlines + rlines + mlines:
        pc.log(x)
    entries = promoted + nq
    written = pc.write_all(NUMBERS, entries, figdata=[("reliability_bench.json", rel), ("promise_bench.json", prom)])
    for w in written:
        pc.log("wrote %s" % vc.rel(w))
    pc.log("figure_numbers: %d entries (%d promoted, %d new)" % (len(entries), len(promoted), len(nq)))


if __name__ == "__main__":
    pc.run_main(main)
