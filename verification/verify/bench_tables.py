#!/usr/bin/env python3
"""Part A (Table 3, §5.3) and part B (§5.4 benchmark evidence diagnostic) of the 500-clip benchmark numbers. CPU only.

  cd <project root>
  srun --partition=compute --exclude='compute[005-007]' -c 8 --mem=32G -t 90 \
       env PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B paper/verify/bench_tables.py > paper/verify/logs/<name>.log 2>&1

Steps (each stops loudly through an anchor; a stopped part does not stop the others)
  1. Inputs: film15_eval/results/preds_<type>.npz (per-row probabilities of every variant, rows sorted by key), the
     run A rows (frozen_heads.read_rows: t_rel_s per row), the bench item files (eval_bench.load_items, which validates
     every item) and each clip's source fps (eval_bench.clip_fps). Scope, evidence span, fps and the hit flag are
     recomputed from rows plus items with eval_bench.evidence_fields and must equal the npz columns.
  2. Exact reproduction (anchor C1): eval_bench.evaluate_type, the scorer's own code (metrics, equal-mass ECE, 1,000
     clip resamples with seed 0, worst-rung ECE, paired differences, evidence block, Score by level), compared value
     by value with results.json types.<type>: bitwise, no tolerance. e2_check and slope_info are passed through.
  3. Post hoc metrics on the same resamples (eval_bench.point_and_draws with bench_common.extra_metrics): the unified
     ECE (eval_typed.ece: top label, 10 equal-width bins) with its interval, the Yes/No yes-rate, and the worst-rung
     ECE in both definitions (eval_bench.worst_rung, whose equal-mass output step 2 reproduces bitwise).
  4. The oracle constant guess: the label shares of the test items, fixed (no interval), scored by eval_bench.metrics.
  5. Entries: Table 3's frozen ids (INTERFACE §2.1), the §5.3 claims (each printed range split into a minimum and a
     maximum entry that name their cells), the pre-registered KL-LoRA minus matched Head D differences. The rest of
     the grid goes to out/bench_tables_grid.json.
  6. Part B: the stored evidence block (reproduced in step 2) plus local - global and hit - miss differences of
     accuracy and mean confidence per variant: difference of resample-weighted means on eval_bench's paired clip
     resamples (the formula of film15_eval/report/supplementary_stats.py (b)), checked against that stored table.
"""
import json
import os
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_common as bc  # noqa: E402

np, eb, et, fh = bc.np, bc.eb, bc.et, bc.fh
import analyze  # noqa: E402   vlm2vcdm (read only; on sys.path through vcdm_typed.heads_typed)

# results.json was written by ladder_v2.write_json: json.dump(analyze.clean(obj), indent=1); the reproduction must go
# through the same analyze module
assert analyze.__file__.endswith(os.path.join("vlm2vcdm", "analyze.py")), analyze.__file__

SCRIPT = "bench_tables"
SRC = {t: "film15_eval/results/preds_%s.npz" % t for t in bc.TYPES}
RES_SRC = "film15_eval/results/results.json"
SUPP_MD = os.path.join(bc.FILM, "report", "supplementary_stats.md")
STATE = {}
MEASURED, POSTHOC = "measured", "post hoc"
STORED = {"noul": ("accuracy", "mean_conf", "bias", "ece", "log_loss", "brier", "auroc"),
          "choice": ("accuracy", "mean_conf", "bias", "ece", "log_loss", "brier"),
          "score": ("accuracy", "mean_conf", "bias", "ece", "log_loss", "rps", "mae", "spearman")}
MURPHY = ("murphy_unc", "murphy_res", "murphy_rel", "murphy_residual", "murphy_score")
METRIC_TERM = {"accuracy": "accuracy", "log_loss": "log loss", "ece": "ECE (equal-width bins)",
               "ece_em": "ECE (equal-mass bins)", "bias": "signed bias (mean confidence minus accuracy)",
               "mean_conf": "mean confidence", "brier": "Brier score", "auroc": "AUROC",
               "mae": "MAE of the expected count", "spearman": "Spearman correlation of the expected count",
               "rps": "ranked probability score", "yes_rate": "yes-rate (share of rows decided Yes)",
               "murphy_unc": "Murphy uncertainty", "murphy_res": "Murphy resolution", "murphy_rel": "Murphy reliability",
               "murphy_residual": "Murphy binning residual", "murphy_score": "score the Murphy terms decompose"}
RECIPE = {
    "accuracy": "share of rows whose decision (most probable candidate, a tie to the later one; eval_typed.decisions) "
                "is the label",
    "log_loss": "mean of -log p(label), p clipped at 1e-12 (eval_typed.row_scores)",
    "ece": "eval_typed.ece: top-label confidence in 10 equal-width bins on [0, 1] (1.0 in the last), sum of bin share "
           "x |accuracy - mean confidence|",
    "ece_em": "eval_bench.adaptive_ece: rows sorted by confidence (stable), 10 equal-mass bins (np.array_split sizes), "
              "sum of bin share x |accuracy - mean confidence|",
    "bias": "mean top-label confidence minus accuracy",
    "mean_conf": "mean top-label probability",
    "brier": "Yes/No (p(yes) - y)^2; Choice sum over options (p_i - 1[i = label])^2 (eval_typed.row_scores)",
    "auroc": "p(yes) ranked against the label, ties count half (eval_typed.auroc)",
    "mae": "mean |E - label|, E = sum_l l p(l) over levels 0-4",
    "spearman": "Spearman(E, label), average ranks (eval_typed.spearman)",
    "rps": "eval_typed.rps: sum over k of (F_k - O_k)^2, unnormalised",
    "yes_rate": "share of rows whose decision is yes (eval_typed.decisions: p(yes) >= p(no), a tie is yes)",
}
for _m in MURPHY:
    RECIPE[_m] = "eval_bench.murphy on 10 equal-mass bins (Yes/No p(yes); Choice top label; Score the 4 events " \
                 "level >= k summed)"
SECTION_MAIN = "Table 3; §5.3"
X30 = "extrapolated at 30f: this head reads n_frames/16, which is 1.875 at 30f, outside training"


# ---------------------------------------------------------------- helpers

def term(t, v, c, metric):
    return "%s, %s, 500-clip benchmark, %s, %s" % (bc.VAR_TERM[v], bc.STRUCT_TERM[t], bc.CELL_TERM[c],
                                                  METRIC_TERM[metric])


def mid(t, v, c, metric):
    return "bench.%s.%s.%s.%s" % (bc.STRUCT[t], bc.VAR_ID[v], bc.CELL_ID[c], metric)


def x30_note(t, v, c):
    return X30 if (v in fh.USES_RECORD[t] and c in ("v30", "all_rungs")) else ""


def flatten(x, path=""):
    """{path: leaf} of a JSON tree (an empty dict or list is a leaf)."""
    if isinstance(x, dict) and x:
        out = {}
        for k, v in x.items():
            out.update(flatten(v, path + "/" + k))
        return out
    if isinstance(x, list) and x:
        out = {}
        for i, v in enumerate(x):
            out.update(flatten(v, "%s[%d]" % (path, i)))
        return out
    return {path: x}


def compare(mine, stored):
    """(leaves compared, mismatches [(path, mine, stored)]): exact equality leaf by leaf (a float must be the same
    float; a missing leaf on either side is a mismatch)."""
    a, b = flatten(mine), flatten(stored)
    miss = "<missing>"
    bad = [(k, a.get(k, miss), b.get(k, miss)) for k in sorted(set(a) | set(b))
           if k not in a or k not in b or a[k] != b[k] or type(a[k]) is not type(b[k])]
    return len(set(a) | set(b)), bad


def max_abs(bad):
    out = 0.0
    for _, a, b in bad:
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            out = max(out, abs(a - b))
    return out


# ---------------------------------------------------------------- step 1: inputs

def load_inputs(col):
    R = bc.load_results()
    items = eb.load_items(bc.ITEMS_DIR)
    fps = eb.clip_fps(items)
    rows, info = fh.read_rows(bc.RUN_A)
    col.require("inputs", "run A rows", len(rows) == eb.EXPECTED_ROWS and info["torn_lines"] == 0,
                "%d rows (expected %d), %d torn lines" % (len(rows), eb.EXPECTED_ROWS, info["torn_lines"]))
    by = eb.by_type(rows)
    for t in bc.TYPES:
        d, p = bc.load_preds(t)
        rt, _ = by[t]
        col.require("inputs", "%s: run A rows = npz rows (keys and order)" % t,
                    [r["key"] for r in rt] == d["key"].tolist(), "%d rows" % len(rt))
        lab = all(int(r["label"]) == int(y) == int(items[r["item_id"]]["label"]) for r, y in zip(rt, d["label"]))
        col.require("inputs", "%s: labels of run A rows = npz = item files" % t, lab, "%d rows" % len(rt))
        ev = eb.evidence_fields(rt, items, fps)
        same = {"scope": np.array_equal(ev["scope"], d["scope"]), "hit": np.array_equal(ev["hit"], d["hit"]),
                "span": np.array_equal(ev["span"], d["evidence_span"]), "fps": np.array_equal(ev["fps"], d["fps"])}
        col.require("B", "%s: scope, span, fps and hit recomputed from run A rows + items (eval_bench.evidence_fields) "
                         "= the npz columns" % t, all(same.values()), str(same))
        STATE[t] = {"d": d, "p": p, "ev": ev, "stored": R["types"][t], "rows": rt}
    STATE["_items"] = items


# ---------------------------------------------------------------- step 2: exact reproduction

def reproduce(col):
    failed = []
    for t in bc.TYPES:
        S = STATE[t]
        d = S["d"]
        inp = {"d": {"label": d["label"], "view": d["view"], "video_id": d["video_id"], "item_id": d["item_id"]},
               "p": S["p"], "evidence": S["ev"], "e2_check": S["stored"]["e2_check"],
               "slope_info": S["stored"]["slope_info"]}
        res = eb.evaluate_type(t, inp, eb.N_BOOT, eb.BOOT_SEED, bc.log)
        mine = json.loads(json.dumps(analyze.clean(res)))
        S["res"] = mine
        skip = ("e2_check", "slope_info")            # inputs passed through from the stored file, not recomputed
        stored = {k: v for k, v in S["stored"].items() if k not in skip}
        mine_c = {k: v for k, v in mine.items() if k not in skip}
        n, bad = compare(mine_c, stored)
        n_ece = sum(1 for k in flatten(stored) if "ece" in k)
        ece_bad = [b for b in bad if "ece" in b[0]]
        S["n_leaves"] = (n, n_ece)
        ok_ece = col.anchor("C1", "%s: the scorer's stored equal-mass ECE values (points, CIs, worst-rung, "
                                  "differences, evidence cells) reproduced bitwise" % t, not ece_bad,
                            "%d ECE leaves compared, %d differ%s" % (
                                n_ece, len(ece_bad), (" (first %s, max |d| %.3g)" % (ece_bad[0][0], max_abs(ece_bad)))
                                if ece_bad else ""))
        ok_all = col.anchor("A", "%s: every stored value of results.json types.%s reproduced bitwise (metrics + "
                                 "CIs, worst-rung, differences, evidence, by-level)" % (t, t), not bad,
                            "%d leaves compared, %d differ%s" % (n, len(bad), (" (first %s: %r vs %r; max |d| %.3g)"
                                                                              % (bad[0] + (max_abs(bad),)))
                                                                  if bad else ""))
        if not (ok_ece and ok_all):
            failed.append(t)
    if failed:
        raise bc.AnchorFailure("the stored benchmark results are not reproduced for %s" % failed)


# ---------------------------------------------------------------- step 3: post hoc metrics on the same resamples

def post_hoc(col):
    for t in bc.TYPES:
        S = STATE[t]
        d, p = S["d"], S["p"]
        y, view, clip = d["label"].astype(int), d["view"], d["video_id"]
        variants = list(fh.VARIANTS[t])
        cells = eb.cell_rows(view)
        defined = {v: {c: bool(len(r)) and bool(np.isfinite(p[v][r]).all()) for c, r in cells.items()}
                   for v in variants}
        vidx, counts = et.boot_counts(clip, eb.N_BOOT, eb.BOOT_SEED)
        pts, drs = eb.point_and_draws(t, p, y, cells, defined, vidx, counts, bc.extra_metrics)
        S["x"] = eb.with_ci(pts, drs)
        S["xp"], S["xd"] = pts, drs       # kept for paired equal-width ECE differences
        S["xw"] = {}
        for pool, rungs in (("all_rungs", bc.RUNGS), ("trained_rungs", bc.TRAINED)):
            w = eb.worst_rung(pts, drs, variants, rungs)
            S["xw"][pool] = {v: (None if x is None else {k: val for k, val in x.items() if k != "_draws"})
                             for v, x in w.items()}
        S.update(cells=cells, defined=defined, vidx=vidx, counts=counts, y=y)
        # correctness counts per variant and cell (the k of each accuracy share) and decided-yes counts
        S["k"] = {}
        for v in variants:
            dec = et.decisions(np.where(np.isfinite(p[v]), p[v], 0.0))
            S["k"][v] = {c: (int((dec[r] == y[r]).sum()), int((dec[r] == 1).sum())) for c, r in cells.items()}
        col.anchor("A", "%s: equal-width ECE computed for every defined variant x cell" % t,
                   all(S["x"][v][c] is not None for v in variants for c in cells if defined[v][c]),
                   "%d variants x %d cells" % (len(variants), len(cells)))


# ---------------------------------------------------------------- step 4: the oracle constant guess

def constant(col):
    for t in bc.TYPES:
        S = STATE[t]
        d, y = S["d"], S["y"]
        K = S["p"]["raw"].shape[1]
        once = d["view"] == "full_d"
        q = np.bincount(y[once], minlength=K) / float(once.sum())
        same = all(np.array_equal(np.bincount(y[d["view"] == v], minlength=K) / float((d["view"] == v).sum()), q)
                   for v in bc.RUNGS)
        col.require("A", "%s: the label shares are the same on every rung (same items)" % t, same,
                    "shares %s" % np.round(q, 6).tolist())
        P = np.tile(q, (len(y), 1))
        S["const_q"] = q
        S["const"] = {c: dict(eb.metrics(t, P[r], y[r]), **bc.extra_metrics(t, P[r], y[r]))
                      for c, r in S["cells"].items()}
        S["const_k"] = {c: int((et.decisions(P[r]) == y[r]).sum()) for c, r in S["cells"].items()}


# ---------------------------------------------------------------- step 5: entries

def frozen_ids():
    ids = set()
    for s in ("yesno", "choice", "score"):
        for v in ("const", "direct", "temp1", "headA", "headD", "kllora"):
            ids |= {"bench.%s.%s.pool016.%s" % (s, v, m) for m in ("log_loss", "ece", "bias", "accuracy")}
            ids |= {"bench.%s.%s.f30.%s" % (s, v, m) for m in ("log_loss", "ece", "accuracy")}
            ids.add("bench.%s.%s.worst016.ece" % (s, v))
        ids.add("bench.%s.mheadD.pool016.log_loss" % s)
    for v in ("const", "direct", "temp1", "headA", "headD", "kllora"):
        ids |= {"bench.yesno.%s.pool016.auroc" % v, "bench.yesno.%s.pool016.yes_rate" % v,
                "bench.score.%s.pool016.spearman" % v, "bench.score.%s.pool016.mae" % v}
    return ids


FROZEN = frozen_ids()
COMPANIONS = {"bench.%s.%s.%s.ece_em" % (s, bc.VAR_ID[v], c) for s in ("yesno", "choice", "score")
              for v in bc.TABLE3 for c in ("pool016", "f30", "worst016")}
SUPPORT = set()     # ids promoted to the numbers file because a §5.3 / §5.4 claim rests on them
CLAIM_IDS = []      # range / best-of entries, listed in the report
LOCATE = []         # (claim, cells whose rounded value equals the tree's), listed in the report


def cell_value(t, v, c, metric):
    """(point, ci95 or None, n rows, k or None) of one metric of one cell (stored metrics, or the post hoc ones)."""
    S = STATE[t]
    n = int(len(S["cells"][c]))
    if metric in ("ece", "yes_rate"):
        blk = S["x"][v][c]
        b = None if blk is None else blk.get(metric)
    else:
        blk = S["res"]["metrics"][v][c]
        b = None if blk is None else blk.get("ece" if metric == "ece_em" else metric)
    if b is None or b["point"] is None:
        return None
    k = None
    if metric == "accuracy":
        k = S["k"][v][c][0]
    elif metric == "yes_rate":
        k = S["k"][v][c][1]
    ci = b["ci95"] if b["ci95"] and b["ci95"][0] is not None else None
    return b["point"], ci, n, k


def add_cell(col, t, v, c, metric, note="", force_numbers=False):
    i = mid(t, v, c, metric)
    if i in col.ids:                  # already emitted (Table 3 before the grid)
        return None
    got = cell_value(t, v, c, metric)
    if got is None:
        return None
    pt, ci, n, k = got
    status = POSTHOC if metric in ("ece", "yes_rate") else MEASURED
    stored_key = "ece" if metric == "ece_em" else metric
    src_keys = "p__%s; %s; %s" % (v, ("views " + ", ".join(bc.TRAINED)) if c == "trained_rungs" else
                                  ("all views" if c == "all_rungs" else "view " + c),
                                  ("results.json types.%s.metrics.%s.%s.%s" % (t, v, c, stored_key))
                                  if metric not in ("ece", "yes_rate") else "recomputed (post hoc)")
    notes = [x for x in (x30_note(t, v, c), note) if x]
    if metric not in ("ece", "yes_rate"):
        notes.append("reproduced bitwise from the npz with eval_bench.evaluate_type (point and CI)")
    grid = not (force_numbers or i in FROZEN or i in COMPANIONS or i in bc.TREE or i in SUPPORT)
    return col.add(i, pt, term(t, v, c, metric), RECIPE[metric], status, SECTION_MAIN, SRC[t], grid=grid,
                   n=n, k=k, ci95=ci, ci_unit="clip" if ci else None, source_keys=src_keys, note="; ".join(notes))


def worst_entry(col, t, v, pool, which):
    S = STATE[t]
    w = (S["xw"] if which == "ece" else S["res"]["worst_rung_ece"])[pool].get(v)
    if w is None:
        return None
    c = "worst016" if pool == "trained_rungs" else "worstall"
    i = "bench.%s.%s.%s.%s" % (bc.STRUCT[t], bc.VAR_ID[v], c, which)
    if i in col.ids:
        return None
    rungs = "the four trained rungs (16f, 8f, 4f, 0f)" if pool == "trained_rungs" else "all five rungs"
    defn = "equal-width" if which == "ece" else "equal-mass"
    note = "largest at %s" % bc.SHORT[w["rung"]]
    if pool == "all_rungs" and v in fh.USES_RECORD[t]:
        note += "; " + X30
    grid = not (i in FROZEN or i in COMPANIONS or i in bc.TREE)
    return col.add(i, w["point"], "%s, %s, 500-clip benchmark, worst-rung ECE (%s bins) over %s" % (
        bc.VAR_TERM[v], bc.STRUCT_TERM[t], defn, rungs), "largest %s ECE over %s; CI = 2.5/97.5 percentiles of the "
        "per-resample maximum (eval_bench.worst_rung)" % (defn, rungs), POSTHOC if which == "ece" else MEASURED,
        SECTION_MAIN, SRC[t], grid=grid, ci95=w["ci95"], ci_unit="clip", source_keys="p__%s; worst over %s" % (
            v, ", ".join(bc.TRAINED if pool == "trained_rungs" else bc.RUNGS)), note=note)


def const_entries(col):
    for t in bc.TYPES:
        S = STATE[t]
        q = S["const_q"]
        shares = ", ".join("%d: %.6f" % (i, x) for i, x in enumerate(q))
        for c in ("trained_rungs", "v30", "full_d", "full_m", "full_s", "none", "all_rungs"):
            m = S["const"][c]                 # eval_bench.metrics, with "ece" replaced by the equal-width ECE
            n = int(len(S["cells"][c]))
            # INTERFACE §2.1: log loss always, other metrics only where defined. Left out: the yes-rate (0.5/0.5 is a
            # tie on every row, so it would only report the tie rule) and Spearman (a constant has no ranking).
            metrics = [("log_loss", m["log_loss"], None), ("accuracy", m["accuracy"], S["const_k"][c]),
                       ("ece", m["ece"], None), ("bias", m["bias"], None)]
            if t == "noul":
                metrics += [("brier", m["brier"], None), ("auroc", m["auroc"], None)]
            elif t == "choice":
                metrics.append(("brier", m["brier"], None))
            else:
                metrics += [("rps", m["rps"], None), ("mae", m["mae"], None)]
            for metric, val, k in metrics:
                i = mid(t, "const", c, metric)
                note = "label shares of the %d test items (%s), the same on every rung; fixed, so no interval" % (
                    n // (5 if c == "all_rungs" else 4 if c == "trained_rungs" else 1), shares)
                if metric in ("ece", "bias"):
                    note += "; 0 by construction (every row states the largest share, which is the accuracy); " \
                            "the value shows floating-point error only"
                if metric == "accuracy":
                    note += "; decision = most probable label, a tie to the later one (Yes/No: 0.5/0.5 is decided " \
                            "yes; either tie rule gives 0.5 because the labels are balanced)"
                if metric == "auroc":
                    note += "; a constant ranks no row above another, every pair is a tie and counts half"
                grid = not (i in FROZEN or i in bc.TREE or c == "trained_rungs" or c == "v30")
                col.add(i, val, "%s, %s, 500-clip benchmark, %s, %s" % (
                    bc.VAR_TERM["const"], bc.STRUCT_TERM[t], bc.CELL_TERM[c], METRIC_TERM[metric]),
                    "every row gets the label shares of the test items as its probabilities; then " + RECIPE[metric],
                    POSTHOC, "Table 3; §4.4", SRC[t], grid=grid, n=n, k=k,
                    source_keys="label of view full_d rows (each item once)", note=note)
        # the worst-rung ECE of a constant: equal on every rung
        wr = max(bc.extra_metrics(t, np.tile(q, (len(S["cells"][r]), 1)), S["y"][S["cells"][r]])["ece"]
                 for r in bc.TRAINED)
        col.add("bench.%s.const.worst016.ece" % bc.STRUCT[t], wr, "%s, %s, 500-clip benchmark, worst-rung ECE "
                "(equal-width bins) over the four trained rungs" % (bc.VAR_TERM["const"], bc.STRUCT_TERM[t]),
                "largest equal-width ECE of the constant forecast over 16f, 8f, 4f, 0f", POSTHOC, "Table 3",
                SRC[t], note="0 by construction; floating-point error only")


def grid_entries(col):
    for t in bc.TYPES:
        S = STATE[t]
        for v in fh.VARIANTS[t]:
            for c in list(bc.RUNGS) + ["trained_rungs", "all_rungs"]:
                for metric in ("accuracy", "log_loss", "ece", "ece_em", "bias", "mean_conf") + \
                        {"noul": ("brier", "auroc", "yes_rate"), "choice": ("brier",),
                         "score": ("rps", "mae", "spearman")}[t]:
                    add_cell(col, t, v, c, metric)
                if c == "trained_rungs":
                    for metric in MURPHY:
                        add_cell(col, t, v, c, metric)
            for pool in ("trained_rungs", "all_rungs"):
                worst_entry(col, t, v, pool, "ece")
                worst_entry(col, t, v, pool, "ece_em")
        for c in ("trained_rungs", "v30"):
            col.add("bench.%s.%s.n_rows" % (bc.STRUCT[t], bc.CELL_ID[c]), int(len(S["cells"][c])),
                    "%s, 500-clip benchmark, %s, rows (item x rung)" % (bc.STRUCT_TERM[t], bc.CELL_TERM[c]),
                    "rows of the cell in the npz", MEASURED, "Table 3", SRC[t],
                    note="%d clips" % len(set(S["d"]["video_id"][S["cells"][c]].tolist())))
        # differences stored by the scorer (paired clip resamples)
        dif = S["res"]["differences"]
        for name, block in dif.items():
            a, b = name.split("_minus_")
            pre = a == "E2_s3" and b == "ctrl_D_s3"
            for c in list(bc.RUNGS) + ["trained_rungs", "all_rungs"]:
                blk = block.get(c)
                if not blk:
                    continue
                for metric in ("log_loss", "accuracy", "ece", "auroc"):
                    x = blk.get(metric)
                    if not x or x["point"] is None:
                        continue
                    metric_id = "ece_em" if metric == "ece" else metric
                    i = "bench.%s.%s_minus_%s.%s.%s" % (bc.STRUCT[t], bc.VAR_ID[a], bc.VAR_ID[b], bc.CELL_ID[c],
                                                        metric_id)
                    numbers = (pre and c in ("trained_rungs", "v30") and metric in ("log_loss", "accuracy",
                                                                                     "ece")) or i in SUPPORT
                    col.add(i, x["point"], "%s minus %s, %s, 500-clip benchmark, %s, %s difference" % (
                        bc.VAR_TERM[a], bc.VAR_TERM[b], bc.STRUCT_TERM[t], bc.CELL_TERM[c], METRIC_TERM[metric_id]),
                        "paired difference on the same rows; CI from the same 1,000 clip resamples for both variants "
                        "(eval_bench.differences)", MEASURED, SECTION_MAIN, SRC[t],
                        grid=not numbers, ci95=x["ci95"], ci_unit="clip",
                        source_keys="results.json types.%s.differences.%s.%s.%s" % (t, name, c, metric),
                        note=("the pre-registered comparison: film15_eval/INTERFACE.md §7 fixed this difference and "
                              "its clip bootstrap before any benchmark row existed (the value is measured); " if pre
                              else "comparison fixed in film15_eval/INTERFACE.md §7 (E2 - control D_s3, D_s3 - A_s3, "
                              "each variant - raw); ") + "reproduced bitwise with eval_bench.evaluate_type")
                # the same paired difference for the unified (equal-width) ECE, on the same resamples (post hoc)
                pa, pb = S["xp"][a][c], S["xp"][b][c]
                if pa is None or pb is None or pa["ece"] is None or pb["ece"] is None:
                    continue
                i = "bench.%s.%s_minus_%s.%s.ece" % (bc.STRUCT[t], bc.VAR_ID[a], bc.VAR_ID[b], bc.CELL_ID[c])
                ci = eb.interval(S["xd"][a][c]["ece"] - S["xd"][b][c]["ece"])
                numbers = (pre and c in ("trained_rungs", "v30")) or i in SUPPORT
                col.add(i, pa["ece"] - pb["ece"], "%s minus %s, %s, 500-clip benchmark, %s, %s difference" % (
                    bc.VAR_TERM[a], bc.VAR_TERM[b], bc.STRUCT_TERM[t], bc.CELL_TERM[c], METRIC_TERM["ece"]),
                    "paired difference of the equal-width ECE (eval_typed.ece) on the same rows; CI from eval_bench's "
                    "1,000 clip resamples (seed 0), the same for both variants", POSTHOC, SECTION_MAIN, SRC[t],
                    grid=not numbers, ci95=ci if ci[0] is not None else None,
                    ci_unit="clip" if ci[0] is not None else None,
                    source_keys="p__%s, p__%s; %s" % (a, b, c), note="the unified ECE was chosen after the run")


def range_entry(col, i, values, metric_term, t_term, recipe, status, section, src, fmt_note, ci=None, pick="min",
                points=False):
    """One endpoint of a range: values {label: (value, ci or None)}; pick min or max; the note lists every value."""
    flat = {k: v[0] for k, v in values.items()}
    (lo_k, lo), (hi_k, hi) = bc.extremes(flat)
    k_, v_ = (lo_k, lo) if pick == "min" else (hi_k, hi)
    ci_ = values[k_][1]
    listing = "; ".join("%s %s" % (k, fmt_note(v)) for k, v in sorted(flat.items(), key=lambda kv: kv[1]))
    CLAIM_IDS.append(i)
    return col.add(i, v_, "%s of %s over %s (%s)" % ("minimum" if pick == "min" else "maximum", metric_term, t_term,
                                                    k_), recipe, status, section, src, ci95=ci_,
                   ci_unit="clip" if ci_ else None, note="endpoint: %s; all values: %s" % (k_, listing))


def claims(col):
    """§5.3 claims that are not single Table 3 cells: ranges, best variants, per-rung differences."""
    f3 = lambda x: "%.4f" % x  # noqa: E731
    sg = lambda x: bc.signed(x, 4)  # noqa: E731
    # raw pooled ECE range over structures (equal-width)
    vals = {bc.STRUCT_TERM[t]: (STATE[t]["x"]["raw"]["trained_rungs"]["ece"]["point"],
                                STATE[t]["x"]["raw"]["trained_rungs"]["ece"]["ci95"]) for t in bc.TYPES}
    for pick in ("min", "max"):
        range_entry(col, "bench.allstruct.direct.pool016.ece_%s" % pick, vals, "the direct readout's pooled 0f-16f ECE "
                    "(equal-width bins)", "Yes/No, Choice and Score", RECIPE["ece"], POSTHOC, "§5.3",
                    "film15_eval/results/preds_{noul,choice,score}.npz", f3, pick=pick)
    # Choice: learned heads' pooled ECE; bias at 4f and at 16f-30f
    t = "choice"
    S = STATE[t]
    vals = {bc.VAR_TERM[v]: (S["x"][v]["trained_rungs"]["ece"]["point"], S["x"][v]["trained_rungs"]["ece"]["ci95"])
            for v in bc.LEARNED}
    other = "matched Head D %.4f" % S["x"]["ctrl_D_s3"]["trained_rungs"]["ece"]["point"]
    for pick in ("min", "max"):
        e = range_entry(col, "bench.choice.learned.pool016.ece_%s" % pick, vals, "pooled 0f-16f Choice ECE "
                        "(equal-width bins)", "Head A, Head D and KL-LoRA", RECIPE["ece"], POSTHOC, "§5.3", SRC[t], f3,
                        pick=pick)
        e["note"] += "; not in the set: " + other
    for cellset, cid, label in ((("full_s",), "f4", "4f"), (("full_d", "v30"), "f16f30", "16f and 30f")):
        vals = {}
        for v in bc.LEARNED:
            for c in cellset:
                b = S["res"]["metrics"][v][c]["bias"]
                vals["%s, %s" % (bc.VAR_TERM[v], bc.SHORT[c])] = (b["point"], b["ci95"])
        for pick in ("min", "max"):
            e = range_entry(col, "bench.choice.learned.%s.bias_%s" % (cid, pick), vals, "Choice signed bias at %s"
                            % label, "Head A, Head D and KL-LoRA", RECIPE["bias"], MEASURED, "§5.3", SRC[t], sg,
                            pick=pick)
            if "30f" in e["note"]:
                e["note"] += "; Head A and Head D read n_frames/16 at 30f (1.875, outside training)"
            mh = ", ".join("%s %s" % (bc.SHORT[c], sg(S["res"]["metrics"]["ctrl_D_s3"][c]["bias"]["point"]))
                           for c in cellset)
            e["note"] += "; not in the set: matched Head D " + mh
        for v in bc.LEARNED + ("ctrl_D_s3",):
            for c in cellset:
                SUPPORT.add(mid(t, v, c, "bias"))
    # Yes/No
    t = "noul"
    S = STATE[t]
    dif = S["res"]["differences"]["E2_s3_minus_raw"]
    vals = {bc.SHORT[c]: (dif[c]["auroc"]["point"], dif[c]["auroc"]["ci95"]) for c in bc.RUNGS}
    for c in bc.RUNGS:
        SUPPORT.add("bench.yesno.kllora_minus_direct.%s.auroc" % bc.CELL_ID[c])
    for pick in ("min", "max"):
        e = range_entry(col, "bench.yesno.kllora_minus_direct.rungs.auroc_%s" % pick, vals, "KL-LoRA minus direct "
                        "readout AUROC", "the five rungs", "per-rung paired AUROC difference (eval_bench.differences)",
                        MEASURED, "§5.3", SRC[t], sg, pick=pick)
        lo_all = min(x[1][0] for x in vals.values())
        e["note"] += "; every rung's CI lower bound > 0: %s (smallest lower bound %+.4f)" % (lo_all > 0, lo_all)
    for which, varset, cells_, cid in (("learned", bc.LEARNED, ("v30", "full_d", "full_m", "full_s"), "f4f30"),
                                       ("learnedm", bc.LEARNED + ("ctrl_D_s3",), ("v30", "full_d", "full_m",
                                                                                 "full_s"), "f4f30"),
                                       ("learned", bc.LEARNED, bc.RUNGS, "allrungs")):
        vals = {"%s, %s" % (bc.VAR_TERM[v], bc.SHORT[c]): (S["x"][v][c]["yes_rate"]["point"],
                                                          S["x"][v][c]["yes_rate"]["ci95"])
                for v in varset for c in cells_}
        heads = ", ".join(bc.VAR_TERM[v] for v in varset)
        for pick in ("min", "max"):
            e = range_entry(col, "bench.yesno.%s.%s.yes_rate_%s" % (which, cid, pick), vals, "Yes/No yes-rate",
                            "%s at %s" % (heads, ", ".join(bc.SHORT[c] for c in cells_)), RECIPE["yes_rate"], POSTHOC,
                            "§5.3", SRC[t], f3, pick=pick)
            e["note"] += "; labels are 957 yes / 957 no"
        for v in varset:
            for c in cells_:
                SUPPORT.add(mid(t, v, c, "yes_rate"))
    # Yes/No: lowest worst-rung ECE and lowest pooled log loss
    for setname, varset in (("best_table3", bc.TABLE3), ("best_any", tuple(fh.VARIANTS[t]))):
        for which in ("ece", "ece_em"):
            src_w = S["xw"] if which == "ece" else S["res"]["worst_rung_ece"]
            vals = {bc.VAR_TERM[v]: (src_w["trained_rungs"][v]["point"], src_w["trained_rungs"][v]["ci95"])
                    for v in varset if src_w["trained_rungs"].get(v)}
            range_entry(col, "bench.yesno.%s.worst016.%s" % (setname, which), vals, "Yes/No worst-rung ECE (%s bins, "
                        "16f/8f/4f/0f)" % ("equal-width" if which == "ece" else "equal-mass"),
                        "Table 3 variants" if setname == "best_table3" else "every benchmark variant",
                        "smallest worst-rung ECE", POSTHOC if which == "ece" else MEASURED, "§5.3", SRC[t], f3)
        vals = {bc.VAR_TERM[v]: (S["res"]["metrics"][v]["trained_rungs"]["log_loss"]["point"],
                                 S["res"]["metrics"][v]["trained_rungs"]["log_loss"]["ci95"]) for v in varset}
        range_entry(col, "bench.yesno.%s.pool016.log_loss" % setname, vals, "Yes/No pooled 0f-16f log loss",
                    "Table 3 variants" if setname == "best_table3" else "every benchmark variant",
                    "smallest pooled log loss", MEASURED, "§5.3", SRC[t], f3)
    # Score: best pooled, best at 16f, any variant below the constant at any cell
    t = "score"
    S = STATE[t]
    const = S["const"]["trained_rungs"]["log_loss"]
    for setname, varset in (("best_table3", bc.TABLE3), ("best_any", tuple(fh.VARIANTS[t]))):
        for c in ("trained_rungs", "full_d", "v30", "full_m", "full_s", "none"):
            vals = {bc.VAR_TERM[v]: (S["res"]["metrics"][v][c]["log_loss"]["point"],
                                     S["res"]["metrics"][v][c]["log_loss"]["ci95"])
                    for v in varset if S["res"]["metrics"][v][c] is not None}
            e = range_entry(col, "bench.score.%s.%s.log_loss" % (setname, bc.CELL_ID[c]), vals, "Score log loss at "
                            "%s" % bc.CELL_TERM[c], "Table 3 variants" if setname == "best_table3" else
                            "every benchmark variant (per-view temperature and per-level head included)",
                            "smallest log loss in the cell", MEASURED, "§5.3", SRC[t], f3)
            e["note"] += "; oracle constant guess %.4f" % const
    cells_all = {}
    for v in fh.VARIANTS[t]:
        for c in list(bc.RUNGS) + ["trained_rungs", "all_rungs"]:
            m = S["res"]["metrics"][v][c]
            if m is not None:
                cells_all["%s, %s" % (bc.VAR_TERM[v], bc.SHORT[c])] = (m["log_loss"]["point"], m["log_loss"]["ci95"])
    e = range_entry(col, "bench.score.best_any.anycell.log_loss", cells_all, "Score log loss", "every variant x "
                    "every rung and pool (%d cells)" % len(cells_all), "smallest log loss over all cells", MEASURED,
                    "§5.3", SRC[t], f3)
    below = sorted(k for k, v in cells_all.items() if v[0] < const)
    e["note"] += "; oracle constant guess %.6f; cells below it: %s" % (const, below or "none")
    col.add("bench.score.cells_below_const.n_cells", len(below), "number of (variant, rung or pool) cells whose Score "
            "log loss is below the oracle constant guess (any variant, any rung)", "count of cells with log loss < "
            "the constant's %.6f, over %d cells (all variants incl. per-view temperature and the per-level head)" % (
                const, len(cells_all)), POSTHOC, "§5.3", SRC[t], note="cells below: %s" % (below or "none"))
    CLAIM_IDS.append("bench.score.cells_below_const.n_cells")
    locate()


def locate():
    """Which cells print as the tree's numbers whose cell the tree does not name (every variant, rung and pool)."""
    asks = (("Yes/No KL-LoRA accuracy 0.595", "noul", ("E2_s3",), "accuracy", "0.595"),
            ("Yes/No direct readout accuracy 0.613", "noul", ("raw",), "accuracy", "0.613"),
            ("Yes/No direct readout log loss 0.83", "noul", ("raw",), "log_loss", "0.83"),
            ("Yes/No direct readout log loss 0.98", "noul", ("raw",), "log_loss", "0.98"),
            ("Score 1-Temp log loss 1.365", "score", ("T_global",), "log_loss", "1.365"),
            ("Score log loss 1.365, any variant", "score", tuple(fh.VARIANTS["score"]), "log_loss", "1.365"),
            ("Score direct readout accuracy 0.431", "score", ("raw",), "accuracy", "0.431"),
            ("Score direct readout accuracy 0.355", "score", ("raw",), "accuracy", "0.355"))
    for label, t, vs, metric, printed in asks:
        hits = []
        for v in vs:
            for c in list(bc.RUNGS) + ["trained_rungs", "all_rungs"]:
                got = cell_value(t, v, c, metric)
                if got is not None and bc.printed_match(got[0], printed):
                    hits.append("%s %s (%.5f)" % (bc.VAR_TERM[v], bc.SHORT[c], got[0]))
        LOCATE.append((label, hits))


def table3_entries(col):
    for t in bc.TYPES:
        for v in bc.TABLE3:
            for c, metrics in (("trained_rungs", ("log_loss", "ece", "ece_em", "bias", "accuracy")),
                               ("v30", ("log_loss", "ece", "ece_em", "accuracy"))):
                for m in metrics:
                    add_cell(col, t, v, c, m)
            if t == "noul":
                add_cell(col, t, v, "trained_rungs", "auroc")
                add_cell(col, t, v, "trained_rungs", "yes_rate")
            if t == "score":
                add_cell(col, t, v, "trained_rungs", "spearman")
                add_cell(col, t, v, "trained_rungs", "mae")
        add_cell(col, t, "ctrl_D_s3", "trained_rungs", "log_loss",
                 note="the pre-registered same-split control of KL-LoRA")
    # remaining tree-cited single cells
    for i in bc.TREE:
        if bc.TREE[i][2] != SCRIPT:
            continue
        m = re.match(r"^bench\.(yesno|choice|score)\.(direct|temp1|headA|headD|kllora|mheadD|pvtemp)\."
                     r"(f30|f16|f8|f4|f0|pool016|poolall)\.([a-z_]+)$", i)
        if m:
            t = {"yesno": "noul", "choice": "choice", "score": "score"}[m.group(1)]
            v = {b: a for a, b in bc.VAR_ID.items()}[m.group(2)]
            c = {b: a for a, b in bc.CELL_ID.items()}[m.group(3)]
            if not any(e["id"] == i for e in col.entries):
                add_cell(col, t, v, c, m.group(4))


# ---------------------------------------------------------------- part B: evidence diagnostic

def supp_fmt(point, draws):
    """film15_eval/report/supplementary_stats.py fmt(): sign, 3 decimals, CI from nanpercentile, * if CI excludes 0."""
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    s = lambda v: ("+" if v >= 0 else "−") + "%.3f" % abs(v)  # noqa: E731
    return "%s [%s, %s]%s" % (s(point), s(lo), s(hi), "" if lo <= 0 <= hi else " *")


def parse_supp():
    """{type: {variant: [6 cells]}} of supplementary_stats.md (b) tables."""
    with open(SUPP_MD) as f:
        text = f.read()
    out = {}
    for t in ("noul", "choice"):
        sec = text.split("## %s\n" % t, 1)[1].split("\n## ", 1)[0]
        tab = sec.split("### (b) evidence differences", 1)[1]
        rows = {}
        for line in tab.splitlines():
            parts = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(parts) == 7 and parts[0] in fh.VARIANTS[t]:
                rows[parts[0]] = parts[1:]
        out[t] = rows
    return out


def evidence(col):
    supp = parse_supp()
    specs = (("hit_minus_miss", "full_s"), ("local_minus_global", "full_m"), ("local_minus_global", "full_s"),
             ("hit_minus_miss", "full_m"))
    tables = {}
    for t in ("noul", "choice"):
        S = STATE[t]
        d, p, y = S["d"], S["p"], S["y"]
        res_ev = S["res"]["evidence"]
        sizes = res_ev["cell_sizes"]
        for key, sz in sizes.items():
            kind, view, name = key.split("|")
            i = "bench.%s.%s.%s.n_rows" % (bc.STRUCT[t], bc.CELL_ID[view], name)
            col.add(i, sz["n_rows"], "%s, 500-clip benchmark, %s, %s cell, rows" % (
                bc.STRUCT_TERM[t], bc.CELL_TERM[view], name if kind == "scope" else name + " (local items)"),
                "hit = some shown frame time t_rel_s in [evidence_first - 1/fps, evidence_last + 1/fps], fps = the "
                "clip's source frame rate (eval_bench.hit); local items only" if kind == "hitmiss" else
                "items of that scope (release field scope)", MEASURED, "§5.4", SRC[t],
                source_keys="results.json types.%s.evidence.cell_sizes.%s" % (t, key),
                note="%d clips; reproduced from run A rows + item files" % sz["n_clips"])
        # stored per-cell accuracy / confidence per variant -> grid
        for v in fh.VARIANTS[t]:
            for key in sizes:
                blk = res_ev["metrics"][v][key]
                if blk is None:
                    continue
                kind, view, name = key.split("|")
                for metric in ("accuracy", "mean_conf"):
                    i = "bench.%s.%s.%s.%s.%s" % (bc.STRUCT[t], bc.VAR_ID[v], bc.CELL_ID[view], name, metric)
                    col.add(i, blk[metric]["point"], "%s, %s, 500-clip benchmark, %s, %s cell, %s" % (
                        bc.VAR_TERM[v], bc.STRUCT_TERM[t], bc.CELL_TERM[view], name, METRIC_TERM[metric]),
                        RECIPE[metric], MEASURED, "§5.4", SRC[t], grid=True, ci95=blk[metric]["ci95"],
                        ci_unit="clip", n=sizes[key]["n_rows"],
                        source_keys="results.json types.%s.evidence.metrics.%s.%s" % (t, v, key))
        # differences, paired by resample
        mine_fmt = {}
        for v in fh.VARIANTS[t]:
            rs = et.row_scores(p[v], y, t)
            mine_fmt[v] = []
            for kind, view in specs:
                idx = np.where(d["view"] == view)[0]
                W = S["counts"][:, S["vidx"][idx]]
                sc, hit = d["scope"][idx], d["hit"][idx]
                if kind == "hit_minus_miss":
                    g1, g0 = (sc == "local") & (hit == 1), (sc == "local") & (hit == 0)
                else:
                    g1, g0 = sc == "local", sc == "global"
                if not g1.any() or not g0.any():
                    mine_fmt[v] += ["NA", "NA"]
                    continue
                for metric, x in (("accuracy", rs["correct"][idx]), ("mean_conf", rs["conf"][idx])):
                    pt = float(x[g1].mean() - x[g0].mean())
                    with np.errstate(invalid="ignore", divide="ignore"):
                        dr = (W * (x * g1)).sum(1) / (W * g1).sum(1) - (W * (x * g0)).sum(1) / (W * g0).sum(1)
                    ci = et._interval(dr)
                    ci = ci if ci[0] is not None else None
                    mine_fmt[v].append(supp_fmt(pt, dr))
                    i = "bench.%s.%s.%s.%s.%s" % (bc.STRUCT[t], bc.VAR_ID[v], bc.CELL_ID[view], kind, metric)
                    numbers = (view == "full_s" and kind == "hit_minus_miss") or (view == "full_m" and
                                                                                   kind == "local_minus_global")
                    a, b_ = kind.split("_minus_")
                    tiny = kind == "hit_minus_miss" and view == "full_m"
                    e = col.add(i, pt, "%s, %s, 500-clip benchmark, %s, %s minus %s %s" % (
                        bc.VAR_TERM[v], bc.STRUCT_TERM[t], bc.CELL_TERM[view], a, b_, METRIC_TERM[metric]),
                        "mean over %s rows minus mean over %s rows (%s); CI: the same difference of means weighted by "
                        "each clip's draw count, 1,000 clip resamples seed 0 (eval_bench's set), 2.5/97.5 "
                        "percentiles" % (a, b_, "local items only, hit rule of eval_bench.hit" if kind ==
                                         "hit_minus_miss" else "scope from the item files"), POSTHOC, "§5.4", SRC[t],
                        grid=not numbers, ci95=ci, ci_unit="clip" if ci else None, n=int(g1.sum() + g0.sum()),
                        source_keys="p__%s; view %s; scope, hit" % (v, view),
                        note="%s rows %d, %s rows %d%s; formula of film15_eval/report/supplementary_stats.py (b)" % (
                            a, int(g1.sum()), b_, int(g0.sum()), "; tiny miss cell, not estimable" if tiny else ""))
                    if i in bc.TREE_CI:
                        e["note"] += "; tree CI %s" % bc.TREE_CI[i]
                    tables.setdefault(t, {}).setdefault(v, {})[(kind, view, metric)] = (pt, ci, int(g1.sum()),
                                                                                       int(g0.sum()))
            # compare with the stored report table (first 6 columns = specs[0:3])
        stored = supp[t]
        mism = []
        for v in fh.VARIANTS[t]:
            if stored.get(v) != mine_fmt[v][:6]:
                mism.append((v, stored.get(v), mine_fmt[v][:6]))
        col.require("B", "%s: hit - miss (4f) and local - global (8f, 4f) differences reproduce "
                         "film15_eval/report/supplementary_stats.md (b), every variant, as printed" % t, not mism,
                    "%d variants x 6 cells; mismatches: %s" % (len(fh.VARIANTS[t]), mism[:2]))
    STATE["_ev_tables"] = tables
    # range entries of §5.4
    vals = {}
    for t in ("noul", "choice"):
        pt, ci, n1, n0 = tables[t]["raw"][("local_minus_global", "full_m", "accuracy")]
        vals[bc.STRUCT_TERM[t]] = (-100.0 * pt, None)
    for pick in ("min", "max"):
        range_entry(col, "bench.yesnochoice.direct.f8.global_minus_local.accuracy_points_%s" % pick, vals,
                    "how many accuracy points the direct readout loses on local items at 8f (100 x (global - "
                    "local) accuracy)", "Yes/No and Choice", "100 x (accuracy on global rows - accuracy on local rows) "
                    "at 8f", POSTHOC, "§5.4", "film15_eval/results/preds_{noul,choice}.npz",
                    lambda x: "%.1f" % x, pick=pick)
    allv = {}
    for t in ("noul", "choice"):
        for v in fh.VARIANTS[t]:
            pt = tables[t][v][("local_minus_global", "full_m", "accuracy")][0]
            allv["%s, %s" % (bc.STRUCT_TERM[t], bc.VAR_TERM[v])] = (-100.0 * pt, None)
    for pick in ("min", "max"):
        range_entry(col, "bench.yesnochoice.allvariants.f8.global_minus_local.accuracy_points_%s" % pick, allv,
                    "accuracy points lost on local items at 8f", "every variant on Yes/No and Choice",
                    "100 x (global - local) accuracy at 8f", POSTHOC, "§5.4",
                    "film15_eval/results/preds_{noul,choice}.npz", lambda x: "%.1f" % x, pick=pick)
    for which, varset in (("learned", bc.LEARNED), ("learnedm", bc.LEARNED + ("ctrl_D_s3",))):
        vals = {bc.VAR_TERM[v]: (tables["noul"][v][("hit_minus_miss", "full_s", "mean_conf")][0],
                                 tables["noul"][v][("hit_minus_miss", "full_s", "mean_conf")][1]) for v in varset}
        for pick in ("min", "max"):
            e = range_entry(col, "bench.yesno.%s.f4.hit_minus_miss.mean_conf_%s" % (which, pick), vals,
                            "Yes/No hit minus miss mean confidence at 4f", ", ".join(bc.VAR_TERM[v] for v in varset),
                            "mean confidence on hit rows minus on miss rows (local items, 4f)", POSTHOC, "§5.4",
                            SRC["noul"], lambda x: bc.signed(x, 4), pick=pick)
            e["note"] += "; CIs: " + "; ".join("%s%s" % (bc.VAR_TERM[v], bc.fmt_ci(
                tables["noul"][v][("hit_minus_miss", "full_s", "mean_conf")][1], 3, True)) for v in varset)
    col.md.append(evidence_md())


# ---------------------------------------------------------------- report

def f(x, nd=3):
    return "NA" if x is None else "%.*f" % (nd, x)


def table3_md():
    L = ["## Part A. Table 3 (unified equal-width ECE; equal-mass beside it)", "",
         "Pooled = the four trained rungs (16f, 8f, 4f, 0f). Log loss [95 % clip CI]. Worst = largest ECE over the "
         "four trained rungs (rung). 30f heads marked + read n_frames/16 = 1.875, outside training.", ""]
    for t in bc.TYPES:
        S = STATE[t]
        extra = {"noul": ["AUROC", "yes-rate"], "choice": [], "score": ["Spearman", "MAE"]}[t]
        rows = []
        for v in ("const",) + bc.TABLE3 + ("ctrl_D_s3", "T_view") + (("Lc_s3",) if t == "score" else ()):
            if v == "const":
                m = S["const"]["trained_rungs"]
                m30 = S["const"]["v30"]
                ece = bc.extra_metrics(t, np.tile(S["const_q"], (len(S["cells"]["trained_rungs"]), 1)),
                                       S["y"][S["cells"]["trained_rungs"]])["ece"]
                row = ["oracle constant guess", f(m["log_loss"]), f(ece), "-", "%+.3f" % m["bias"], f(m["accuracy"]),
                       f(m30["log_loss"]), "-", f(m30["accuracy"]), "-", "-"]
                if t == "noul":
                    row += [f(m["auroc"]), "-"]
                elif t == "score":
                    row += ["-", f(m["mae"])]
                rows.append(row)
                continue
            M = S["res"]["metrics"][v]
            X = S["x"][v]
            pl, p30 = M["trained_rungs"], M["v30"]
            w, wem = S["xw"]["trained_rungs"][v], S["res"]["worst_rung_ece"]["trained_rungs"][v]
            plus = "+" if v in fh.USES_RECORD[t] else ""
            row = [bc.VAR_TERM[v], f(pl["log_loss"]["point"]) + bc.fmt_ci(pl["log_loss"]["ci95"]),
                   f(X["trained_rungs"]["ece"]["point"]), f(pl["ece"]["point"]), "%+.3f" % pl["bias"]["point"],
                   f(pl["accuracy"]["point"]),
                   "NA" if p30 is None else f(p30["log_loss"]["point"]) + plus,
                   "NA" if X["v30"] is None else f(X["v30"]["ece"]["point"]) + plus,
                   "NA" if p30 is None else f(p30["accuracy"]["point"]) + plus,
                   "NA" if w is None else "%s (%s)" % (f(w["point"]), bc.SHORT[w["rung"]]),
                   "NA" if wem is None else "%s (%s)" % (f(wem["point"]), bc.SHORT[wem["rung"]])]
            if t == "noul":
                row += [f(pl["auroc"]["point"]), f(X["trained_rungs"]["yes_rate"]["point"])]
            if t == "score":
                row += [f(pl["spearman"]["point"]), f(pl["mae"]["point"])]
            rows.append(row)
        L += ["### %s (%d items, %d clips)" % (bc.STRUCT_TERM[t], S["res"]["n_items"], S["res"]["n_clips"]), "",
              bc.md_table(["variant", "pooled log loss", "ECE", "ECE equal-mass", "bias", "accuracy", "30f log loss",
                           "30f ECE", "30f accuracy", "worst ECE", "worst ECE equal-mass"] + extra, rows), ""]
    return "\n".join(L)


def per_rung_md():
    L = ["## Part A. Every variant by rung (unified ECE)", ""]
    for t in bc.TYPES:
        S = STATE[t]
        for metric in ("accuracy", "log_loss", "ece", "bias") + (("yes_rate",) if t == "noul" else ()):
            rows = []
            for v in fh.VARIANTS[t]:
                r = [bc.VAR_TERM[v]]
                for c in list(bc.RUNGS) + ["trained_rungs", "all_rungs"]:
                    got = cell_value(t, v, c, metric)
                    r.append("NA" if got is None else ("%+.3f" % got[0] if metric == "bias" else f(got[0])))
                rows.append(r)
            L += ["### %s: %s" % (bc.STRUCT_TERM[t], METRIC_TERM[metric]), "",
                  bc.md_table(["variant"] + [bc.SHORT[c] for c in list(bc.RUNGS) + ["trained_rungs", "all_rungs"]],
                              rows), ""]
    return "\n".join(L)


def claims_md(col):
    allent = {e["id"]: e for e in col.entries}
    rows = []
    for i in CLAIM_IDS:
        e = allent.get(i)
        if e is None:
            continue
        val = e["value"]
        shown = "%d" % val if isinstance(val, int) else "%.4f" % val
        rows.append([i, e["tree_value"] or "", shown + bc.fmt_ci(e["ci95"], 3), e["note"]])
    L = ["## Part A/B. Ranges and best-of claims", "",
         "Each printed range is split into a minimum and a maximum entry; the note names the endpoint cell and lists "
         "every value of the set, so a reader can see which cells the tree's range covers.", "",
         bc.md_table(["id", "tree", "verified", "endpoint and every value"], rows), "",
         "### Cells behind tree numbers that do not name their cell", "",
         "Every variant x rung or pool searched; listed: the cells whose value prints as the tree's number.", ""]
    L += ["- %s: %s" % (label, ", ".join(hits) if hits else "NO cell prints this value") for label, hits in LOCATE]
    return "\n".join(L + [""])


def tree_rows(col):
    rows = []
    allent = {e["id"]: e for e in col.entries}
    for i, (tv, sec, owner) in bc.TREE.items():
        if owner != SCRIPT or i not in allent:
            continue
        e = allent[i]
        val = e["value"]
        ok = bc.printed_match(val, tv)
        pct, ci = tv.endswith("%"), e["ci95"]
        shown = ("%.1f%%" % (100 * val)) if pct else ("%d" % val if isinstance(val, int) else "%.4f" % val)
        shown += (" [%.1f%%, %.1f%%]" % (100 * ci[0], 100 * ci[1])) if (pct and ci) else bc.fmt_ci(ci, 3)
        rows.append([sec, i, tv, shown, "match" if ok else "**CHANGED**", e["note"][:260]])
    return rows


def c1_md():
    L = ["## C1. One ECE definition: what moved (predictions graded)", ""]
    rows = []
    for t in bc.TYPES:
        S = STATE[t]
        for c in ("trained_rungs",) + tuple(bc.RUNGS):
            ew = S["x"]["raw"][c]["ece"]["point"] if S["x"]["raw"][c] else None
            em = S["res"]["metrics"]["raw"][c]["ece"]["point"]
            rows.append([bc.STRUCT_TERM[t], bc.SHORT[c], f(ew, 4), f(em, 4), "%+.4f" % (ew - em)])
    L += ["Direct readout, equal-width vs equal-mass ECE:", "",
          bc.md_table(["structure", "cell", "equal-width", "equal-mass", "difference"], rows), ""]
    maxd = max(abs(float(r[4])) for r in rows)
    pooled = {t: STATE[t]["x"]["raw"]["trained_rungs"]["ece"]["point"] for t in bc.TYPES}
    heads = {v: STATE["choice"]["x"][v]["trained_rungs"]["ece"]["point"] for v in bc.LEARNED + ("ctrl_D_s3",)}
    dnew = STATE["noul"]["xw"]["trained_rungs"]["D_s3"]["point"]
    dold = STATE["noul"]["res"]["worst_rung_ece"]["trained_rungs"]["D_s3"]["point"]
    best = min((v for v in fh.VARIANTS["noul"] if STATE["noul"]["xw"]["trained_rungs"].get(v)),
               key=lambda v: STATE["noul"]["xw"]["trained_rungs"][v]["point"])
    L += ["- Raw equal-width and equal-mass ECE within 0.02 of each other: %s (largest gap %.4f)." % (
              "held" if maxd <= 0.02 else "NOT held", maxd),
          "- Raw pooled ECE inside 0.17-0.30 on every structure: %s (%s)." % (
              "held" if all(0.17 <= x <= 0.30 for x in pooled.values()) else "NOT held",
              ", ".join("%s %.4f" % (bc.STRUCT_TERM[t], x) for t, x in pooled.items())),
          "- Choice heads below 0.05 pooled: %s (%s)." % (
              "held" if all(x < 0.05 for x in heads.values()) else "NOT held",
              ", ".join("%s %.4f" % (bc.VAR_TERM[v], x) for v, x in heads.items())),
          "- Head D's Yes/No worst-rung ECE moves by less than 0.03: %s (equal-mass %.4f -> equal-width %.4f)." % (
              "held" if abs(dnew - dold) < 0.03 else "NOT held", dold, dnew),
          "- Head D still the lowest worst-rung ECE on Yes/No (every variant) under equal-width bins: %s (lowest: %s "
          "%.4f)." % ("yes" if best == "D_s3" else "NO", bc.VAR_TERM[best],
                      STATE["noul"]["xw"]["trained_rungs"][best]["point"]), ""]
    return "\n".join(L)


def evidence_md():
    T = STATE["_ev_tables"]
    L = ["## Part B. §5.4 benchmark evidence diagnostic (8f, 4f)", "",
         "Hit rule (eval_bench.hit): a local item's row is a hit when some shown frame time t_rel_s lies in "
         "[evidence_first - 1/fps, evidence_last + 1/fps], fps = the clip's source frame rate (one source frame of "
         "tolerance). Recomputed from run A rows + item files; equal to the npz flags. Differences: paired clip "
         "resamples (eval_bench's 1,000, seed 0).", ""]
    rows = []
    for t in ("noul", "choice"):
        cs = STATE[t]["res"]["evidence"]["cell_sizes"]
        rows.append([bc.STRUCT_TERM[t]] + ["%d (%d clips)" % (cs[k]["n_rows"], cs[k]["n_clips"]) for k in (
            "scope|full_m|global", "scope|full_m|local", "hitmiss|full_m|hit", "hitmiss|full_m|miss",
            "hitmiss|full_s|hit", "hitmiss|full_s|miss")])
    L += [bc.md_table(["structure", "8f global", "8f local", "8f hit", "8f miss", "4f hit", "4f miss"], rows), ""]
    for t in ("noul", "choice"):
        rows = []
        for v in fh.VARIANTS[t]:
            r = [bc.VAR_TERM[v]]
            for key in (("local_minus_global", "full_m"), ("local_minus_global", "full_s"),
                        ("hit_minus_miss", "full_s"), ("hit_minus_miss", "full_m")):
                for metric in ("accuracy", "mean_conf"):
                    x = T[t][v].get(key + (metric,))
                    r.append("NA" if x is None else "%s%s" % (bc.signed(x[0]), bc.fmt_ci(x[1], 3, True)))
            rows.append(r)
        L += ["### %s" % bc.STRUCT_TERM[t], "",
              bc.md_table(["variant", "8f local-global acc", "8f local-global conf", "4f local-global acc",
                           "4f local-global conf", "4f hit-miss acc", "4f hit-miss conf", "8f hit-miss acc",
                           "8f hit-miss conf"], rows), ""]
    L += ["8f hit - miss is not estimable: Yes/No has no miss row and Choice has 2.", ""]
    return "\n".join(L)


def done(col, name):
    return any(p[0] == name and p[1] == "done" for p in col.parts)


def main():
    col = bc.Collector(SCRIPT)
    col.run("inputs", lambda: load_inputs(col))
    if done(col, "inputs"):
        col.run("A.reproduce", lambda: reproduce(col))
        col.run("A.post_hoc_metrics", lambda: post_hoc(col))
        col.run("A.constant", lambda: constant(col))
        if all(done(col, n) for n in ("A.reproduce", "A.post_hoc_metrics", "A.constant")):
            col.run("A.claims", lambda: claims(col))
            col.run("A.table3", lambda: (table3_entries(col), const_entries(col)))
            col.run("A.grid", lambda: grid_entries(col))
        else:
            col.parts.append(("A.entries", "SKIPPED", "no part A entry is written: an earlier part A step stopped"))
        if all("res" in STATE[t] for t in bc.TYPES) and done(col, "A.post_hoc_metrics"):
            col.run("B.evidence", lambda: evidence(col))
        col.run("report", lambda: report(col))
    return bc.finish(col, "bench_numbers.json", "bench_tables_grid.json", "10_bench_tables")


def report(col):
    """The readable sections, in order; a section whose inputs are missing says so instead of failing the run."""
    def safe(fn, *a):
        try:
            return fn(*a)
        except Exception as e:                                                       # noqa: BLE001 (reported)
            return "(section %s not available: %s: %s)" % (fn.__name__, type(e).__name__, e)
    rows = tree_rows(col)
    ev = [x for x in col.md if x]
    col.md[:] = ["\n".join([
        "# Part A/B: Table 3, §5.3 and §5.4 (paper/verify/bench_tables.py)", "",
        "Reproduction of the stored results: %s" % ("; ".join("%s %d leaves (%d ECE leaves)" % (
            bc.STRUCT_TERM[t], STATE[t]["n_leaves"][0], STATE[t]["n_leaves"][1]) for t in bc.TYPES
            if "n_leaves" in STATE[t])), "",
        "## Tree numbers owned by this script: tree -> verified", "",
        bc.md_table(["section", "id", "tree", "verified [95 % clip CI]", "match", "note"], rows), ""]),
        safe(table3_md), safe(c1_md), safe(claims_md, col)] + ev + [safe(per_rung_md)]


if __name__ == "__main__":
    sys.exit(main())
