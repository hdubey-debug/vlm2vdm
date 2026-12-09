#!/usr/bin/env python3
"""Part D: post hoc checks C3-C9 of EXPECTATIONS_CPU_CHECKS_20261206.md on the 500-clip benchmark. CPU only.

  cd <project root>
  srun --partition=compute --exclude='compute[005-007]' -c 8 --mem=32G -t 90 \
       env PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B paper/verify/bench_checks.py > paper/verify/logs/<name>.log 2>&1

Inputs (read only): film15_eval/results/preds_<type>.npz (per-row probabilities, rows sorted by key),
film15_eval/results/results.json (stored values the anchors compare with), film15_eval/runs/run_a (kept mass),
film15_eval/report/supplementary_stats.md (stored kept-mass table), benchmark/release/film15/data/items.jsonl
(operator, scope, brief version, Yes/No pair ids). Decision rule everywhere: eval_typed.decisions (most probable
candidate, a tie to the later one; Yes/No: yes iff p(yes) >= p(no)). Confidence = probability of the decided
candidate (the top-label probability). Every number here is post hoc; MUST anchors are hard asserts.

  C3  promise vs delivery: rows with confidence >= 0.5 / 0.7 / 0.8 / 0.9, the share right, the mean confidence
  C4  text-solvable Choice items (right with no frames); sensitivity of the Choice results without them
      (+ out/text_solvable_choice_items.csv)
  C5  operator and scope slices at 16f and pooled 0f-16f
  C6  which unit each CI family resamples (file:line), three stored CIs recomputed, item- vs clip-level CI width
  C7  Score: expected and argmax counts per rung, off-candidate mass, count-0 predictions
  C8  Yes/No twin pairs per rung
  C9  the oracle constant guess, recomputed with plain numpy
"""
import collections
import csv
import json
import os
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_common as bc  # noqa: E402

np, eb, et, fh = bc.np, bc.eb, bc.et, bc.fh

SCRIPT = "bench_checks"
POSTHOC = "post hoc"
SRC = {t: "film15_eval/results/preds_%s.npz" % t for t in bc.TYPES}
ITEMS_SRC = "benchmark/release/film15/data/items.jsonl"
SUPP_MD = os.path.join(bc.FILM, "report", "supplementary_stats.md")
CSV_OUT = os.path.join(bc.OUT, "text_solvable_choice_items.csv")
THRESHOLDS = (0.5, 0.7, 0.8, 0.9)
CELLS = tuple(bc.RUNGS) + ("trained_rungs", "all_rungs")
STATE = {}


# ---------------------------------------------------------------- rules (tested in tests/test_bench_f1.py)

def promise(conf, correct, thr):
    """Rows whose confidence is at or above thr (unrounded): {n_rows, k_right, accuracy, mean_conf}."""
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    m = conf >= thr
    n = int(m.sum())
    k = int(round(float(correct[m].sum())))
    return {"n_rows": n, "k_right": k, "accuracy": k / float(n) if n else None,
            "mean_conf": float(conf[m].mean()) if n else None}


def twin_counts(p_true, p_false, yes_true=None, yes_false=None):
    """Counts over Yes/No twin pairs from p(yes) of the true and the false claim: true_higher (strictly higher p(yes)
    for the true claim), ties (equal p(yes), counted apart), yes_both / no_both (both claims decided yes / no),
    both_right (true decided yes and false decided no). Decisions default to p(yes) >= 0.5 (a tie is yes); pass
    eval_typed.decisions' booleans to use that rule exactly."""
    p_true = np.asarray(p_true, dtype=np.float64)
    p_false = np.asarray(p_false, dtype=np.float64)
    yt = p_true >= 0.5 if yes_true is None else np.asarray(yes_true, dtype=bool)
    yf = p_false >= 0.5 if yes_false is None else np.asarray(yes_false, dtype=bool)
    return {"n_pairs": int(len(p_true)), "true_higher": int((p_true > p_false).sum()),
            "ties": int((p_true == p_false).sum()), "yes_both": int((yt & yf).sum()),
            "no_both": int((~yt & ~yf).sum()), "both_right": int((yt & ~yf).sum())}


# ---------------------------------------------------------------- helpers

def jsonl(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def tok(thr):
    return "conf_ge_%03d" % int(round(thr * 100))


def vterm(v):
    return bc.VAR_TERM[v]


def weighted_ci(x, rows, S):
    """CI of the mean of x over rows on eval_bench's clip resamples, in weighted form (each row weighted by its clip's
    draw count): equal to the mean over repeated rows up to floating-point summation order."""
    W = S["counts"][:, S["vidx"][rows]].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        dr = (W * x[rows]).sum(1) / W.sum(1)
    ci = et._interval(dr)
    return ci if ci[0] is not None else None


def load(col):
    R = bc.load_results()
    rel = {it["item_id"]: it for it in jsonl(os.path.join(bc.BENCH, "release", "film15", "data", "items.jsonl"))}
    clip_ids = {c["clip_id"] for c in jsonl(os.path.join(bc.BENCH, "release", "film15", "data", "clips.jsonl"))}
    STATE["R"], STATE["rel"] = R, rel
    for t in bc.TYPES:
        d, p = bc.load_preds(t)
        y = d["label"].astype(int)
        cells = eb.cell_rows(d["view"])
        defined = {v: {c: bool(len(r)) and bool(np.isfinite(p[v][r]).all()) for c, r in cells.items()}
                   for v in p}
        rs, dec = {}, {}
        for v, pv in p.items():
            ok = np.isfinite(pv).all(axis=1)
            safe = np.where(ok[:, None], pv, 1.0 / pv.shape[1])
            rs[v] = et.row_scores(safe, y, t)
            dec[v] = et.decisions(safe)
        vidx, counts = et.boot_counts(d["video_id"], eb.N_BOOT, eb.BOOT_SEED)
        missing = [i for i in set(d["item_id"].tolist()) if i not in rel]
        col.require("load", "%s: every benchmark item is in the release" % t, not missing,
                    "%d missing %s" % (len(missing), missing[:3]))
        clip_ok = set(d["video_id"].tolist()) <= clip_ids
        col.require("C6", "%s: the benchmark's video_id field holds the release's clip ids (c001 ..., x11 ...), so "
                    "its resamples are clips" % t, clip_ok and all(rel[i]["clip_id"] == c for i, c in
                                                                  zip(d["item_id"], d["video_id"])),
                    "%d clips, all in clips.jsonl: %s" % (len(set(d["video_id"].tolist())), clip_ok))
        STATE[t] = {"d": d, "p": p, "y": y, "cells": cells, "defined": defined, "rs": rs, "dec": dec,
                    "vidx": vidx, "counts": counts, "stored": R["types"][t],
                    "row": {(i, v): k for k, (i, v) in enumerate(zip(d["item_id"].tolist(), d["view"].tolist()))}}


# ---------------------------------------------------------------- C3 promise vs delivery

C3_NUMBERS = {(t, v, c, 0.9) for t in bc.TYPES for v in bc.TABLE3 for c in ("trained_rungs", "none")}


def c3(col):
    out = {}
    for t in bc.TYPES:
        S = STATE[t]
        for v in fh.VARIANTS[t]:
            for c in CELLS:
                if not S["defined"][v][c]:
                    continue
                r = S["cells"][c]
                conf, corr = S["rs"][v]["conf"][r], S["rs"][v]["correct"][r]
                for thr in THRESHOLDS:
                    pr = promise(conf, corr, thr)
                    out[(t, v, c, thr)] = pr
                    base = "bench.%s.%s.%s.%s" % (bc.STRUCT[t], bc.VAR_ID[v], bc.CELL_ID[c], tok(thr))
                    grid = (t, v, c, thr) not in C3_NUMBERS and base + ".n_rows" not in bc.TREE
                    what = "%s, %s, 500-clip benchmark, %s, rows with confidence >= %.1f" % (
                        vterm(v), bc.STRUCT_TERM[t], bc.CELL_TERM[c], thr)
                    rec = ("top-label probability (probability of the decided candidate) >= %.1f, unrounded; decision "
                           "eval_typed.decisions (a tie to the later candidate)" % thr)
                    sk = "p__%s; %s" % (v, c)
                    col.add(base + ".n_rows", pr["n_rows"], what + ": count", rec, POSTHOC, "C3; §1.6", SRC[t],
                            grid=grid, source_keys=sk, note="of %d rows in the cell" % len(r))
                    col.add(base + ".share_rows", pr["n_rows"] / float(len(r)), what + ": share of the cell's rows",
                            rec, POSTHOC, "C3", SRC[t], grid=grid, n=int(len(r)), k=pr["n_rows"], source_keys=sk)
                    if pr["n_rows"]:
                        col.add(base + ".accuracy", pr["accuracy"], what + ": share of them answered right", rec,
                                POSTHOC, "C3; §1.6", SRC[t], grid=grid, n=pr["n_rows"], k=pr["k_right"],
                                source_keys=sk)
                        col.add(base + ".mean_conf", pr["mean_conf"], what + ": mean confidence", rec, POSTHOC, "C3",
                                SRC[t], grid=grid, n=pr["n_rows"], source_keys=sk)
    STATE["c3"] = out
    must = (("choice", "raw", "trained_rungs", 2949, "69.2%"), ("choice", "T_global", "trained_rungs", 909, "84.6%"),
            ("choice", "D_s3", "trained_rungs", 175, "92.6%"), ("choice", "E2_s3", "trained_rungs", 384, "92.2%"))
    for t, v, c, n, acc in must:
        pr = out[(t, v, c, 0.9)]
        col.anchor("C3", "Choice pooled 0f-16f, %s, confidence >= 0.9: %d rows, %s right (MUST)" % (vterm(v), n, acc),
                   pr["n_rows"] == n and bc.printed_match(pr["accuracy"], acc),
                   "%d rows, %d right (%.2f %%)" % (pr["n_rows"], pr["k_right"], 100 * pr["accuracy"]))
    pr = out[("choice", "raw", "none", 0.9)]
    col.anchor("C3", "Choice 0f direct readout, confidence >= 0.9: 482 rows, 256 right (MUST; §1.6)",
               (pr["n_rows"], pr["k_right"]) == (482, 256), "%d rows, %d right" % (pr["n_rows"], pr["k_right"]))
    for v, n, k in (("raw", 512, 268), ("T_global", 45, None), ("D_s3", 1, None), ("E2_s3", 3, None)):
        pr = out[("noul", v, "none", 0.9)]
        col.anchor("C3", "Yes/No 0f %s, confidence >= 0.9: %d rows%s (MUST)" % (vterm(v), n, "" if k is None else
                                                                                   ", %d right" % k),
                   pr["n_rows"] == n and (k is None or pr["k_right"] == k),
                   "%d rows, %d right" % (pr["n_rows"], pr["k_right"]))


# ---------------------------------------------------------------- C4 text-solvable Choice items

def c4(col):
    t = "choice"
    S = STATE[t]
    d, y = S["d"], S["y"]
    i0 = np.where(d["view"] == "none")[0]
    raw_ok = S["rs"]["raw"]["correct"][i0] == 1
    e2_ok = S["rs"]["E2_s3"]["correct"][i0] == 1
    conf = S["rs"]["raw"]["conf"][i0]
    acc0 = float(raw_ok.mean())
    col.anchor("C4", "raw 0f Choice accuracy 0.409 (616 of 1,507 right, +-1) (MUST)",
               abs(int(raw_ok.sum()) - 616) <= 1 and len(i0) == 1507 and bc.printed_match(acc0, "0.409"),
               "%d of %d right (%.4f)" % (raw_ok.sum(), len(i0), acc0))
    flags = {"raw": raw_ok, "strict": raw_ok & e2_ok, "conf": raw_ok & (conf >= 0.9)}
    items = d["item_id"][i0].tolist()
    rel = STATE["rel"]
    os.makedirs(bc.OUT, exist_ok=True)
    tmp = CSV_OUT + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "clip_id", "operator", "scope", "brief_version", "raw_right_0f", "kllora_right_0f",
                    "raw_conf_0f", "txt_raw", "txt_strict", "txt_conf"])
        for j, iid in enumerate(items):
            it = rel[iid]
            w.writerow([iid, it["clip_id"], it["operator"], it["scope"], it["brief_version"], int(raw_ok[j]),
                        int(e2_ok[j]), "%.6f" % conf[j], int(flags["raw"][j]), int(flags["strict"][j]),
                        int(flags["conf"][j])])
    os.replace(tmp, CSV_OUT)
    desc = {"raw": "right at 0f under the direct readout", "strict": "right at 0f under both the direct readout and "
            "KL-LoRA", "conf": "right at 0f under the direct readout with top probability >= 0.9"}
    breakdown = {}
    for name, fl in flags.items():
        by = {}
        for key in ("operator", "scope", "brief_version"):
            cnt, tot = collections.Counter(), collections.Counter()
            for j, iid in enumerate(items):
                tot[rel[iid][key]] += 1
                cnt[rel[iid][key]] += int(fl[j])
            by[key] = {g: (cnt[g], tot[g]) for g in sorted(tot)}
        breakdown[name] = by
        col.add("bench.choice.textsolvable_%s.n_items" % name, int(fl.sum()), "Choice items %s (text-solvable, %s "
                "flag), 500-clip benchmark" % (desc[name], name), "count over the 1,507 Choice items of their 0f row; "
                "decision eval_typed.decisions", POSTHOC, "C4; §4.3", SRC[t], n=len(items),
                source_keys="p__raw%s; view none" % (", p__E2_s3" if name == "strict" else ""),
                note="; ".join("%s: %s" % (key, ", ".join("%s %d/%d" % (g, a, b) for g, (a, b) in v.items()))
                               for key, v in by.items()))
        for key, v in by.items():
            for g, (a, b) in v.items():
                col.add("bench.choice.textsolvable_%s.%s_%s.share" % (name, key.replace("brief_version", "brief"),
                                                                        re.sub(r"[^a-z0-9]", "", g.lower())),
                        a / float(b), "share of Choice items with %s %s that are %s" % (key.replace("_", " "), g,
                                                                                     desc[name]),
                        "flagged items / items in the group", POSTHOC, "C4", SRC[t], grid=True, n=b, k=a)
    STATE["c4"] = {"flags": flags, "breakdown": breakdown, "acc0": acc0}
    # Yes/No raw 0f accuracy, for context
    n0 = np.where(STATE["noul"]["d"]["view"] == "none")[0]
    yn0 = STATE["noul"]["rs"]["raw"]["correct"][n0]
    col.add("bench.yesno.direct.f0.accuracy_c4", float(yn0.mean()), "direct readout, Yes/No, 500-clip benchmark, 0f, "
            "accuracy (context for the text-solvable Choice check)", "share right at 0f", POSTHOC, "C4",
            SRC["noul"], n=int(len(n0)), k=int(yn0.sum()), note="the same number as the Table 3 grid cell f0 accuracy; "
            "repeated here under its own id because bench_tables owns the standard id", grid=True)
    # sensitivity: drop the strict text-solvable items (every rung of them)
    drop = set(np.asarray(items)[flags["strict"]].tolist())
    keep = ~np.isin(d["item_id"], list(drop))
    sens = {}
    for v in fh.VARIANTS[t]:
        out = {}
        for c, metric in (("trained_rungs", "log_loss"), ("trained_rungs", "ece"), ("full_d", "accuracy")):
            r = S["cells"][c]
            rk = r[keep[r]]
            pv = S["p"][v]
            if not S["defined"][v][c]:
                continue
            if metric == "ece":
                a = bc.extra_metrics(t, pv[r], y[r])["ece"]
                b = bc.extra_metrics(t, pv[rk], y[rk])["ece"]
            else:
                key = "correct" if metric == "accuracy" else "log_loss"
                a = float(S["rs"][v][key][r].mean())
                b = float(S["rs"][v][key][rk].mean())
            out[(c, metric)] = (a, b, len(r), len(rk))
            cid = "pool016" if c == "trained_rungs" else "f16"
            col.add("bench.choice.%s.%s_excl_textsolvable.%s" % (bc.VAR_ID[v], cid, metric), b, "%s, Choice, 500-clip "
                    "benchmark, %s, %s, without the %d strict text-solvable items" % (
                        vterm(v), bc.CELL_TERM[c], "ECE (equal-width bins)" if metric == "ece" else
                        metric.replace("_", " "), len(drop)),
                    "the same metric on the rows of the other items (every rung of a flagged item dropped)", POSTHOC,
                    "C4", SRC[t], n=int(len(rk)), grid=v not in bc.TABLE3,
                    note="all items: %.4f (%d rows); change %+.4f" % (a, len(r), b - a))
        sens[v] = out
    STATE["c4"]["sens"] = sens
    STATE["c4"]["n_drop"] = len(drop)


# ---------------------------------------------------------------- C5 operator and scope slices

def c5(col):
    rel = STATE["rel"]
    res = {}
    for t in bc.TYPES:
        S = STATE[t]
        d = S["d"]
        op = np.array([rel[i]["operator"] for i in d["item_id"].tolist()])
        sc = np.array([rel[i]["scope"] for i in d["item_id"].tolist()])
        slices = [("op_" + o, op == o) for o in sorted(set(op.tolist()))]
        slices += [("scope_" + s, sc == s) for s in ("local", "global")]
        # "op_count_global" would hold the banned alias "T_global" (ids are checked case-insensitively): a dot joins
        slices += [("op_%s.scope_%s" % (o, s), (op == o) & (sc == s)) for o in sorted(set(op.tolist()))
                   for s in ("local", "global")]
        for v in fh.VARIANTS[t]:
            for c in ("full_d", "trained_rungs"):
                if not S["defined"][v][c]:
                    continue
                cell = S["cells"][c]
                for name, mask in slices:
                    r = cell[mask[cell]]
                    if not len(r):
                        continue
                    rs = S["rs"][v]
                    acc, ll = float(rs["correct"][r].mean()), float(rs["log_loss"][r].mean())
                    mc = float(rs["conf"][r].mean())
                    ece = et.ece(rs["conf"][r], rs["correct"][r])
                    nclip = len(set(d["video_id"][r].tolist()))
                    small = len(r) < 100
                    res[(t, v, c, name)] = {"n": int(len(r)), "clips": nclip, "acc": acc, "ll": ll, "conf": mc,
                                            "ece": ece, "bias": mc - acc, "small": small,
                                            "acc_ci": weighted_ci(rs["correct"], r, S),
                                            "ll_ci": weighted_ci(rs["log_loss"], r, S)}
                    x = res[(t, v, c, name)]
                    base = "bench.%s.%s.%s.%s" % (bc.STRUCT[t], bc.VAR_ID[v], bc.CELL_ID[c], name)
                    label = name.replace("op_", "operator ").replace("scope_", "scope ").replace(".", ", ")
                    numbers = v == "raw" and name.count("_") == 1
                    note = "%d rows, %d clips%s" % (len(r), nclip, "; FLAG: n < 100 rows, too small to read" if small
                                                    else "")
                    term = "%s, %s, 500-clip benchmark, %s, %s items" % (vterm(v), bc.STRUCT_TERM[t],
                                                                         bc.CELL_TERM[c], label)
                    k = int(round(float(rs["correct"][r].sum())))
                    col.add(base + ".accuracy", acc, term + ", accuracy", "share right; CI: clip resamples in "
                            "weighted form (eval_bench's 1,000, seed 0)", POSTHOC, "C5", SRC[t], grid=not numbers,
                            n=int(len(r)), k=k, ci95=x["acc_ci"], ci_unit="clip" if x["acc_ci"] else None, note=note)
                    col.add(base + ".log_loss", ll, term + ", log loss", "mean -log p(label); CI as accuracy",
                            POSTHOC, "C5", SRC[t], grid=not numbers, n=int(len(r)), ci95=x["ll_ci"],
                            ci_unit="clip" if x["ll_ci"] else None, note=note)
                    for m, val in (("mean_conf", mc), ("ece", ece), ("bias", mc - acc)):
                        col.add(base + "." + m, val, term + ", " + {"mean_conf": "mean confidence",
                                                                    "ece": "ECE (equal-width bins)",
                                                                    "bias": "signed bias"}[m],
                                "eval_typed.ece (10 equal-width bins)" if m == "ece" else m.replace("_", " "),
                                POSTHOC, "C5", SRC[t], grid=True, n=int(len(r)), note=note)
    STATE["c5"] = res


# ---------------------------------------------------------------- C6 bootstrap unit audit

AUDIT = (
    ("500-clip benchmark: every metric, worst-rung ECE and paired difference (Table 3)", "film15_eval/eval_bench.py",
     "vidx, counts = et.boot_counts(clip, n_boot, seed)", "clip", "clip = d['video_id'], which holds clip ids"),
    ("500-clip benchmark: evidence diagnostic cells (§5.4), same draw counts", "film15_eval/eval_bench.py",
     'res["evidence"] = evidence_block(type_, p, y, view, clip, ev, vidx, counts, variants)', "clip",
     "the evidence block reuses the metrics' clip draw counts"),
    ("500-clip benchmark: hit - miss and local - global differences (supplementary_stats (b))",
     "film15_eval/report/supplementary_stats.py", 'cache[vw] = (idx, boot_weights(z["video_id"][idx]))', "clip",
     "boot_weights draws the sorted clip ids with default_rng(0), as analyze.video_counts"),
    ("500-clip benchmark: 30f - 16f paired differences (supplementary_stats (a))",
     "film15_eval/report/supplementary_stats.py", 'W = boot_weights(z["video_id"][i16])', "clip", ""),
    ("the resampler behind every eval_typed / eval_bench interval", "vcdm_typed/eval_typed.py",
     "return vidx, analyze.video_counts(len(vids), n_boot, seed)", "the ids passed in",
     "uniform draws of the distinct ids with replacement, seed 0, 1,000 resamples"),
    ("public tables: paired differences between heads (frozen heads, Table 2)", "vcdm_typed/eval_typed.py",
     'boot["%s_minus_%s:%s" % (a, b, score)] = boot_diff(dlt, d["video_id"]', "video", "public row video_id"),
    ("public 4-frame hit/miss windows (§5.4 primary test)", "vcdm_typed/eval_typed.py",
     '"d_accuracy": boot_diff(correct[h] - correct[m], vid, n_boot=n_boot, seed=seed)["pooled"]', "video",
     "vid = video_id of the hit rows of each pair"),
    ("public paired differences: eval_typed.boot_diff, used by every public difference above", "vcdm_typed/eval_typed.py",
     "def boot_diff(d, video_id, masks=None, n_boot=N_BOOT, seed=BOOT_SEED):", "video",
     "boot_counts(video_id, ...) on the video ids passed in"),
    ("public fixed-family overconfidence check", "vcdm_typed/eval_typed.py",
     "dg, dn = _draws(over, g, vidx, counts), _draws(over, nv, vidx, counts)", "video",
     "vidx, counts = boot_counts(video_id, ...) on the row video ids"),
    ("KL-LoRA paired differences (16f minus 0f per item)", "vcdm_lora/eval/eval_exp2.py",
     'out = et.boot_diff(dlt, vid, None, n_boot, seed)["pooled"]', "video", ""),
    ("KL-LoRA minus prior / matched controls (eval_exp2)", "vcdm_lora/eval/eval_exp2.py",
     'minus_prior = et.boot_diff(dlt, sub["video_id"]', "video", ""),
    ("matched controls: paired differences (same-split control)", "vcdm_lora/control/exp2_common.py",
     'out["%s_minus_%s:%s" % (a, b, score)] = et.boot_diff(dlt, d["video_id"]', "video", ""),
)


def c6(col):
    rows = []
    for family, path, code, unit, why in AUDIT:
        full = os.path.join(bc.PROJECT, path)
        with open(full) as f:
            lines = f.read().split("\n")
        hits = [i + 1 for i, x in enumerate(lines) if code in x]
        col.anchor("C6", "audit: '%s' found once in %s" % (code[:60], path), len(hits) == 1, "lines %s" % hits)
        rows.append([family, "%s:%s" % (path, ",".join(str(h) for h in hits) or "?"), unit, why])
    # every bootstrap call site in these files, so none is left out of the table
    sites = []
    for path in sorted({a[1] for a in AUDIT}):
        with open(os.path.join(bc.PROJECT, path)) as f:
            for i, x in enumerate(f.read().split("\n"), 1):
                if re.search(r"\b(boot_counts|boot_diff|boot_weights|video_counts)\(", x) and not \
                        re.match(r"\s*def ", x):
                    sites.append(("%s:%d" % (path, i), x.strip()))
    listed = {r[1] for r in rows}
    STATE["c6_sites"] = (sites, [(s, x) for s, x in sites if not any(
        s.split(":")[0] == l.split(":")[0] and s.split(":")[1] in l.split(":")[1].split(",") for l in listed)])
    # (b) three stored CIs recomputed with a minimal function through eval_bench's resampling code
    R = STATE["R"]
    recomputed = []

    def ll(type_, p, y):
        return {"log_loss": float(et.row_scores(p, y, type_)["log_loss"].mean())}

    def acc(type_, p, y):
        return {"accuracy": float(et.row_scores(p, y, type_)["correct"].mean())}
    S = STATE["choice"]
    cells = {"trained_rungs": S["cells"]["trained_rungs"]}
    pts, drs = eb.point_and_draws("choice", {"D_s3": S["p"]["D_s3"]}, S["y"], cells, {"D_s3": {"trained_rungs": True}},
                                  S["vidx"], S["counts"], ll)
    mine = [pts["D_s3"]["trained_rungs"]["log_loss"]] + eb.interval(drs["D_s3"]["trained_rungs"]["log_loss"])
    st = R["types"]["choice"]["metrics"]["D_s3"]["trained_rungs"]["log_loss"]
    recomputed.append(("Choice, Head D, pooled 0f-16f log loss", mine, [st["point"]] + st["ci95"]))
    S = STATE["noul"]
    cells = {"trained_rungs": S["cells"]["trained_rungs"]}
    pv = {v: S["p"][v] for v in ("E2_s3", "ctrl_D_s3")}
    pts, drs = eb.point_and_draws("noul", pv, S["y"], cells, {v: {"trained_rungs": True} for v in pv}, S["vidx"],
                                  S["counts"], ll)
    a, b = pts["E2_s3"]["trained_rungs"]["log_loss"], pts["ctrl_D_s3"]["trained_rungs"]["log_loss"]
    mine = [a - b] + eb.interval(drs["E2_s3"]["trained_rungs"]["log_loss"] - drs["ctrl_D_s3"]["trained_rungs"]["log_loss"])
    st = R["types"]["noul"]["differences"]["E2_s3_minus_ctrl_D_s3"]["trained_rungs"]["log_loss"]
    recomputed.append(("Yes/No, KL-LoRA minus matched Head D, pooled 0f-16f log loss (pre-registered comparison)",
                       mine, [st["point"]] + st["ci95"]))
    d = S["d"]
    hrows = np.where((d["view"] == "full_s") & (d["hit"] == 1))[0]
    pts, drs = eb.point_and_draws("noul", {"raw": S["p"]["raw"]}, S["y"], {"h": hrows}, {"raw": {"h": True}},
                                  S["vidx"], S["counts"], acc)
    mine = [pts["raw"]["h"]["accuracy"]] + eb.interval(drs["raw"]["h"]["accuracy"])
    st = R["types"]["noul"]["evidence"]["metrics"]["raw"]["hitmiss|full_s|hit"]["accuracy"]
    recomputed.append(("Yes/No, direct readout, 4f hit cell accuracy (evidence diagnostic)", mine,
                       [st["point"]] + st["ci95"]))
    for name, m, s in recomputed:
        col.anchor("C6", "stored CI reproduced exactly: %s" % name, m == s, "mine %s, stored %s" % (m, s))
    # (c) item-level vs clip-level CI width, pooled 0f-16f log loss
    widths = {}
    for t in bc.TYPES:
        S = STATE[t]
        ividx, icounts = et.boot_counts(S["d"]["item_id"], eb.N_BOOT, eb.BOOT_SEED)
        cells = {"trained_rungs": S["cells"]["trained_rungs"]}
        for v in ("raw", "D_s3"):
            pts, drs = eb.point_and_draws(t, {v: S["p"][v]}, S["y"], cells, {v: {"trained_rungs": True}}, ividx,
                                          icounts, ll)
            ci_item = eb.interval(drs[v]["trained_rungs"]["log_loss"])
            ci_clip = S["stored"]["metrics"][v]["trained_rungs"]["log_loss"]["ci95"]
            wi, wc = ci_item[1] - ci_item[0], ci_clip[1] - ci_clip[0]
            widths[(t, v)] = (ci_clip, ci_item, wc / wi)
            col.add("bench.%s.%s.pool016.log_loss_ci_width_ratio" % (bc.STRUCT[t], bc.VAR_ID[v]), wc / wi,
                    "%s, %s, 500-clip benchmark, pooled 0f-16f log loss: width of the clip-level 95 %% CI over the "
                    "width of the item-level one" % (vterm(v), bc.STRUCT_TERM[t]), "clip CI = the stored one "
                    "(eval_bench, clips resampled); item CI = the same code with items resampled (every rung row of a "
                    "drawn item kept; et.boot_counts on item_id, 1,000, seed 0)", POSTHOC, "C6", SRC[t],
                    note="clip CI [%.4f, %.4f], item CI [%.4f, %.4f]" % (ci_clip[0], ci_clip[1], ci_item[0],
                                                                        ci_item[1]))
    STATE["c6"] = {"rows": rows, "recomputed": recomputed, "widths": widths}
    col.add("bench.bootstrap.n_resamples", int(R["settings"]["n_boot"]), "500-clip benchmark: bootstrap resamples "
            "per interval", "results.json settings.n_boot (seed settings.seed); clips are the resampled unit",
            "config", "§4.4; C6", "film15_eval/results/results.json", note="seed %d" % R["settings"]["seed"])


# ---------------------------------------------------------------- C7 Score drift and count-0 predictions

def parse_kept_mass():
    """{(type, view): (median, share < 0.9, share < 0.5) as printed} of supplementary_stats.md (d)."""
    with open(SUPP_MD) as f:
        text = f.read()
    sec = text.split("## (d) kept mass", 1)[1].split("\n## ", 1)[0]
    out = {}
    views = None
    for line in sec.split("\n"):
        parts = [x.strip() for x in line.strip().strip("|").split("|")]
        if parts and parts[0] == "type":
            views = parts[1:]
        elif views and parts and parts[0] in bc.TYPES:
            for v, cell in zip(views, parts[1:]):
                out[(parts[0], v)] = tuple(x.strip() for x in cell.split("/"))
    return out


def c7(col):
    t = "score"
    S = STATE[t]
    d, y = S["d"], S["y"]
    out = {}
    for v in fh.VARIANTS[t]:
        for c in CELLS:
            if not S["defined"][v][c]:
                continue
            r = S["cells"][c]
            pv = S["p"][v][r]
            e = et.expected_level(pv)
            am = S["dec"][v][r]
            z = y[r] == 0
            out[(v, c)] = {"mean_expected": float(e.mean()), "mean_argmax": float(am.mean()),
                           "n_pred0": int((am == 0).sum()), "label0_mean_p0": float(pv[z, 0].mean()),
                           "n": int(len(r)), "n_label0": int(z.sum())}
            x = out[(v, c)]
            base = "bench.score.%s.%s" % (bc.VAR_ID[v], bc.CELL_ID[c])
            numbers = v in ("raw", "E2_s3")
            term = "%s, Score, 500-clip benchmark, %s" % (vterm(v), bc.CELL_TERM[c])
            col.add(base + ".mean_expected", x["mean_expected"], term + ", mean expected count",
                    "mean over rows of sum_l l p(l), l = 0..4 (eval_typed.expected_level)", POSTHOC, "C7; §5.3",
                    SRC[t], grid=not numbers, n=x["n"], note="true mean count 1.205 (mean label)")
            col.add(base + ".mean_argmax", x["mean_argmax"], term + ", mean predicted count (most probable level)",
                    "mean of the decided level (a tie to the higher level)", POSTHOC, "C7", SRC[t],
                    grid=not numbers, n=x["n"])
            col.add(base + ".n_pred0", x["n_pred0"], term + ", rows whose most probable count is 0",
                    "count of rows decided 0 (eval_typed.decisions)", POSTHOC, "C7; §5.3", SRC[t], grid=not numbers,
                    note="of %d rows (%d items with true count 0)" % (x["n"], x["n_label0"]))
            col.add(base + ".label0_mean_p0", x["label0_mean_p0"], term + ", mean p(0) on the items whose true count "
                    "is 0", "mean p(level 0) over rows with label 0", POSTHOC, "C7", SRC[t], grid=not numbers,
                    n=x["n_label0"])
    STATE["c7"] = out
    # kept mass of the direct readout (run A rows)
    rows, _ = fh.read_rows(bc.RUN_A)
    km = collections.defaultdict(list)
    for r in rows:
        km[(r["type"], r["view"])].append(float(r["kept_mass"]))
    stored = parse_kept_mass()
    mism = []
    off = {}
    for (ty, v), xs in sorted(km.items()):
        x = np.array(xs)
        printed = ("%.3f" % np.median(x), "%.3f" % (x < 0.9).mean(), "%.3f" % (x < 0.5).mean())
        if stored.get((ty, v)) != printed:
            mism.append(((ty, v), stored.get((ty, v)), printed))
        if ty == "score":
            off[v] = {"mean": float((1 - x).mean()), "gt010": (int((x < 0.9).sum()), len(x)),
                      "gt050": (int((x < 0.5).sum()), len(x))}
    col.require("C7", "kept mass per type x rung reproduces supplementary_stats.md (d) (median / share < 0.9 / "
                "share < 0.5, as printed)", not mism and len(stored) == 15, "%d cells; mismatches %s" % (
                    len(stored), mism[:3]))
    for v, o in off.items():
        base = "bench.score.direct.%s.offcand" % bc.CELL_ID[v]
        col.add(base + ".mean", o["mean"], "direct readout, Score, 500-clip benchmark, %s, mean off-candidate "
                "probability mass" % bc.CELL_TERM[v], "mean over rows of 1 - kept_mass (probability outside the five "
                "count tokens, run A)", POSTHOC, "C7; §5.3", "film15_eval/runs/run_a", n=o["gt010"][1],
                note="the tree's '0.2 % at 8f -> 9.2 % at 30f' is the share of rows with off-candidate mass > 0.1 "
                     "(next entry), not this mean")
        for g, thr in (("gt010", 0.1), ("gt050", 0.5)):
            k, n = o[g]
            col.add(base + "_%s.share" % g, k / float(n), "direct readout, Score, 500-clip benchmark, %s, share of "
                    "rows with off-candidate mass above %.1f" % (bc.CELL_TERM[v], thr), "share of run A Score rows "
                    "with kept_mass < %.1f (supplementary_stats.md (d))" % (1 - thr), POSTHOC, "C7; §5.3",
                    "film15_eval/runs/run_a", n=n, k=k)
    STATE["c7_off"] = off
    # anchors (MUST, C7)
    raw = {c: out[("raw", c)] for c in bc.RUNGS}
    met = S["stored"]["metrics"]["raw"]
    sp0, sp30 = met["none"]["spearman"]["point"], met["v30"]["spearman"]["point"]
    col.anchor("C7", "raw Spearman 0.267 (0f) and 0.695 (30f) (MUST)", bc.printed_match(sp0, "0.267") and
               bc.printed_match(sp30, "0.695"), "%.4f, %.4f" % (sp0, sp30))
    want = (("full_s", "1.401"), ("full_m", "1.690"), ("full_d", "1.849"), ("v30", "1.908"))
    col.anchor("C7", "raw mean expected count 1.401 (4f), 1.690 (8f), 1.849 (16f), 1.908 (30f) (MUST)",
               all(bc.printed_match(raw[c]["mean_expected"], w) for c, w in want),
               ", ".join("%s %.4f" % (bc.SHORT[c], raw[c]["mean_expected"]) for c in bc.RUNGS))
    tm = float(y[S["cells"]["full_d"]].mean())
    col.anchor("C7", "true mean count 1.205 (MUST)", bc.printed_match(tm, "1.205"), "%.4f" % tm)
    s8, s30 = off["full_m"]["gt010"], off["v30"]["gt010"]
    m8, m30 = off["full_m"]["mean"], off["v30"]["mean"]
    col.anchor("C7", "off-candidate 0.2 % (8f) and 9.2 % (30f) (MUST): reproduced by the share of rows with "
                     "off-candidate mass > 0.1 (kept_mass < 0.9); the mean mass is reported beside it",
               bc.printed_match(s8[0] / float(s8[1]), "0.2%") and bc.printed_match(s30[0] / float(s30[1]), "9.2%"),
               "share of rows: 8f %d/%d = %.2f %%, 30f %d/%d = %.2f %%; mean mass: 8f %.2f %%, 30f %.2f %%" % (
                   s8[0], s8[1], 100.0 * s8[0] / s8[1], s30[0], s30[1], 100.0 * s30[0] / s30[1], 100 * m8, 100 * m30))
    accs = {c: met[c]["accuracy"]["point"] for c in bc.RUNGS}
    at431 = [bc.SHORT[c] for c in bc.RUNGS if bc.printed_match(accs[c], "0.431")]
    at355 = [bc.SHORT[c] for c in bc.RUNGS if bc.printed_match(accs[c], "0.355")]
    col.anchor("C7", "exact accuracy 0.431 -> 0.355 (MUST; the rungs are named)", bool(at431) and bool(at355),
               "0.431 at %s, 0.355 at %s; every rung: %s" % (at431, at355, ", ".join(
                   "%s %.4f" % (bc.SHORT[c], accs[c]) for c in bc.RUNGS)))
    STATE["c7_acc"] = (accs, at431, at355)
    kl = {c: out[("E2_s3", c)]["n_pred0"] for c in bc.RUNGS}
    col.anchor("C7", "KL-LoRA predicts count 0 on 0 of 839 items at every rung (MUST)",
               all(x == 0 for x in kl.values()) and all(out[("E2_s3", c)]["n"] == 839 for c in bc.RUNGS),
               ", ".join("%s %d" % (bc.SHORT[c], kl[c]) for c in bc.RUNGS))


# ---------------------------------------------------------------- C8 twins

def c8(col):
    t = "noul"
    S = STATE[t]
    rel = STATE["rel"]
    pairs = collections.defaultdict(dict)
    for iid, it in rel.items():
        if it["primitive"] == "noul":
            pairs[it["pair_id"]][it["answer"]] = iid
    plist = sorted((p["yes"], p["no"]) for p in pairs.values())
    col.require("C8", "957 Yes/No pairs, each one true and one false claim (MUST)", len(plist) == 957 and
                all(len(p) == 2 for p in pairs.values()), "%d pairs" % len(plist))
    out = {}
    rule_diff = 0
    for v in fh.VARIANTS[t]:
        for c in bc.RUNGS:
            if not S["defined"][v][c]:
                continue
            it_ = [S["row"][(a, c)] for a, _ in plist]
            if_ = [S["row"][(b, c)] for _, b in plist]
            pt, pf = S["p"][v][it_, 1], S["p"][v][if_, 1]
            yt, yf = S["dec"][v][it_] == 1, S["dec"][v][if_] == 1
            rule_diff += int(((pt >= 0.5) != yt).sum() + ((pf >= 0.5) != yf).sum())
            x = twin_counts(pt, pf, yt, yf)
            out[(v, c)] = x
            base = "bench.yesno.%s.%s.twins" % (bc.VAR_ID[v], bc.CELL_ID[c])
            numbers = (v == "raw" and c in ("full_s", "full_d", "v30")) or (c == "full_d" and v in bc.TABLE3)
            term = "%s, Yes/No twin pairs, 500-clip benchmark, %s" % (vterm(v), bc.CELL_TERM[c])
            n = x["n_pairs"]
            for key, what, rec in (
                    ("true_higher", "share of pairs where the true claim gets the higher p(yes)",
                     "p(yes | true claim) > p(yes | false claim), strict; ties counted apart"),
                    ("yes_both", "share of pairs answered yes to both claims", "both decided yes"),
                    ("no_both", "share of pairs answered no to both claims", "both decided no"),
                    ("both_right", "share of pairs with both claims answered right",
                     "true claim decided yes and false claim decided no")):
                col.add("%s_%s.share" % (base, key), x[key] / float(n), "%s: %s" % (term, what),
                        rec + " (decisions: eval_typed.decisions, yes iff p(yes) >= p(no))", POSTHOC, "C8", SRC[t],
                        grid=not numbers, n=n, k=x[key], source_keys="p__%s; view %s; pairs by pair_id" % (v, c))
            col.add(base + "_ties.n_pairs", x["ties"], "%s: pairs with equal p(yes) for both claims" % term,
                    "p(yes | true) == p(yes | false)", POSTHOC, "C8", SRC[t], grid=not numbers)
    col.anchor("C8", "the twin decisions agree with p(yes) >= 0.5 on every row", rule_diff == 0,
               "%d disagreements" % rule_diff)
    STATE["c8"] = out
    for c, w in (("full_s", "66.8%"), ("full_d", "79.7%"), ("v30", "83.5%")):
        x = out[("raw", c)]
        col.anchor("C8", "raw: true twin higher in %s of pairs at %s (MUST)" % (w, bc.SHORT[c]),
                   bc.printed_match(x["true_higher"] / 957.0, w), "%d of 957 (%.2f %%), ties %d" % (
                       x["true_higher"], 100 * x["true_higher"] / 957.0, x["ties"]))
    for v, w, k in (("raw", "48.0%", 459), ("T_global", "48.0%", None), ("D_s3", "57.7%", None),
                    ("E2_s3", "65.3%", None)):
        x = out[(v, "full_d")]
        col.anchor("C8", "16f yes to both: %s %s%s (MUST)" % (vterm(v), w, "" if k is None else " (%d of 957)" % k),
                   bc.printed_match(x["yes_both"] / 957.0, w) and (k is None or x["yes_both"] == k),
                   "%d of 957 (%.2f %%)" % (x["yes_both"], 100 * x["yes_both"] / 957.0))


# ---------------------------------------------------------------- C9 constant guess

def c9(col):
    out = {}
    for t, printed in (("noul", "0.693"), ("choice", "1.386"), ("score", "1.265")):
        S = STATE[t]
        y = S["y"][S["cells"]["full_d"]]
        K = S["p"]["raw"].shape[1]
        q = np.bincount(y, minlength=K) / float(len(y))
        ll = float(-(q[y] if False else np.log(q[y])).mean())
        onehot = np.eye(K)[y]
        if t == "noul":
            brier = float(((q[1] - y) ** 2).mean())
        elif t == "choice":
            brier = float(((q[None, :] - onehot) ** 2).sum(1).mean())
        else:
            F = np.cumsum(q)[None, :-1]
            O = np.cumsum(onehot, axis=1)[:, :-1]
            brier = float(((F - O) ** 2).sum(1).mean())
        maj = float(q.max())
        out[t] = {"q": q, "log_loss": ll, "entropy": float(-(q * np.log(q)).sum()), "brier_or_rps": brier,
                  "majority": maj, "lnK": float(np.log(K)), "n": int(len(y))}
        col.anchor("C9", "%s oracle constant guess log loss %s (MUST)" % (bc.STRUCT_TERM[t], printed),
                   bc.printed_match(ll, printed), "%.6f (label shares %s)" % (ll, np.round(q, 6).tolist()))
    # cross-check against bench_tables' entries when that file exists
    path = os.path.join(bc.OUT, "bench_numbers.json")
    if os.path.exists(path):
        with open(path) as f:
            mine = {e["id"]: e["value"] for e in json.load(f)}
        for t in bc.TYPES:
            s = bc.STRUCT[t]
            pairs = [("log_loss", out[t]["log_loss"]), ("accuracy", out[t]["majority"])]
            pairs.append(("brier" if t != "score" else "rps", out[t]["brier_or_rps"]))
            got = [(m, mine.get("bench.%s.const.pool016.%s" % (s, m)), v) for m, v in pairs]
            col.anchor("C9", "%s: bench_tables' constant-guess entries = this plain-numpy recomputation" %
                       bc.STRUCT_TERM[t], all(g is not None and abs(g - v) < 1e-12 for _, g, v in got),
                       "; ".join("%s %s vs %.6f" % (m, g, v) for m, g, v in got))
    else:
        # not a failure of these numbers (the MUST anchors above stand alone): run_all.sh runs bench_checks.py before
        # bench_tables.py, so on a clean out/ the file does not exist yet; say so in the log and the report
        STATE["c9_xcheck"] = "NOT RUN: out/bench_numbers.json is missing (run bench_tables.py, then this script)"
        bc.log("WARNING: C9 cross-check " + STATE["c9_xcheck"])
    STATE["c9"] = out


# ---------------------------------------------------------------- report

def report(col):
    S = STATE
    L = ["# Part D: post hoc checks C3-C9 (paper/verify/bench_checks.py)", "",
         "All post hoc. Decision rule: most probable candidate, a tie to the later one; confidence = the decided "
         "candidate's probability.", "", "## Tree numbers owned by this script: tree -> verified", ""]
    allent = {e["id"]: e for e in col.entries}
    rows = []
    for i, (tv, sec, owner) in bc.TREE.items():
        if owner != SCRIPT:
            continue
        e = allent.get(i)
        if e is None:
            rows.append([sec, i, tv, "(not emitted)", "**MISSING**"])
            continue
        v = e["value"]
        shown = "%.2f%%" % (100 * v) if tv.endswith("%") else ("%d" % v if isinstance(v, int) else "%.4f" % v)
        if e["k"] is not None:
            shown += " (%d/%d)" % (e["k"], e["n"])
        rows.append([sec, i, tv, shown, "match" if bc.printed_match(v, tv) else "**CHANGED**"])
    L += [bc.md_table(["section", "id", "tree", "verified", "match"], rows), ""]
    if "c3" in S:
        c3o = S["c3"]
        L += ["## C3. Promise vs delivery (pooled 0f-16f and 0f; confidence >= threshold)", ""]
        for t in bc.TYPES:
            rws = []
            for v in fh.VARIANTS[t]:
                r = [vterm(v)]
                for c in ("trained_rungs", "none"):
                    for thr in THRESHOLDS:
                        x = c3o.get((t, v, c, thr))
                        r.append("NA" if x is None else ("%d: %s" % (x["n_rows"], "-" if not x["n_rows"] else
                                                                      "%.1f %%" % (100 * x["accuracy"]))))
                rws.append(r)
            L += ["### %s (rows at or above: count: share right)" % bc.STRUCT_TERM[t], "",
                  bc.md_table(["variant"] + ["pool %.1f" % x for x in THRESHOLDS] + ["0f %.1f" % x for x in
                                                                                    THRESHOLDS], rws), ""]
        yn = [(vterm(v), c3o[("noul", v, "trained_rungs", 0.9)]) for v in fh.VARIANTS["noul"]]
        reach = [n for n, x in yn if x["n_rows"] and x["accuracy"] >= 0.9]
        L += ["- Prediction 'on Yes/No no variant's >= 0.9 slab reaches 90 %% right (pooled 0f-16f)': %s (%s)." % (
            "held" if not reach else "NOT held: " + ", ".join(reach),
            ", ".join("%s %s" % (n, "no rows" if not x["n_rows"] else "%.1f %% of %d" % (100 * x["accuracy"],
                                                                                       x["n_rows"])) for n, x in yn)),
              ""]
    if "c4" in S:
        c = S["c4"]
        fl = c["flags"]
        L += ["## C4. Text-solvable Choice items (0 frames)", "",
              "- Raw 0f accuracy %.4f; flags: right under the direct readout %d, under both the direct readout and "
              "KL-LoRA (strict) %d, direct readout right with p >= 0.9 %d (of 1,507). File: "
              "out/text_solvable_choice_items.csv." % (c["acc0"], fl["raw"].sum(), fl["strict"].sum(),
                                                       fl["conf"].sum()), ""]
        for key in ("operator", "scope", "brief_version"):
            L.append("- strict by %s: %s" % (key, ", ".join("%s %d/%d" % (g, a, b) for g, (a, b) in
                                                            c["breakdown"]["strict"][key].items())))
        rws = []
        for v, o in c["sens"].items():
            rws.append([vterm(v)] + ["%.4f -> %.4f (%+.4f)" % (o[k][0], o[k][1], o[k][1] - o[k][0]) if k in o else
                                     "NA" for k in (("trained_rungs", "log_loss"), ("trained_rungs", "ece"),
                                                    ("full_d", "accuracy"))])
        L += ["", "Without the %d strict items (all items -> without):" % c["n_drop"], "",
              bc.md_table(["variant", "pooled log loss", "pooled ECE", "16f accuracy"], rws), ""]
        s = c["sens"]
        drop16 = s["raw"][("full_d", "accuracy")][0] - s["raw"][("full_d", "accuracy")][1]
        up = all(o[("trained_rungs", "log_loss")][1] > o[("trained_rungs", "log_loss")][0] for o in s.values()
                 if ("trained_rungs", "log_loss") in o)
        order = lambda k: [v for v, _ in sorted(((v, o[("trained_rungs", "log_loss")][k]) for v, o in s.items()  # noqa
                                                 if v in bc.TABLE3), key=lambda x: x[1])]
        pll = lambda v, k: s[v][("trained_rungs", "log_loss")][k]  # noqa
        # the prediction's order is a block: the three learned heads (about tied) < 1-Temp < raw
        block = [max(pll(v, k) for v in bc.LEARNED) < pll("T_global", k) < pll("raw", k) for k in (0, 1)]
        L += ["- Prediction '400-520 items right at 0f under both': %s (%d)." % (
                  "held" if 400 <= fl["strict"].sum() <= 520 else "NOT held", fl["strict"].sum()),
              "- Prediction 'excluding them lowers raw 16f accuracy by 3-8 points': %s (%.1f points)." % (
                  "held" if 3 <= 100 * drop16 <= 8 else "NOT held", 100 * drop16),
              "- Prediction 'raises every variant's pooled log loss': %s." % ("held" if up else "NOT held"),
              "- Prediction 'leaves the order (Head A ~ Head D ~ KL-LoRA < 1-Temp < raw) unchanged', read as the "
              "block (every learned head below 1-Temp, 1-Temp below the direct readout): all items %s, without %s "
              "(%s)." % (block[0], block[1], "held" if all(block) else "NOT held"),
              "- Exact pooled log-loss order of the Table 3 variants (the prediction treats the three learned heads as "
              "about tied), all items: %s; without: %s (%s)." % (
                  " < ".join(vterm(v) for v in order(0)), " < ".join(vterm(v) for v in order(1)),
                  "unchanged" if order(0) == order(1) else "changed inside the learned-head block" if all(block)
                  else "CHANGED"), ""]
    if "c5" in S:
        res = S["c5"]
        L += ["## C5. Operator and scope slices (direct readout; every variant in the grid file)", ""]
        for t in bc.TYPES:
            rws = []
            for (tt, v, c, name), x in sorted(res.items()):
                if tt != t or v != "raw":
                    continue
                rws.append([bc.SHORT[c], name, x["n"], x["clips"], "%.3f%s" % (x["acc"], bc.fmt_ci(x["acc_ci"])),
                            "%.3f" % x["conf"], "%.3f%s" % (x["ll"], bc.fmt_ci(x["ll_ci"])), "%.3f" % x["ece"],
                            "%+.3f" % x["bias"], "n < 100" if x["small"] else ""])
            L += ["### %s" % bc.STRUCT_TERM[t], "", bc.md_table(["cell", "slice", "rows", "clips", "accuracy",
                                                                  "mean conf", "log loss", "ECE", "bias", "flag"],
                                                                 rws), ""]
        cmp_ = []
        for v in fh.VARIANTS["choice"]:
            for c in ("full_d", "trained_rungs"):
                a, b = res.get(("choice", v, c, "op_count")), res.get(("choice", v, c, "op_order"))
                if a and b:
                    cmp_.append((vterm(v), bc.SHORT[c], a["acc"] < b["acc"], a["acc"], b["acc"]))
        # items per operator at 16f (one row per item there)
        nop = lambda t, o: res[(t, "raw", "full_d", "op_" + o)]["n"] if (t, "raw", "full_d", "op_" + o) in res else 0  # noqa
        if not cmp_:
            verdict = "not testable: Choice has no count items (count items: %s)" % ", ".join(
                "%s %d" % (bc.STRUCT_TERM[t], nop(t, "count")) for t in bc.TYPES)
        else:
            verdict = "%s (%s)" % ("held in every variant and cell" if all(x[2] for x in cmp_) else
                                   "NOT held everywhere", "; ".join("%s %s: count %.3f vs order %.3f" % (
                                       a, b, d_, e) for a, b, _, d_, e in cmp_))
        # single-level slices of the direct readout under 100 rows, computed (not asserted)
        small = sorted({(t, c, name) for (t, v, c, name), x in res.items()
                        if v == "raw" and name.count("_") == 1 and x["small"]})
        rc = [(t, c, name, res[(t, "raw", c, name)]["small"]) for t in bc.TYPES for c in ("full_d", "trained_rungs")
              for name in ("op_role", "op_causal") if (t, "raw", c, name) in res]
        L += ["- Prediction 'count items are less accurate than order items on Choice': %s." % verdict,
              "- Prediction 'role and causal cells are too small to read (n < 100 rows per cell)': %s; role/causal "
              "cells present: %s." % ("held" if rc and all(x[3] for x in rc) else "NOT held",
                                      ", ".join("%s %s %s %s (%d rows)" % (
                                          bc.STRUCT_TERM[t], bc.SHORT[c], n, "small" if f else "NOT small",
                                          res[(t, "raw", c, n)]["n"]) for t, c, n, f in rc)),
              "- Every single-level slice of the direct readout under 100 rows: %s." % (
                  ", ".join("%s %s %s (%d)" % (bc.STRUCT_TERM[t], bc.SHORT[c], n, res[(t, "raw", c, n)]["n"])
                            for t, c, n in small) or "none"), ""]
    if "c6" in S:
        c = S["c6"]
        L += ["## C6. Which unit each CI family resamples", "",
              bc.md_table(["CI family", "file:line", "resampled unit", "how"], c["rows"]), "",
              "Every other bootstrap call in these files (file:line, code), for completeness:", ""] + [
                  "- %s: `%s`" % (s, x) for s, x in S["c6_sites"][1]] + ["",
              "Stored CIs recomputed with a minimal function through eval_bench.point_and_draws (bench_tables.py "
              "reproduces every stored value bitwise as well):", ""]
        L += ["- %s: recomputed %s; stored %s; %s" % (n, ["%.6f" % x for x in m], ["%.6f" % x for x in s],
                                                       "identical" if m == s else "DIFFERENT")
              for n, m, s in c["recomputed"]]
        L += ["", "Clip-level vs item-level CI width, pooled 0f-16f log loss (prediction: 1.2-2.0x):", ""]
        L += ["- %s, %s: clip [%.4f, %.4f], item [%.4f, %.4f], ratio %.2f (%s)" % (
            bc.STRUCT_TERM[t], vterm(v), a[0], a[1], b[0], b[1], r, "in range" if 1.2 <= r <= 2.0 else "OUT of range")
            for (t, v), (a, b, r) in sorted(c["widths"].items())]
        L += [""]
    if "c7" in S:
        o = S["c7"]
        rws = []
        for v in fh.VARIANTS["score"]:
            r = [vterm(v)]
            for c in bc.RUNGS:
                x = o.get((v, c))
                r.append("NA" if x is None else "%.3f / %.3f / %d / %.3f" % (x["mean_expected"], x["mean_argmax"],
                                                                            x["n_pred0"], x["label0_mean_p0"]))
            rws.append(r)
        accs, a431, a355 = S["c7_acc"]
        raw_e = [o[("raw", c)]["mean_expected"] for c in ("none", "full_s", "full_m", "full_d", "v30")]
        mono0 = all(a < b for a, b in zip(raw_e, raw_e[1:]))
        mono4 = all(a < b for a, b in zip(raw_e[1:], raw_e[2:]))
        L += ["## C7. Score drift (mean expected count / mean argmax count / rows predicting 0 / mean p(0) on "
              "count-0 items)", "", bc.md_table(["variant"] + [bc.SHORT[c] for c in bc.RUNGS], rws), "",
              "- Direct readout mean expected count, 0f -> 4f -> 8f -> 16f -> 30f: %s; monotone from 0f: %s; "
              "monotone from 4f: %s." % (" -> ".join("%.3f" % x for x in raw_e), mono0, mono4),
              "- Direct readout exact accuracy by rung: %s; 0.431 is %s and 0.355 is %s." % (
                  ", ".join("%s %.4f" % (bc.SHORT[c], accs[c]) for c in bc.RUNGS), a431, a355),
              "- Direct readout off-candidate mass by rung (mean; share of rows > 0.1; share > 0.5): %s." % (
                  "; ".join("%s %.4f, %.2f %%, %.2f %%" % (bc.SHORT[v], x["mean"], 100.0 * x["gt010"][0] /
                                                          x["gt010"][1], 100.0 * x["gt050"][0] / x["gt050"][1])
                            for v, x in S["c7_off"].items())), ""]
    if "c8" in S:
        o = S["c8"]
        rws = []
        for v in fh.VARIANTS["noul"]:
            r = [vterm(v)]
            for c in bc.RUNGS:
                x = o.get((v, c))
                r.append("NA" if x is None else "%.1f / %d / %.1f / %.1f / %.1f" % (
                    100 * x["true_higher"] / 957.0, x["ties"], 100 * x["yes_both"] / 957.0,
                    100 * x["no_both"] / 957.0, 100 * x["both_right"] / 957.0))
            rws.append(r)
        L += ["## C8. Twin pairs (957; %% true higher / ties / %% yes to both / %% no to both / %% both right)", "",
              bc.md_table(["variant"] + [bc.SHORT[c] for c in bc.RUNGS], rws), ""]
    if "c9" in S:
        L += ["## C9. Oracle constant guess (plain numpy)", ""]
        for t, x in S["c9"].items():
            L.append("- %s: label shares %s; log loss %.6f (ln K = %.6f, difference %.2e); %s %.6f; majority "
                     "accuracy %.6f" % (bc.STRUCT_TERM[t], np.round(x["q"], 6).tolist(), x["log_loss"], x["lnK"],
                                        x["log_loss"] - x["lnK"], "RPS" if t == "score" else "Brier",
                                        x["brier_or_rps"], x["majority"]))
        L += ["- Cross-check against bench_tables' constant-guess entries: %s." % S.get(
            "c9_xcheck", "run (see the anchor list)"), ""]
    col.md.append("\n".join(L))


def main():
    col = bc.Collector(SCRIPT)
    col.run("load", lambda: load(col))
    if all(t in STATE for t in bc.TYPES):
        for name, fn in (("C3", c3), ("C4", c4), ("C5", c5), ("C6", c6), ("C7", c7), ("C8", c8), ("C9", c9)):
            col.run(name, lambda fn=fn: fn(col))
    col.run("report", lambda: report(col))
    return bc.finish(col, "bench_checks_numbers.json", "bench_checks_grid.json", "30_bench_checks",
                     extra_files=(os.path.relpath(CSV_OUT, bc.VERIFY),) if os.path.exists(CSV_OUT) else ())


if __name__ == "__main__":
    sys.exit(main())
