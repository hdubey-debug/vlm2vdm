#!/usr/bin/env python3
"""Check C2 of EXPECTATIONS_CPU_CHECKS_20261206.md: the full-clip-only 1-Temp breakdown (post hoc; CPU only).

  cd <project root>
  srun --partition=compute --exclude='compute[005-007]' -c 8 --mem=32G -t 90 \
       env PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B paper/verify/fullclip_temp.py > paper/verify/logs/<name>.log

Outputs, written only after every anchor below has passed (a failed anchor exits 1 and writes nothing):
  out/fullclip_temp_numbers.json   INTERFACE §1 entries
  out/fullclip_temp_report.md      tables, fitted temperatures, the C2 verdict

The reference 1-Temp (code name T_global; vcdm_typed SPEC §7 and SPEC_ERRATA E8; heads_typed.fit_type, called by
eval_typed.fit_type_from_run) is one temperature per decision type:
  rows       the TRAIN rows of the type's stored run (vcdm_typed/runs/mass_{ch,nu,sc}_20261129), all 10 grid views
             (Choice and Yes/No: NExT-QA train; Score: LSVQ, NExT-QA counts and Perception Test counts train)
  weights    heads_typed.row_weights: view weight (1 for full and no-frame views, 0.5 for half views) x a per-dataset
             factor that gives every dataset the same total weight
  objective  heads_typed.fit_head(form, "T", rows, weights, lam=0.0), the weighted mean over rows of
             Choice    -log softmax(cand_logp / T)[label]
             ordered   (Yes/No L = 2, Score L = 5) the sum over k = 2..L of the binary log loss of sigmoid(s_k / T) for
                       the event level >= k, s_k = log P_raw(level >= k) - log P_raw(level < k)
             solved by Newton with step halving on tau = 1/T; a fitted tau <= 0 (clipped by E8) stops this script.
Variants (the same function; only the rows differ):
  temp1          train rows, all 10 grid views: the refit of the reference
  fulltemp1      train rows, 16-frame full view only (code view full_d): C2's primary design, named before looking
  temp1_val      val rows, all 10 grid views (Choice, Yes/No: NExT-QA val; Score: the run's val rows of its three
                 datasets, the rows of the heads' held-out validation rescaling)
  fulltemp1_val  val rows, 16-frame full view only
Prediction: heads_typed.predict_type with the variant's head in the T_global slot (labels removed first, as
frozen_heads.predict does), then eval_typed.head_probs: the path of eval_typed.evaluate_rows and frozen_heads.predict.

Evaluation
  public     every set the stored tables report except the Milestone 2 Noul sets (Choice: NExT-QA test, Perception Test;
             Yes/No: NExT-QA test, VideoCon; Score: LSVQ, NExT-QA counts, Perception Test counts); cells f16, f8, f4,
             f0 (code views full_d, full_m, full_s, none) and grid (the 10 grid views pooled, unweighted, as
             eval_typed.part_masks 'grid' and tables_typed.txt)
  benchmark  the 500-clip benchmark rows of film15_eval/runs/run_a (cand_logp); rungs f30, f16, f8, f4, f0 (v30, full_d,
             full_m, full_s, none) and pool016 (the four trained rungs pooled, eval_bench 'trained_rungs')
  metrics    log loss (-log p(label), p clipped at 1e-12), ECE (eval_typed.ece: top label, 10 equal-width bins), signed
             bias (mean confidence - accuracy), mean confidence, accuracy (all from eval_typed.row_scores)
  intervals  on the per-row differences fulltemp1 - temp1 and fulltemp1_val - temp1_val of log loss and bias.
             Public: eval_typed.boot_diff (1,000 resamples of the set's videos, seed 0). Benchmark:
             eval_bench.point_and_draws (1,000 resamples of the type's clips, eval_typed.boot_counts, seed 0, every
             variant on the same resamples); CI = percentile interval of the paired draw differences (eval_bench.differences)
Anchors (each exits 1 when it fails)
  MUST  the refit 1-Temp equals the stored T_global per type (|dT| < 1e-3)
  MUST  the stored public metrics of 1-Temp (and of the direct readout) on every stored set and part (|d| < 1e-6)
  MUST  the stored frozen-bundle 1-Temp through this path gives p__T_global of film15_eval/results/preds_*.npz
        (max |dp| < 1e-6); so does the refit
        the full-view temperature equals the stored per-view temperature of the 16-frame full view
        (results_typed.json fit.T_view.full_d.T, |dT| < 1e-3), reproduces its stored public metrics there and
        p__T_view on the benchmark's 16f rows (< 1e-6): this anchors the view filter itself
        the video bootstrap reproduces the stored fixed-family overconfidence intervals of 1-Temp (< 1e-6)
        the clip bootstrap reproduces the stored benchmark intervals of 1-Temp and of 1-Temp - direct readout (< 1e-6)
        no temperature changes a Choice or Yes/No decision (accuracy is a property of the readout)
Ids: pub.<structure>.<dataset>.<variant>.<cell>.<metric>, bench.<structure>.<variant>.<cell>.<metric>,
fit.<structure>.<variant>.t (the brief's ".T" in lower case: INTERFACE §2 ids are lowercase). The reproduced reference
is named temp1_ref in pub. and bench. ids, so no id repeats a cell another script owns (Table 2:
pub.<s>.<d>.temp1.grid.*; Table 3: bench.<s>.temp1.*).
"""
import json
import os
import re
import socket
import sys
import time

sys.dont_write_bytecode = True          # never write .pyc files into the read-only project packages
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
FILM = os.path.join(PROJECT, "film15_eval")
if FILM not in sys.path:
    sys.path.insert(0, FILM)
import numpy as np  # noqa: E402
import frozen_heads as fh  # noqa: E402  (puts vcdm_typed and vlm2vcdm on the path)
import eval_bench as eb  # noqa: E402

ht, et = fh.ht, fh.et

SCRIPT = "paper/verify/fullclip_temp.py"
OUT_JSON = os.path.join(HERE, "out", "fullclip_temp_numbers.json")
OUT_MD = os.path.join(HERE, "out", "fullclip_temp_report.md")
BENCH_RUN = os.path.join(FILM, "runs", "run_a")
BENCH_RESULTS = os.path.join(FILM, "results", "results.json")
N_BOOT, SEED = 1000, 0                  # the stored bootstraps' settings (anchored below)
TOL_T, TOL = 1e-3, 1e-6

TYPES = ("choice", "noul", "score")     # Choice and Yes/No are primary; Score is secondary
SID = {"choice": "choice", "noul": "yesno", "score": "score"}
STERM = {"choice": "Choice", "noul": "Yes/No", "score": "Score (secondary)"}
FULL = "full_d"
VARIANTS = (("temp1", "train", None), ("fulltemp1", "train", FULL), ("temp1_val", "val", None),
            ("fulltemp1_val", "val", FULL))
VNAMES = tuple(v for v, _, _ in VARIANTS)
ID_VARIANT = {"temp1": "temp1_ref", "fulltemp1": "fulltemp1", "temp1_val": "temp1_val",
              "fulltemp1_val": "fulltemp1_val"}
DIFFS = (("fulltemp1", "temp1"), ("fulltemp1_val", "temp1_val"))
METRICS = ("log_loss", "ece", "bias", "mean_conf", "accuracy")
DIFF_METRICS = ("log_loss", "bias")
PUB_SETS = {"choice": (("test", "nextqa", "nextqa"), ("transfer", "perception_test", "pt")),
            "noul": (("test", "nextqa", "nextqa"), ("transfer", "videocon", "videocon")),
            "score": (("test", "lsvq", "lsvq"), ("test", "nextqa", "nextqa_counts"),
                      ("test", "perception_test", "pt_counts"))}
PUB_CELLS = (("f16", "full_d"), ("f8", "full_m"), ("f4", "full_s"), ("f0", "none"), ("grid", None))
BENCH_CELLS = (("f30", "v30"), ("f16", "full_d"), ("f8", "full_m"), ("f4", "full_s"), ("f0", "none"),
               ("pool016", "trained_rungs"))
STORED_BENCH = ("log_loss", "bias", "accuracy", "mean_conf")     # results.json stores these (its ECE is equal-mass)

DATASET_TERM = {"nextqa": "NExT-QA test", "pt": "Perception Test (transfer)", "videocon": "VideoCon (transfer)",
                "lsvq": "LSVQ test", "nextqa_counts": "NExT-QA counts test", "pt_counts": "Perception Test counts test"}
CELL_TERM = {"pub": {"f16": "16-frame full view (16f)", "f8": "8-frame full view (8f)",
                     "f4": "4-frame full view (4f)", "f0": "no frames (0f)", "grid": "10 grid views pooled"},
             "bench": {"f30": "30f", "f16": "16f", "f8": "8f", "f4": "4f", "f0": "0f", "pool016": "pooled 0f-16f"}}
METRIC_TERM = {"log_loss": "log loss", "ece": "ECE (top label, 10 equal-width bins)",
               "bias": "signed bias (mean confidence minus accuracy)", "mean_conf": "mean confidence",
               "accuracy": "accuracy"}
METRIC_RECIPE = {"log_loss": "mean of -log p(label), p clipped at 1e-12 (eval_typed.row_scores)",
                 "ece": "eval_typed.ece: top-label confidence in 10 equal-width bins on [0, 1] (1.0 in the last), "
                        "sum over bins of (bin share) |accuracy - mean confidence|",
                 "bias": "mean top-label confidence minus accuracy (eval_typed.row_scores)",
                 "mean_conf": "mean top-label confidence (eval_typed.row_scores)",
                 "accuracy": "share of rows whose most probable candidate (ties to the later one, "
                             "eval_typed.decisions) is the label"}
# the tree's printed numbers for exactly these quantities (MASTER_TREE §5.2, §5.3); every other entry has none
TREE = {"pub.choice.nextqa.temp1_ref.grid.log_loss": "0.808", "pub.choice.pt.temp1_ref.grid.log_loss": "0.754",
        "pub.yesno.nextqa.temp1_ref.grid.log_loss": "0.523", "pub.yesno.videocon.temp1_ref.grid.log_loss": "0.712",
        "pub.score.lsvq.temp1_ref.grid.log_loss": "2.129", "bench.choice.temp1_ref.pool016.log_loss": "1.104",
        "bench.yesno.temp1_ref.pool016.log_loss": "0.672", "bench.score.temp1_ref.pool016.log_loss": "1.435",
        "bench.score.temp1_ref.f16.log_loss": "1.365"}

BANNED = ("Experiment 1", "Experiment 2", "Exp 1", "Exp 2", "Milestone", "Route 1", "Route 2", "Route 3", "Noul",
          "VCDM", "Step 3", "step 3", "readout+T", "win4", "full_d", "full_m", "full_s", "LODO-S3", "T_view",
          "T_global", "L_s3", "Lc_s3", "A_s3", "D_s3", "E2_s3", "ctrl_D_s3", "film15", "credence",
          "bounded evidential probability", "Empirical Certainty", "Epistemic Risk")      # INTERFACE §4
ID_RE = re.compile(r"^[a-z0-9_]+(\.[a-z0-9_]+)+$")
STATUSES = ("pre-registered", "measured", "post hoc", "config")


class AnchorFailed(Exception):
    pass


def rel(path):
    return os.path.relpath(path, PROJECT)


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------- entries

def make_entry(id_, value, n, k, ci, ci_unit, paper_term, source, source_keys, recipe, status, tree_value=None,
               note=""):
    """One INTERFACE §1 entry, checked: lowercase dotted id; no banned string (any case) in the id or the paper term;
    a finite value; a known status; an interval only with its unit."""
    if not ID_RE.match(id_):
        raise ValueError("id %r is not lowercase and dotted" % id_)
    for field, text in (("id", id_), ("paper_term", paper_term)):
        hit = [b for b in BANNED if b.lower() in text.lower()]
        if hit:
            raise ValueError("%s %r holds banned string(s) %s" % (field, text, hit))
    if isinstance(value, np.integer):
        value = int(value)
    elif isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError("%s: value %r is not a finite number" % (id_, value))
    if status not in STATUSES:
        raise ValueError("%s: status %r" % (id_, status))
    if (ci is None) != (ci_unit is None) or (ci_unit is not None and ci_unit not in ("clip", "video")):
        raise ValueError("%s: an interval needs its unit (clip or video) and a unit needs an interval" % id_)
    if ci is not None:
        if len(ci) != 2 or not all(x is not None and np.isfinite(x) for x in ci) or ci[0] > ci[1]:
            raise ValueError("%s: interval %r" % (id_, ci))
        ci = [float(ci[0]), float(ci[1])]
    return {"id": id_, "value": value, "n": n, "k": k, "ci95": ci, "ci_unit": ci_unit, "paper_term": paper_term,
            "source": source, "source_keys": source_keys, "script": SCRIPT, "recipe": recipe, "status": status,
            "section": "§5.4", "tree_value": tree_value, "note": note}


# ---------------------------------------------------------------- anchors

class Anchors:
    def __init__(self, log):
        self.rows, self.log = [], log

    def check(self, name, worst, tol, must=False):
        worst = float(worst)
        ok = bool(np.isfinite(worst) and worst <= tol)
        self.rows.append({"name": name, "worst": worst, "tol": tol, "must": must, "ok": ok})
        self.log("%s %s: %s (max |d| %.3g, tolerance %.0e)" % ("MUST" if must else "anchor", "ok" if ok else "FAILED",
                                                                name, worst, tol))
        if not ok:
            raise AnchorFailed("%s%s: max |d| %.6g > %.0e" % ("MUST " if must else "", name, worst, tol))


# ---------------------------------------------------------------- rows, fits, predictions

def fit_temperature(d, split, view=None):
    """One 1-Temp exactly as eval_typed.fit_type_from_run and heads_typed.fit_type fit T_global, on the rows of one
    split (and, with view, of that view only): heads_typed.row_weights on those rows, heads_typed.fit_head 'T',
    lam 0. Returns (head, info)."""
    m = np.asarray(d["split"]) == split
    if view is not None:
        m &= np.asarray(d["view"]) == view
    if not m.any():
        raise AnchorFailed("no %s rows%s to fit on" % (split, "" if view is None else " of view " + view))
    sub = ht.subset(d, m)
    head, _ = ht.fit_head(d["form"], "T", sub, ht.row_weights(sub["weight"], sub["dataset"]), lam=0.0)
    info = {"split": split, "views": sorted(set(sub["view"].tolist())), "n_rows": int(m.sum()),
            "n_videos": int(len(set(sub["video_id"].tolist()))),
            "datasets": {ds: int((sub["dataset"] == ds).sum()) for ds in sorted(set(sub["dataset"].tolist()))}}
    return head, info


def temp_probs(head, d):
    """(p of the direct readout, p of the temperature `head`) for the rows of d: heads_typed.predict_type with the head
    in its T_global slot (labels removed first, as frozen_heads.predict does), then eval_typed.head_probs."""
    base = {k: v for k, v in d.items() if k not in ("label", "h", "x")}
    logits, _ = ht.predict_type({"form": d["form"], "T_global": head, "T_view": {}, "heads": {}}, base)
    p = et.head_probs(d["form"], {"raw": logits["raw"], "T": logits["T_global"]})
    return p["raw"], p["T"]


def metric_values(type_, p, y):
    """The five C2 metrics of one set of rows (also the statistic of eval_bench.point_and_draws)."""
    rs = et.row_scores(np.asarray(p, dtype=np.float64), np.asarray(y, dtype=int), type_)
    acc, conf = float(rs["correct"].mean()), float(rs["conf"].mean())
    return {"log_loss": float(rs["log_loss"].mean()), "ece": et.ece(rs["conf"], rs["correct"]), "bias": conf - acc,
            "mean_conf": conf, "accuracy": acc}


def check_decisions(A, name, rs_raw, rs):
    """Choice and Yes/No: a positive temperature keeps every row's decision."""
    A.check("%s: rows whose decision a temperature changes (Choice, Yes/No)" % name,
            max(int((rs[v]["correct"] != rs_raw["correct"]).sum()) for v in rs), 0)


# ---------------------------------------------------------------- public sets

def reproduce_public(type_, d, p_raw, p, stored, A):
    """The stored results_typed.json numbers this path must give: 1-Temp and direct-readout metrics on every set and
    part (MUST), the per-view temperature's metrics at the 16-frame full view (= the full-view 1-Temp), and the
    fixed-family overconfidence intervals of 1-Temp (the video bootstrap)."""
    w_met = w_view = w_ff = 0.0
    n_met = 0
    for name, s in stored["sets"].items():
        if name.startswith("m2/"):       # the Milestone 2 film and Test B sets come from other stored runs
            continue
        split, ds = name.split("/")
        m = np.asarray(d["split"]) == split
        if ds != "all":
            m &= np.asarray(d["dataset"]) == ds
        A.check("%s %s: rows = stored n_rows" % (type_, name), abs(int(m.sum()) - s["n_rows"]), 0)
        view, y = d["view"][m], d["label"][m]
        for head, ph in (("raw", p_raw), ("T_global", p["temp1"])):
            for part, pm in et.part_masks(view):
                st = s["metrics"][head].get(part)
                if not st or not st.get("n"):
                    continue
                mine = et.metrics(ph[m][pm], y[pm], type_)
                for key, x in st.items():
                    if key == "spearman" or x is None:      # Spearman needs the raw labels of the item files
                        continue
                    w_met = max(w_met, abs(mine[key] - x))
                    n_met += 1
        fm = view == FULL
        mine = et.metrics(p["fulltemp1"][m][fm], y[fm], type_)
        for key, x in s["metrics"]["T_view"][FULL].items():
            if key != "spearman" and x is not None:
                w_view = max(w_view, abs(mine[key] - x))
        ff = stored["fixed_family"][name]["T_global"]["overconfidence"]
        r = et.row_scores(p["temp1"][m], y, type_)
        bd = et.boot_diff(r["conf"] - r["correct"], d["video_id"][m],
                          [("grid", np.isin(view, ht.GRID_VIEWS)), ("never", np.isin(view, ht.NEVER_TRAINED_VIEWS))],
                          N_BOOT, SEED)
        for g in ("grid", "never"):
            w_ff = max(w_ff, abs(bd[g]["point"] - ff[g]["point"]),
                       *[abs(a - b) for a, b in zip(bd[g]["ci95"], ff[g]["ci95"])])
    A.check("%s: stored public metrics of 1-Temp and the direct readout reproduced (%d values)" % (type_, n_met),
            w_met, TOL, must=True)
    A.check("%s: stored per-view temperature metrics at the 16-frame full view = full-view 1-Temp" % type_,
            w_view, TOL)
    A.check("%s: video bootstrap reproduces the stored fixed-family overconfidence of 1-Temp (point, CI)" % type_,
            w_ff, TOL)


def run_public(type_, A, log):
    stored = load_json(fh.EXP1_RESULTS[type_])["types"][type_]
    rows, _ = fh.read_rows(fh.EXP1_RUNS[type_], types=(type_,))
    d = ht.typed_data(rows)
    del rows
    A.check("%s: rows of %s = stored coverage" % (type_, rel(fh.EXP1_RUNS[type_])),
            abs(len(d["label"]) - stored["coverage"]["rows_loaded"]), 0)
    fits = {}
    for v, split, view in VARIANTS:
        head, info = fit_temperature(d, split, view)
        if head["clipped"]:
            raise AnchorFailed("%s %s: fitted 1/T %.4g <= 0 (clipped by SPEC_ERRATA E8)" % (type_, v,
                                                                                         head["tau_fitted"]))
        fits[v] = {"head": head, "info": info}
        log("%s %s: T %.6f (1/T %.6f) on %d rows, %d videos, views %s, datasets %s" % (
            type_, v, head["T"], head["params"]["tau"], info["n_rows"], info["n_videos"],
            "all 10 grid views" if len(info["views"]) == 10 else info["views"], info["datasets"]))
    st_T = stored["fit"]["T_global"]
    A.check("%s: refit 1-Temp T = stored T_global T %.6f" % (type_, st_T["T"]), abs(fits["temp1"]["head"]["T"] -
                                                                                   st_T["T"]), TOL_T, must=True)
    A.check("%s: full-view 1-Temp T = stored per-view temperature of the 16-frame full view %.6f" % (
        type_, stored["fit"]["T_view"][FULL]["T"]), abs(fits["fulltemp1"]["head"]["T"] -
                                                         stored["fit"]["T_view"][FULL]["T"]), TOL_T)
    p, p_raw = {}, None
    for v in VNAMES:
        pr, p[v] = temp_probs(fits[v]["head"], d)
        p_raw = pr if p_raw is None else p_raw
    rs = {v: et.row_scores(p[v], d["label"], type_) for v in VNAMES}
    if type_ != "score":
        check_decisions(A, "%s public (all %d rows)" % (type_, len(d["label"])),
                        et.row_scores(p_raw, d["label"], type_), rs)
    reproduce_public(type_, d, p_raw, p, stored, A)
    sets = {}
    for split, ds, did in PUB_SETS[type_]:
        m = (np.asarray(d["split"]) == split) & (np.asarray(d["dataset"]) == ds)
        view, y, vid = d["view"][m], d["label"][m], d["video_id"][m]
        cells = [(c, np.isin(view, ht.GRID_VIEWS) if code is None else view == code) for c, code in PUB_CELLS]
        res = {"split": split, "dataset": ds, "n_rows": int(m.sum()), "n_videos": int(len(set(vid.tolist()))),
               "n": {c: int(cm.sum()) for c, cm in cells},
               "values": {v: {c: metric_values(type_, p[v][m][cm], y[cm]) for c, cm in cells} for v in VNAMES},
               "k": {v: {c: int(rs[v]["correct"][m][cm].sum()) for c, cm in cells} for v in VNAMES},
               "stored": {}, "diffs": {}}
        for c, code in PUB_CELLS:
            part = "grid" if code is None else code
            sm = stored["sets"]["%s/%s" % (split, ds)]["metrics"]["T_global"][part]
            res["stored"][c] = {k: (sm[k], "sets.%s/%s.metrics.T_global.%s.%s" % (split, ds, part, k))
                                for k in ("log_loss", "ece", "accuracy", "mean_conf")}
            if code is None:
                ff = stored["fixed_family"]["%s/%s" % (split, ds)]["T_global"]["overconfidence"]["grid"]["point"]
                res["stored"][c]["bias"] = (ff, "fixed_family.%s/%s.T_global.overconfidence.grid.point" % (split, ds))
        for a, b in DIFFS:
            ra, rb = rs[a], rs[b]
            per = {"log_loss": (ra["log_loss"] - rb["log_loss"])[m],
                   "bias": ((ra["conf"] - ra["correct"]) - (rb["conf"] - rb["correct"]))[m]}
            boot = {k: et.boot_diff(per[k], vid, cells, N_BOOT, SEED) for k in DIFF_METRICS}
            blk = {}
            for c, _ in PUB_CELLS:
                blk[c] = {}
                for k in DIFF_METRICS:
                    x = boot[k][c]
                    if abs(x["point"] - (res["values"][a][c][k] - res["values"][b][c][k])) > 1e-9:
                        raise AnchorFailed("%s %s %s: mean of differences != difference of means" % (type_, did, c))
                    blk[c][k] = {"point": x["point"], "ci95": x["ci95"]}
            res["diffs"]["%s_minus_%s" % (a, b)] = blk
        sets[did] = res
        log("%s %s: %d rows, %d videos; full-view minus reference at 0f: log loss %+.4f, bias %+.4f" % (
            type_, did, res["n_rows"], res["n_videos"], res["diffs"]["fulltemp1_minus_temp1"]["f0"]["log_loss"]["point"],
            res["diffs"]["fulltemp1_minus_temp1"]["f0"]["bias"]["point"]))
    return {"fits": fits, "sets": sets, "stored_T": {"T": st_T["T"], "n_rows": st_T["n_rows"],
                                                     "n_videos": st_T["n_videos"]},
            "stored_T_view_full": stored["fit"]["T_view"][FULL]["T"]}


# ---------------------------------------------------------------- the 500-clip benchmark

def run_bench(fits, A, log):
    params, _, gate = eb.check_gate(eb.DEFAULT_GATE)        # the frozen bundle, checked against its sha256
    log("benchmark: frozen gate %s, bundle %s..." % (gate["status"], gate["bundle"]["npz_sha256"][:12]))
    stored_all = load_json(BENCH_RESULTS)["types"]
    out = {}
    for type_ in TYPES:
        rows, _ = fh.read_rows(BENCH_RUN, types=(type_,))
        rows.sort(key=lambda r: r["key"])                       # eval_bench.by_type's order
        d = fh.typed_rows(rows)
        del rows
        npz_path = os.path.join(FILM, "results", "preds_%s.npz" % type_)
        with np.load(npz_path, allow_pickle=False) as z:
            npz = {k: z[k] for k in z.files}
        same = all(np.array_equal(np.asarray(d[k]), npz[k]) for k in ("key", "label", "view", "video_id"))
        A.check("%s benchmark: rows, labels, views and clips = %s" % (type_, rel(npz_path)), 0 if same else 1, 0)
        p_raw, p_bundle = temp_probs(params[type_]["exp1"]["T_global"], d)
        A.check("%s benchmark: stored 1-Temp through this path reproduces p__T_global" % type_,
                np.max(np.abs(p_bundle - npz["p__T_global"])), TOL, must=True)
        A.check("%s benchmark: direct readout reproduces p__raw" % type_, np.max(np.abs(p_raw - npz["p__raw"])), TOL)
        p = {v: temp_probs(fits[type_][v]["head"], d)[1] for v in VNAMES}
        A.check("%s benchmark: refit 1-Temp reproduces p__T_global" % type_,
                np.max(np.abs(p["temp1"] - npz["p__T_global"])), TOL)
        fm = np.asarray(d["view"]) == FULL
        A.check("%s benchmark: full-view 1-Temp reproduces p__T_view at 16f" % type_,
                np.max(np.abs(p["fulltemp1"][fm] - npz["p__T_view"][fm])), TOL)
        y, clip = np.asarray(d["label"], dtype=int), np.asarray(d["video_id"])
        if type_ != "score":
            check_decisions(A, "%s benchmark (all %d rows)" % (type_, len(y)), et.row_scores(p_raw, y, type_),
                            {v: et.row_scores(p[v], y, type_) for v in VNAMES})
        allc = eb.cell_rows(d["view"])
        cells = {code: allc[code] for _, code in BENCH_CELLS}
        pp = dict(p, raw=p_raw)
        defined = {v: {c: bool(len(r)) and bool(np.isfinite(pp[v][r]).all()) for c, r in cells.items()} for v in pp}
        if not all(all(x.values()) for x in defined.values()):
            raise AnchorFailed("%s benchmark: a temperature has no prediction on some cell" % type_)
        vidx, counts = et.boot_counts(clip, N_BOOT, SEED)
        t0 = time.time()
        points, draws = eb.point_and_draws(type_, pp, y, cells, defined, vidx, counts, metric_values, log, type_)
        log("%s benchmark: %d clip resamples, %.1f s" % (type_, N_BOOT, time.time() - t0))
        st, worst = stored_all[type_], 0.0
        for code in cells:
            for k in STORED_BENCH:
                sm = st["metrics"]["T_global"][code][k]
                worst = max(worst, abs(points["temp1"][code][k] - sm["point"]),
                            *[abs(a - b) for a, b in zip(eb.interval(draws["temp1"][code][k]), sm["ci95"])])
            for k in DIFF_METRICS:
                sd = st["differences"]["T_global_minus_raw"][code][k]
                worst = max(worst, abs(points["temp1"][code][k] - points["raw"][code][k] - sd["point"]),
                            *[abs(a - b) for a, b in zip(eb.interval(draws["temp1"][code][k] - draws["raw"][code][k]),
                                                         sd["ci95"])])
        A.check("%s benchmark: clip bootstrap reproduces the stored 1-Temp and 1-Temp minus direct readout "
                "points and CIs" % type_, worst, TOL)
        res = {"n_rows": int(len(y)), "n_clips": int(len(set(clip.tolist()))),
               "n": {c: int(len(cells[code])) for c, code in BENCH_CELLS},
               "values": {v: {c: points[v][code] for c, code in BENCH_CELLS} for v in VNAMES},
               "k": {v: {c: int(et.row_scores(p[v][cells[code]], y[cells[code]], type_)["correct"].sum())
                         for c, code in BENCH_CELLS} for v in VNAMES},
               "stored": {c: {k: (st["metrics"]["T_global"][code][k]["point"],
                                  "types.%s.metrics.T_global.%s.%s.point" % (type_, code, k)) for k in STORED_BENCH}
                          for c, code in BENCH_CELLS},
               "stored_adaptive_ece": {c: st["metrics"]["T_global"][code]["ece"]["point"] for c, code in BENCH_CELLS},
               "diffs": {}}
        for a, b in DIFFS:
            res["diffs"]["%s_minus_%s" % (a, b)] = {
                c: {k: {"point": points[a][code][k] - points[b][code][k],
                        "ci95": eb.interval(draws[a][code][k] - draws[b][code][k])} for k in DIFF_METRICS}
                for c, code in BENCH_CELLS}
        out[type_] = res
        log("%s benchmark: %d rows, %d clips; full-view minus reference at 0f: log loss %+.4f, bias %+.4f" % (
            type_, res["n_rows"], res["n_clips"], res["diffs"]["fulltemp1_minus_temp1"]["f0"]["log_loss"]["point"],
            res["diffs"]["fulltemp1_minus_temp1"]["f0"]["bias"]["point"]))
    return out


# ---------------------------------------------------------------- entries from the results

def fit_rows_term(type_, split):
    if type_ == "score":
        return "LSVQ, NExT-QA counts and Perception Test counts %s" % ("train" if split == "train" else "validation")
    return "NExT-QA %s" % ("train" if split == "train" else "validation")


def variant_term(type_, v):
    rows = fit_rows_term(type_, "val" if v.endswith("_val") else "train")
    return {"temp1": "1-Temp (fitted on %s rows, all 10 grid views)" % rows,
            "fulltemp1": "1-Temp fitted on 16-frame full views only (%s rows)" % rows,
            "temp1_val": "1-Temp fitted on %s rows, all 10 grid views" % rows,
            "fulltemp1_val": "1-Temp fitted on %s rows, 16-frame full views only" % rows}[v]


def diff_term(type_, a):
    return ("1-Temp fitted on 16-frame full views only minus 1-Temp fitted on all 10 grid views (both on %s rows)"
            % fit_rows_term(type_, "val" if a.endswith("_val") else "train"))


def fit_entries(R):
    out = []
    for type_ in TYPES:
        pub = R["pub"][type_]
        obj = ("-log softmax(cand_logp / T)[label]" if type_ == "choice" else
               "the sum over thresholds k of the binary log loss of sigmoid(s_k / T) for level >= k")
        src_res = rel(fh.EXP1_RESULTS[type_])
        for v, split, view in VARIANTS:
            head, info = pub["fits"][v]["head"], pub["fits"][v]["info"]
            recipe = ("heads_typed.fit_head(form, 'T', rows, heads_typed.row_weights(view weight, dataset), lam=0) on "
                      "the %d rows (%d videos) of split %s, %s, datasets %s; objective: weighted mean of %s; Newton on "
                      "1/T; T = %.12g" % (info["n_rows"], info["n_videos"], split,
                                          "all 10 grid views" if view is None else "view %s only" % view,
                                          ", ".join("%s (%d rows)" % kv for kv in info["datasets"].items()), obj,
                                          head["T"]))
            term = "temperature T of %s, %s" % (variant_term(type_, v), STERM[type_])
            if v == "temp1":
                st = pub["stored_T"]
                out.append(make_entry(
                    "fit.%s.temp1.t" % SID[type_], st["T"], st["n_rows"], None, None, None, term, src_res,
                    "types.%s.fit.T_global.T" % type_, recipe, "measured",
                    note="stored reference temperature (%d rows, %d videos); refit by this script: T = %.12g, |dT| "
                         "= %.2g" % (st["n_rows"], st["n_videos"], head["T"], abs(head["T"] - st["T"]))))
                continue
            note = "1/T = %.12g" % head["params"]["tau"]
            if v == "fulltemp1":
                note += ("; equals the stored per-view temperature of the 16-frame full view (%s types.%s.fit.T_view."
                         "full_d.T = %.12g, |dT| = %.2g)" % (src_res, type_, pub["stored_T_view_full"],
                                                              abs(head["T"] - pub["stored_T_view_full"])))
            out.append(make_entry("fit.%s.%s.t" % (SID[type_], v), head["T"], info["n_rows"], None, None, None, term,
                                  rel(fh.EXP1_RUNS[type_]), "cand_logp, label, weight, dataset of split %s, %s" % (
                                      split, "all grid views" if view is None else "view " + view),
                                  recipe, "post hoc", note=note))
    return out


def value_entry(scope, type_, did, v, c, k, S, n, src, src_keys, where, T):
    """A metric of one variant in one cell (public or benchmark), with the stored value when the reference holds it."""
    id_ = ("pub.%s.%s.%s.%s.%s" % (SID[type_], did, ID_VARIANT[v], c, k) if scope == "pub" else
           "bench.%s.%s.%s.%s" % (SID[type_], ID_VARIANT[v], c, k))
    val = S["values"][v][c][k]
    venue = DATASET_TERM[did] if scope == "pub" else "500-clip benchmark"
    term = "%s, %s, %s, %s, %s" % (variant_term(type_, v), STERM[type_], venue, CELL_TERM[scope][c], METRIC_TERM[k])
    recipe = "%s over the %d rows of %s; probabilities through heads_typed.predict_type with T = %.6f" % (
        METRIC_RECIPE[k], n, where, T)
    status, note = "post hoc", ""
    stored = S["stored"].get(c, {}).get(k) if v == "temp1" else None
    if stored is not None:
        if abs(val - stored[0]) > TOL:
            raise AnchorFailed("%s: %.9g differs from the stored %.9g (%s)" % (id_, val, stored[0], stored[1]))
        status, note = "measured", "reproduces the stored %s %s = %.9g" % (
            rel(fh.EXP1_RESULTS[type_]) if scope == "pub" else rel(BENCH_RESULTS), stored[1], stored[0])
    if scope == "bench" and v == "temp1" and k == "ece":
        note = ("unified equal-width ECE (C1); %s stores the equal-mass ECE %.6f for this cell" % (
            rel(BENCH_RESULTS), S["stored_adaptive_ece"][c]))
    if type_ == "score":
        note = (note + "; " if note else "") + "Score is secondary in C2"
    return make_entry(id_, val, n, S["k"][v][c] if k == "accuracy" else None, None, None, term, src, src_keys, recipe,
                      status, tree_value=TREE.get(id_), note=note)


def diff_entry(scope, type_, did, dname, c, k, S, n, src, src_keys, where, boot_text):
    a = dname.split("_minus_")[0]
    x = S["diffs"][dname][c][k]
    id_ = ("pub.%s.%s.diff_%s.%s.%s" % (SID[type_], did, dname, c, k) if scope == "pub" else
           "bench.%s.diff_%s.%s.%s" % (SID[type_], dname, c, k))
    venue = DATASET_TERM[did] if scope == "pub" else "500-clip benchmark"
    term = "%s, %s, %s, %s, %s difference" % (diff_term(type_, a), STERM[type_], venue, CELL_TERM[scope][c],
                                              METRIC_TERM[k])
    recipe = "mean over the %d rows of %s of the per-row difference (%s) of the %s; %s" % (
        n, where, dname.replace("_minus_", " minus "), "per-row log loss" if k == "log_loss" else
        "per-row (top-label confidence minus correct)", boot_text)
    return make_entry(id_, x["point"], n, None, x["ci95"], "video" if scope == "pub" else "clip", term, src,
                      src_keys, recipe, "post hoc", note="Score is secondary in C2" if type_ == "score" else "")


def build_entries(R):
    E = fit_entries(R)
    for type_ in TYPES:
        fits = R["pub"][type_]["fits"]
        src = rel(fh.EXP1_RUNS[type_])
        for did, S in R["pub"][type_]["sets"].items():
            for c, code in PUB_CELLS:
                where = "%s/%s, %s" % (S["split"], S["dataset"], "the 10 grid views pooled, unweighted, as "
                                       "eval_typed.part_masks 'grid' (tables_typed.txt part grid)" if code is None
                                       else "view " + code)
                keys = "cand_logp, label of split %s, dataset %s, %s" % (S["split"], S["dataset"],
                                                                          "the 10 grid views" if code is None else
                                                                          "view " + code)
                for v in VNAMES:
                    for k in METRICS:
                        E.append(value_entry("pub", type_, did, v, c, k, S, S["n"][c], src,
                                             keys + "; temperature: entry fit.%s.%s.t" % (SID[type_], v), where,
                                             fits[v]["head"]["T"]))
                for dname in S["diffs"]:
                    for k in DIFF_METRICS:
                        E.append(diff_entry("pub", type_, did, dname, c, k, S, S["n"][c], src, keys, where,
                                            "95 %% CI: eval_typed.boot_diff, %d resamples of the set's %d videos "
                                            "(seed %d), percentile interval" % (N_BOOT, S["n_videos"], SEED)))
        B = R["bench"][type_]
        src = rel(BENCH_RUN)
        for c, code in BENCH_CELLS:
            where = "the 500-clip benchmark, %s" % ("the four trained rungs pooled (views full_d, full_m, full_s, "
                                                    "none)" if code == "trained_rungs" else "view " + code)
            keys = "cand_logp, label of %s" % ("views full_d, full_m, full_s, none" if code == "trained_rungs" else
                                               "view " + code)
            for v in VNAMES:
                for k in METRICS:
                    E.append(value_entry("bench", type_, None, v, c, k, B, B["n"][c], src,
                                         keys + "; temperature: entry fit.%s.%s.t" % (SID[type_], v), where,
                                         fits[v]["head"]["T"]))
            for dname in B["diffs"]:
                for k in DIFF_METRICS:
                    E.append(diff_entry("bench", type_, None, dname, c, k, B, B["n"][c], src, keys, where,
                                        "95 %% CI: eval_bench.point_and_draws, %d resamples of the type's %d clips "
                                        "(eval_typed.boot_counts, seed %d), every variant on the same resamples; "
                                        "percentile interval of the paired draw differences (eval_bench.differences)"
                                        % (N_BOOT, B["n_clips"], SEED)))
    ids = [e["id"] for e in E]
    if len(set(ids)) != len(ids):
        raise AnchorFailed("duplicate ids in this script's entries")
    return E


# ---------------------------------------------------------------- the C2 verdict and the report

def fmt(x):
    return "%.3f" % x


def sfmt(x):
    return "%+.3f" % x


def cfmt(x):
    return "%+.3f [%+.3f, %+.3f]" % (x["point"], x["ci95"][0], x["ci95"][1])


def venue_block(R, type_, venue):
    return R["bench"][type_] if venue == "bench" else R["pub"][type_]["sets"][venue]


def c2_criteria(R):
    """[(structure, venue, criterion, value text, passed)] for C2 on the primary structures; venues NExT-QA test and
    the 500-clip benchmark (C2's scoring sets)."""
    rows = []
    for type_ in ("choice", "noul"):
        Tf, Ta = R["pub"][type_]["fits"]["fulltemp1"]["head"]["T"], R["pub"][type_]["fits"]["temp1"]["head"]["T"]
        rows.append((type_, "fit", "full-view T closer to 1 (sharper) than the all-view T",
                     "T %.3f vs %.3f" % (Tf, Ta), abs(Tf - 1.0) < abs(Ta - 1.0)))
        for venue in ("nextqa", "bench"):
            V = venue_block(R, type_, venue)
            C = venue_block(R, "choice", venue)
            dif, difv = V["diffs"]["fulltemp1_minus_temp1"], V["diffs"]["fulltemp1_val_minus_temp1_val"]
            b0, b4 = V["values"]["fulltemp1"]["f0"]["bias"], V["values"]["fulltemp1"]["f4"]["bias"]
            d0, d16 = dif["f0"]["log_loss"], dif["f16"]["log_loss"]
            rows.append((type_, venue, "overconfident at 4f (full-view bias > 0)", sfmt(b4), b4 > 0))
            if type_ == "choice":
                rows.append((type_, venue, "0f signed bias of the full-view 1-Temp >= +0.15", sfmt(b0), b0 >= 0.15))
                rows.append((type_, venue, "0f log loss worse than 1-Temp by >= 0.05", cfmt(d0),
                             d0["point"] >= 0.05))
            else:
                cb0 = C["values"]["fulltemp1"]["f0"]["bias"]
                cd0 = C["diffs"]["fulltemp1_minus_temp1"]["f0"]["log_loss"]["point"]
                rows.append((type_, venue, "0f bias > 0 and below Choice's (%s)" % sfmt(cb0), sfmt(b0),
                             0 < b0 < cb0))
                rows.append((type_, venue, "0f log-loss gap > 0 and below Choice's (%s)" % sfmt(cd0), cfmt(d0),
                             0 < d0["point"] < cd0))
            rows.append((type_, venue, "16f log-loss gap within 0.03", cfmt(d16), abs(d16["point"]) <= 0.03))
            rows.append((type_, venue, "val fit, same direction at 0f (log-loss and bias gaps > 0)",
                         "%s; %s" % (cfmt(difv["f0"]["log_loss"]), cfmt(difv["f0"]["bias"])),
                         difv["f0"]["log_loss"]["point"] > 0 and difv["f0"]["bias"]["point"] > 0))
            rows.append((type_, venue, "0f log-loss gap >= 0.01 (else the tree's 'breaks under missing evidence' "
                                       "must change)", sfmt(d0["point"]), d0["point"] >= 0.01))
    return rows


def rung_gaps(V, cells, key, metric="log_loss"):
    """'16f +0.062 [+0.041, +0.082], 0f ...': one difference per cell, in the order given."""
    return ", ".join("%sf %s" % (c[1:], cfmt(V["diffs"][key][c][metric])) for c in cells)


def verdict_sentence(R, rows, type_):
    """Numbers only, no fixed reading such as 'breaks at sparse rungs': the gap over every rung shows its own shape,
    which differs by venue."""
    V = {venue: venue_block(R, type_, venue) for venue in ("nextqa", "bench")}
    ref0 = {venue: V[venue]["values"]["temp1"]["f0"]["bias"] for venue in V}
    b0 = {venue: V[venue]["values"]["fulltemp1"]["f0"]["bias"] for venue in V}
    main, val = "fulltemp1_minus_temp1", "fulltemp1_val_minus_temp1_val"
    failed = ["%s (%s: %s)" % (c, "NExT-QA test" if v == "nextqa" else "benchmark" if v == "bench" else v, val_)
              for t, v, c, val_, ok in rows if t == type_ and not ok]
    s = ("%s: log loss of the full-view 1-Temp minus 1-Temp, NExT-QA test %s; benchmark %s. At 0f the full-view "
         "1-Temp has signed bias %s on NExT-QA test and %s on the benchmark (1-Temp: %s and %s)." % (
             STERM[type_], rung_gaps(V["nextqa"], ("f16", "f8", "f4", "f0"), main),
             rung_gaps(V["bench"], ("f30", "f16", "f8", "f4", "f0"), main),
             sfmt(b0["nextqa"]), sfmt(b0["bench"]), sfmt(ref0["nextqa"]), sfmt(ref0["bench"])))
    s += (" C2 held on every criterion." if not failed else
          " C2 did NOT hold on %d criterion(s): %s." % (len(failed), "; ".join(failed)))
    s += (" Val fit (an observation; C2's val criterion is direction only; its primary-design sizes are a 0f gap "
          ">= 0.05 and a 16f gap within 0.03): NExT-QA test %s; benchmark %s." % (
              rung_gaps(V["nextqa"], ("f16", "f0"), val), rung_gaps(V["bench"], ("f16", "f0"), val)))
    if type_ == "noul":
        C = {venue: venue_block(R, "choice", venue) for venue in V}
        s += (" Bias difference at 0f (full-view minus 1-Temp): Yes/No %s and %s against Choice %s and %s (NExT-QA "
              "test, benchmark); the C2 table scores the 0f bias level instead (row '0f bias > 0 and below "
              "Choice's')." % (cfmt(V["nextqa"]["diffs"][main]["f0"]["bias"]),
                               cfmt(V["bench"]["diffs"][main]["f0"]["bias"]),
                               cfmt(C["nextqa"]["diffs"][main]["f0"]["bias"]),
                               cfmt(C["bench"]["diffs"][main]["f0"]["bias"])))
    return s


def score_sentence(R):
    parts = []
    for venue, name in (("lsvq", "LSVQ"), ("nextqa_counts", "NExT-QA counts"), ("pt_counts", "Perception Test counts"),
                        ("bench", "the benchmark")):
        V = venue_block(R, "score", venue)
        dd = V["diffs"]["fulltemp1_minus_temp1"]
        parts.append("%s %s at 0f, %s at 16f" % (name, cfmt(dd["f0"]["log_loss"]), cfmt(dd["f16"]["log_loss"])))
    return ("Score (secondary; C2 sets no threshold, and the ordered 1-Temp already loses to the direct readout on "
            "LSVQ): log loss of the full-view 1-Temp minus the reference: %s." % "; ".join(parts))


def venue_table(V, cells, cell_term):
    L = ["| cell | rows | LL 1-Temp | LL full-view | ΔLL [95 % CI] | bias 1-Temp | bias full-view | Δbias [95 % CI] "
         "| val fit: ΔLL [95 % CI] | val fit: Δbias [95 % CI] |", "|---" * 10 + "|"]
    for c in cells:
        a, f = V["values"]["temp1"][c], V["values"]["fulltemp1"][c]
        dd, dv = V["diffs"]["fulltemp1_minus_temp1"][c], V["diffs"]["fulltemp1_val_minus_temp1_val"][c]
        L.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            cell_term[c], V["n"][c], fmt(a["log_loss"]), fmt(f["log_loss"]), cfmt(dd["log_loss"]), sfmt(a["bias"]),
            sfmt(f["bias"]), cfmt(dd["bias"]), cfmt(dv["log_loss"]), cfmt(dv["bias"])))
    return L


def report_md(R, A, entries, crit):
    pub_cells, bench_cells = [c for c, _ in PUB_CELLS], [c for c, _ in BENCH_CELLS]
    L = ["# Full-clip-only 1-Temp breakdown (check C2, post hoc)", "",
         "Script `%s`; numbers `paper/verify/out/fullclip_temp_numbers.json` (%d entries). Every number comes from "
         "the stored rows (`vcdm_typed/runs/mass_*_20261129`, `film15_eval/runs/run_a`) through the project's own "
         "fit and prediction code (`heads_typed.fit_head`, `heads_typed.predict_type`, `eval_typed`, `eval_bench`). "
         "Nothing is fitted on test, transfer or benchmark rows. Frozen expectation: "
         "`EXPECTATIONS_CPU_CHECKS_20261206.md`, C2." % (SCRIPT, len(entries)), "",
         "Design. 1-Temp (code name `T_global`) is one temperature per decision type, fitted on the training rows of "
         "all 10 grid views (view weight x per-dataset factor, weighted mean log loss; Choice: softmax of "
         "cand_logp / T; Yes/No and Score: the ordered form, sigmoid(s_k / T) per threshold). The full-view 1-Temp "
         "is the same fit on the 16-frame full-view rows only. Robustness: the same pair fitted on the validation "
         "rows (NExT-QA val for Choice and Yes/No; the three Score validation sets for Score). Differences are "
         "full-view minus all-view, per row; 95 % intervals resample videos (public) or clips (benchmark), 1,000 "
         "times, seed 0.", "",
         "Ids. The reproduced reference is `temp1_ref` (not `temp1`) in every `pub.` and `bench.` id, so no id "
         "repeats a cell another script owns (Table 2: `pub.<s>.<d>.temp1.grid.*`; Table 3: `bench.<s>.temp1.*`). "
         "`fit.<s>.temp1.t` keeps the plain name; fit ids end in `.t`, the brief's `.T` in lower case, because "
         "INTERFACE §2 ids are lowercase.", "", "## Anchors (all passed; a failure stops the script before "
         "it writes anything)", "", "| check | max abs difference | tolerance |", "|---|---|---|"]
    for a in A.rows:
        L.append("| %s%s | %.3g | %.0e |" % ("**MUST** " if a["must"] else "", a["name"], a["worst"], a["tol"]))
    L += ["", "## Fitted temperatures", "", "| structure | variant | fit rows | rows | videos | T | 1/T |",
          "|---|---|---|---|---|---|---|"]
    for type_ in TYPES:
        for v, split, view in VARIANTS:
            f = R["pub"][type_]["fits"][v]
            L.append("| %s | %s | %s, %s | %s | %s | %.4f | %.4f |" % (
                STERM[type_], {"temp1": "1-Temp (reference refit)", "fulltemp1": "full-view 1-Temp (primary)",
                               "temp1_val": "1-Temp, val fit", "fulltemp1_val": "full-view 1-Temp, val fit"}[v],
                fit_rows_term(type_, split), "10 grid views" if view is None else "16-frame full view",
                "{:,}".format(f["info"]["n_rows"]), "{:,}".format(f["info"]["n_videos"]), f["head"]["T"],
                f["head"]["params"]["tau"]))
    L += ["", "Stored reference temperatures (`results_typed.json` `fit.T_global.T`): %s. The full-view temperature "
          "equals the stored per-view temperature of the 16-frame full view (`fit.T_view.full_d.T`): %s." % (
              ", ".join("%s %.4f" % (STERM[t], R["pub"][t]["stored_T"]["T"]) for t in TYPES),
              ", ".join("%s %.4f" % (STERM[t], R["pub"][t]["stored_T_view_full"]) for t in TYPES)), ""]
    for type_ in TYPES:
        L += ["## %s%s" % (STERM[type_], " (primary)" if type_ != "score" else
                           ": the ordered 1-Temp already loses to the direct readout on LSVQ"), ""]
        for did, S in R["pub"][type_]["sets"].items():
            L +=["### %s (%d rows, %d videos)" % (DATASET_TERM[did], S["n_rows"], S["n_videos"]), ""]
            L += venue_table(S, pub_cells, CELL_TERM["pub"]) + [""]
        B = R["bench"][type_]
        L += ["### 500-clip benchmark (%d rows, %d clips)" % (B["n_rows"], B["n_clips"]), ""]
        L += venue_table(B, bench_cells, CELL_TERM["bench"]) + [""]
    L += ["## C2 verdict (NExT-QA test and the 500-clip benchmark; Choice and Yes/No)", "",
          "| structure | venue | criterion | value | held |", "|---|---|---|---|---|"]
    for t, v, c, val, ok in crit:
        L.append("| %s | %s | %s | %s | %s |" % (STERM[t], {"fit": "fit", "nextqa": "NExT-QA test",
                                                           "bench": "benchmark"}[v], c, val, "yes" if ok else "**no**"))
    ref = {v: venue_block(R, "choice", v)["values"]["temp1"]["f0"]["bias"] for v in ("nextqa", "bench")}
    L += ["", "Note on the bias criterion: the reference 1-Temp itself already has a Choice signed bias of %s "
          "(NExT-QA test) and %s (benchmark) at 0f, so the +0.15 level does not separate the two temperatures; the "
          "log-loss and bias differences do." % (sfmt(ref["nextqa"]), sfmt(ref["bench"])), "",
          "Transfer sets (Perception Test, VideoCon) are reported above but are not C2 scoring sets.", "",
          "### One sentence per structure", ""]
    for type_ in ("choice", "noul"):
        L += ["- " + verdict_sentence(R, crit, type_)]
    L += ["- " + score_sentence(R), ""]
    return "\n".join(L)


def write_atomic(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def main():
    t0 = time.time()

    def log(msg):
        print("[%7.1f s] %s" % (time.time() - t0, msg), flush=True)

    log("fullclip_temp (check C2) on %s, %s" % (socket.gethostname(), time.strftime("%Y-%m-%d %H:%M:%S %Z")))
    A = Anchors(log)
    try:
        R = {"pub": {t: run_public(t, A, log) for t in TYPES}}
        R["bench"] = run_bench({t: R["pub"][t]["fits"] for t in TYPES}, A, log)
        entries = build_entries(R)
        crit = c2_criteria(R)
        md = report_md(R, A, entries, crit)
    except AnchorFailed as e:
        log("STOP, nothing written: %s" % e)
        return 1
    write_atomic(OUT_JSON, json.dumps(entries, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    write_atomic(OUT_MD, md)
    for t, v, c, val, ok in crit:
        log("C2 %s %s: %s = %s -> %s" % (SID[t], v, c, val, "held" if ok else "NOT held"))
    log("wrote %s (%d entries) and %s" % (rel(OUT_JSON), len(entries), rel(OUT_MD)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
