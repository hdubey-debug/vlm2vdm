"""Experiment 2 evaluation (SPEC_EXP2 §6, EXPECTATIONS_EXP2_20261130 §3-§4), CPU only. vcdm_typed is imported
read-only; the script writes only into --out (default vcdm_lora/results/eval_exp2/<run folder name>).

  python3 eval_exp2.py --run RUN_DIR [--control DIR] [--out DIR] [--drift_log runs/<run>/train_done.json]
                       [--types choice,noul,score]

Input: a SPEC §6 run of vcdm_typed (<stem>.jsonl + <stem>_h.npy + <stem>_index.json per shard) holding Experiment 2's
rows: every test and transfer item x its 14 views and the step-3 rows x 10 views (eval_rows_exp2.py). Per type, the
(item, view) set must equal exactly the control's (Experiment 1's test and transfer rows + the E2 step-3 rows of
control/probs_<type>.npz), and every row's label, video, split, dataset, item, view (and for test rows the positions)
must agree; otherwise the evaluation stops.
Judges: E2_raw = the rows' cand_logp (exp2_common.raw_probs, the control's raw); E2_s3 = one temperature per type
fitted on the step-3 rows (exp2_common.fit_readout_T, the control's readout_T). Comparators, row-paired by
(item_id, view): the control judges ctrl_{raw, readout_T, T_global, T_view, A_s3, D_s3} (control/probs_<type>.npz);
the Experiment 1 judges exp1_{raw, T_global, A_s3, D_s3}, re-fitted from the locked code and stored rows by the
control's regression run (control/probs_exp1_<type>.npz, used only when that run's regression check passed); E2_raw.
Metrics (SPEC §8 through eval_typed) per set and part; paired video bootstraps of E2_s3 minus every comparator;
evidence block on NExT-QA test (Choice, Noul); fixed-family check of E2_raw and E2_s3; reliability figures; the
decision rules Q1-Q5 and the overall verdict (verdicts.py), computed mechanically under the supervisor's rulings
(ERRATA_EXP2.md X1-X5, checked by sha256 with SPEC_EXP2 and EXPECTATIONS_EXP2 and recorded in results.json).
Reporting only, in no rule (supervisor, 2026-11-30): two Score step-3 sensitivity lines, E2_s3 beside the control's
readout_T, each refitted (a) without the single LSVQ val item at level 1 and (b) without the per-dataset factor (view
weights only, X1); and, when the Experiment 1 addendum's results exist, its context rows in the Score tables (S0 D_s3 /
Lc_s3 / L_s3 trained with Perception Test; S3 held-out A_s3 / D_s3 / T_global and dev refits).
"""
import argparse
import json
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
LORA = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(LORA, "control"))
import numpy as np  # noqa: E402
import exp2_common as cm  # noqa: E402  (puts vcdm_typed and vlm2vcdm on the path, read-only)
import verdicts as vd  # noqa: E402

ht, et = cm.ht, cm.et
CTRL = ("raw", "readout_T", "T_global", "T_view", "A_s3", "D_s3")
EXP1 = ("raw", "T_global", "A_s3", "D_s3")
E2 = ("E2_raw", "E2_s3")
FIG_JUDGES = ("E2_raw", "E2_s3", "ctrl_readout_T", "ctrl_D_s3")
Q2_SETS = {"choice": ("test/nextqa",), "noul": ("test/nextqa",), "score": ("test/lsvq", "test/nextqa")}
Q3_SETS = {"noul": "transfer/videocon", "choice": "transfer/perception_test", "score": "test/perception_test"}
CHECK_FIELDS = ("item_id", "view", "label", "video_id", "split", "dataset")


# ---------------------------------------------------------------- inputs

def load_control(control_dir, type_):
    """(control results.json, type block, control rows, control probabilities, extra arrays, Experiment 1 probs)."""
    with open(os.path.join(control_dir, "results.json")) as f:
        res = json.load(f)
    e = res.get("types", {}).get(type_)
    if not e or e.get("exp1_regression", {}).get("status") != "PASS" or "control" not in e:
        raise SystemExit("control %s: type %s has no control results with a passed Experiment 1 regression" % (
            control_dir, type_))
    rows_c, p_c, extra = cm.load_probs(os.path.join(control_dir, "probs_%s.npz" % type_))
    rows_1, p_1, _ = cm.load_probs(os.path.join(control_dir, "probs_exp1_%s.npz" % type_))
    if not np.array_equal(rows_1["key"], rows_c["key"]):
        raise SystemExit("control %s: probs_exp1_%s.npz and probs_%s.npz hold different rows" % (control_dir, type_,
                                                                                               type_))
    for j in CTRL:
        if j not in p_c:
            raise SystemExit("control probs_%s.npz lacks judge %s" % (type_, j))
    for j in EXP1:
        if j not in p_1:
            raise SystemExit("control probs_exp1_%s.npz lacks judge %s" % (type_, j))
    return res, e, rows_c, p_c, extra, p_1


def check_coverage(d, rows_c, extra):
    """(test-row index into d in the control's order, step-3 row index into d): refuses a run whose (item, view) set
    differs from the required one, or whose rows disagree with the control's on any identifying field."""
    keys = np.asarray(d["key"]).tolist()
    pos = {k: i for i, k in enumerate(keys)}
    need_test, need_s3 = rows_c["key"].tolist(), extra["step3_key"].tolist()
    need = set(need_test) | set(need_s3)
    if len(need) != len(need_test) + len(need_s3):
        raise SystemExit("control: a step-3 row is also a test or transfer row")
    missing, extra_rows = sorted(need - set(pos)), sorted(set(pos) - need)
    if missing or extra_rows:
        raise SystemExit("run rows differ from the required (item, view) set: %d missing (first %s), %d not required "
                         "(first %s)" % (len(missing), missing[:3], len(extra_rows), extra_rows[:3]))
    idx = np.array([pos[k] for k in need_test], dtype=int)
    idx3 = np.array([pos[k] for k in need_s3], dtype=int)
    bad = []
    for f in CHECK_FIELDS:
        if not np.array_equal(np.asarray(d[f])[idx].astype(str), rows_c[f].astype(str)):
            bad.append("test/transfer rows: field %s" % f)
    if not np.array_equal(np.asarray(d["positions"])[idx], rows_c["positions"]):
        bad.append("test/transfer rows: positions")
    for f in ("label", "video_id", "dataset", "split"):
        if not np.array_equal(np.asarray(d[f])[idx3].astype(str), extra["step3_" + f].astype(str)):
            bad.append("step-3 rows: field %s" % f)
    if not np.array_equal(np.asarray(d["weight"], dtype=np.float64)[idx3], extra["step3_weight"].astype(np.float64)):
        bad.append("step-3 rows: weight")
    if bad:
        raise SystemExit("run rows disagree with the control's rows: " + "; ".join(bad))
    return idx, idx3


def per_item_full_minus_none(rows, h, sub, n_boot=et.N_BOOT, seed=et.BOOT_SEED):
    """Per item: log loss at full_d minus at none of judge h (items with both rows), video bootstrap (the addendum's
    form)."""
    okr, ll = rows[h][0], rows[h][1]["log_loss"]
    f, z = {}, {}
    for i, (it, v) in enumerate(zip(np.asarray(sub["item_id"]).tolist(), np.asarray(sub["view"]).tolist())):
        if okr[i] and v == "full_d":
            f[it] = i
        elif okr[i] and v == "none":
            z[it] = i
    items = sorted(set(f) & set(z))
    dlt = np.array([ll[f[it]] - ll[z[it]] for it in items])
    vid = np.array([sub["video_id"][f[it]] for it in items])
    out = et.boot_diff(dlt, vid, None, n_boot, seed)["pooled"]
    out["mean_full_d"] = float(np.mean([ll[f[it]] for it in items]))
    out["mean_none"] = float(np.mean([ll[z[it]] for it in items]))
    out["n_items"] = len(items)
    return out


def addendum_ptest(path=cm.ADDENDUM_RESULTS):
    """The Experiment 1 addendum's held-out Perception Test count fit (S3): grid log loss of each judge, if the file
    exists (read-only)."""
    if not os.path.exists(path):
        return {"status": "absent", "path": path}
    with open(path) as f:
        res = json.load(f)
    met = (((res.get("S3") or {}).get("sets") or {}).get("test/perception_test") or {}).get("metrics")
    if not met:
        return {"status": "present, but no S3 test/perception_test metrics found", "path": path}
    return {"status": "read", "path": path, "setting": "S3 (Perception Test counts held out)",
            "grid_log_loss": {j: (m.get("grid") or {}).get("log_loss") for j, m in met.items()}}


CONTEXT_PARTS = ("grid", "never_trained", "full_d")


def addendum_context(path=cm.ADDENDUM_RESULTS):
    """Context-only rows for the Score tables (supervisor, 2026-11-30), read-only from the Experiment 1 addendum: the
    in-domain S0 judges D_s3, Lc_s3, L_s3 per Score set (trained with Perception Test) and, for Perception Test counts,
    the S3 held-out judges A_s3, D_s3, T_global (zero-shot step 3) and the A / D dev-refit lines. S3's training sets
    equal Experiment 2's option C. Metrics as the addendum stored them (eval_typed.metrics on the same test rows and
    parts as these tables)."""
    if not os.path.exists(path):
        return {"status": "absent", "path": path}
    with open(path) as f:
        res = json.load(f)
    out = {"status": "read", "label": "context only", "path": path, "rows": {}, "missing": []}

    def take(setting, set_name, judges, tag):
        met = (((res.get(setting) or {}).get("sets") or {}).get(set_name) or {}).get("metrics") or {}
        for j in judges:
            if j not in met:
                out["missing"].append("%s %s %s" % (setting, set_name, j))
                continue
            out["rows"].setdefault(set_name, []).append({
                "name": "ctx.%s.%s" % (setting, j), "setting": setting, "judge": j, "tag": tag,
                "metrics": {part: met[j].get(part) for part in CONTEXT_PARTS}})

    for s in ("test/lsvq", "test/nextqa", "test/perception_test"):
        take("S0", s, ("D_s3", "Lc_s3", "L_s3"), "S0 in-domain, trained with Perception Test")
    take("S3", "test/perception_test", ("A_s3", "D_s3", "T_global"),
         "S3 Perception Test held out (training sets = Experiment 2's option C), zero-shot step 3")
    take("S3", "test/perception_test", ("A_s3dev", "D_s3dev"), "S3 dev refit: step 3 refitted on Perception Test val")
    return out


# ---------------------------------------------------------------- one type

def run_type(type_, run_dir, control_dir, items, spans, log, out_dir, figures=True, n_boot=et.N_BOOT,
             seed=et.BOOT_SEED):
    t0 = time.time()
    cres, cblock, rows_c, p_c, extra, p_1 = load_control(control_dir, type_)
    rows_, _, _, cov = ht.load_run(run_dir, types=(type_,), with_optend=False, allow_partial=False)
    if not rows_:
        raise SystemExit("run %s has no %s rows" % (run_dir, type_))
    d = ht.typed_data(rows_)
    del rows_
    if type_ == "score":
        d["raw_label"] = et.raw_labels(d, items)
    idx, idx3 = check_coverage(d, rows_c, extra)
    log("%s: %d rows from %s (complete %s); coverage = the control's %d test/transfer + %d step-3 rows" % (
        type_, len(d["label"]), run_dir, cov["complete"], len(idx), len(idx3)))
    s3_mask = np.zeros(len(d["label"]), dtype=bool)
    s3_mask[idx3] = True
    d_s3 = ht.subset(d, s3_mask)
    w_s3 = ht.row_weights(d_s3["weight"], d_s3["dataset"])
    rt = cm.fit_readout_T(d_s3, w_s3)
    ctrl_rt = cblock["control"]["fit"]["readout_T"]
    log("%s: E2_s3 T %.6f%s on %d step-3 rows (control readout_T T %.6f)" % (
        type_, rt["T"], " (CLIPPED: %s)" % rt["note"] if rt["clipped"] else "", rt["n_rows"], ctrl_rt["T"]))
    sub_all = ht.subset(d, idx)
    p_e2 = {"E2_raw": cm.raw_probs(sub_all), "E2_s3": cm.readout_T_probs(rt, sub_all)}
    sens = None
    if type_ == "score":                     # the supervisor's sensitivity lines: reporting only, in no rule
        rt_sens, info = cm.fit_readout_T_without(d_s3)
        rt_vw, info_vw = cm.fit_readout_T_view_weighted(d_s3)                 # ERRATA_EXP2 X1
        cf = cblock["control"]["fit"]
        sens = {"label": cm.SENS_LABEL, "E2_s3_without": info, "ctrl_readout_T_without": cf.get("readout_T_sensitivity"),
                "E2_s3_view_weights": info_vw,
                "ctrl_readout_T_view_weights": cf.get("readout_T_sensitivity_view_weights"), "grid_log_loss": {}}
        if rt_sens is not None:
            p_e2["E2_s3_sens"] = cm.readout_T_probs(rt_sens, sub_all)
            log("%s: %s: E2_s3 without %s (%d rows): T %.6f" % (type_, cm.SENS_LABEL, info["excluded_item"],
                                                                info["excluded_rows"], info["T"]))
        p_e2["E2_s3_vw"] = cm.readout_T_probs(rt_vw, sub_all)
        log("%s: %s: E2_s3 without the per-dataset factor (view weights only): T %.6f" % (type_, cm.SENS_LABEL,
                                                                                       info_vw["T"]))
    for j, pj in list(p_c.items()) + list(p_1.items()):
        if pj.shape != p_e2["E2_raw"].shape:
            raise SystemExit("%s: control probabilities of shape %s, run rows give %s" % (type_, pj.shape,
                                                                                        p_e2["E2_raw"].shape))
    out = {"coverage": cov, "n_test_rows": int(len(idx)), "n_step3_rows": int(len(idx3)),
           "E2_s3_fit": rt, "control_readout_T_fit": {k: ctrl_rt[k] for k in ("T", "tau", "tau_fitted", "n_rows")},
           "sets": {}, "fixed_family": {}}
    figs = []
    set_names = list(dict.fromkeys(rows_c["set"].tolist()))
    pairs = [("E2_s3", "ctrl_" + j) for j in CTRL] + [("E2_s3", "exp1_" + j) for j in EXP1] + [("E2_s3", "E2_raw")]
    keep = {}
    for name in set_names:
        m = rows_c["set"] == name
        sub = ht.subset(sub_all, m)
        p = {"E2_raw": p_e2["E2_raw"][m], "E2_s3": p_e2["E2_s3"][m]}
        p.update({"ctrl_" + j: p_c[j][m] for j in CTRL})
        p.update({"exp1_" + j: p_1[j][m] for j in EXP1})
        rows = cm.judge_rows(p, sub, type_)
        out["sets"][name] = {"n_rows": int(m.sum()), "n_videos": int(len(set(sub["video_id"].tolist()))),
                             "metrics": cm.judge_metrics(p, sub, type_, True),
                             "bootstrap": cm.paired_boot(rows, pairs, sub, n_boot, seed)}
        out["fixed_family"][name] = cm.fixed_family_block(p, sub, type_, list(E2), True, n_boot, seed)
        if type_ in ("noul", "choice") and name == "test/nextqa" and items:
            out["evidence"] = et.evidence_block(type_, sub, rows, items, spans, n_boot, seed)
        if figures:
            figs += cm.reliability(os.path.join(out_dir, "reliability_%s_%s" % (type_, name.replace("/", "_"))), p,
                                   sub, rows, list(FIG_JUDGES), "Experiment 2, %s, %s" % (type_, name))
        keep[name] = (sub, p, rows)
        if sens is not None:
            g = {"E2_s3": cm.grid_log_loss(p["E2_s3"], sub, type_),
                 "ctrl_readout_T": cm.grid_log_loss(p["ctrl_readout_T"], sub, type_)}
            if "E2_s3_sens" in p_e2:
                g["E2_s3_without"] = cm.grid_log_loss(p_e2["E2_s3_sens"][m], sub, type_)
            if "readout_T_sens" in p_c:
                g["ctrl_readout_T_without"] = cm.grid_log_loss(p_c["readout_T_sens"][m], sub, type_)
            g["E2_s3_view_weights"] = cm.grid_log_loss(p_e2["E2_s3_vw"][m], sub, type_)
            if "readout_T_vw" in p_c:
                g["ctrl_readout_T_view_weights"] = cm.grid_log_loss(p_c["readout_T_vw"][m], sub, type_)
            sens["grid_log_loss"][name] = g
        mm = out["sets"][name]["metrics"]
        log("  %s %s: grid LL %s" % (type_, name, " ".join("%s %.4f" % (h, mm[h]["grid"]["log_loss"])
                                                          for h in ("E2_raw", "E2_s3", "ctrl_readout_T", "ctrl_D_s3",
                                                                    "exp1_D_s3"))))
    cm.save_probs(os.path.join(out_dir, "probs_%s.npz" % type_), cm.row_fields(sub_all, rows_c["set"]), p_e2,
                  {"step3_key": d_s3["key"]})
    if sens is not None:
        out["sensitivity"] = sens
    out["figures"] = [os.path.basename(x) for x in figs]
    out["runtime_s"] = round(time.time() - t0, 1)
    return out, keep, cres


# ---------------------------------------------------------------- the decision rules

def grid(boot, key):
    return boot[key + ":log_loss"]["grid"]


def rule_inputs(res, keep, prior, n_boot=et.N_BOOT, seed=et.BOOT_SEED):
    """Q1, Q2, Q3, Q5 and the overall verdict from the per-type results (types missing from res are skipped and
    reported)."""
    T = res["types"]
    q = {"Q1": {}, "Q2": {}, "Q3": {}, "Q5": None, "missing_types": [t for t in cm.TYPES if t not in T]}
    for t in ("choice", "noul"):
        if t not in T:
            continue
        ev = T[t].get("evidence") or {}
        w = ev.get("win4", {})
        q["Q1"][t] = vd.q1(w.get("E2_s3"), ev.get("halves", {}).get("pooled", {}).get("E2_s3"),
                           {h: cm.rho(w.get(h)) for h in ("ctrl_D_s3", "ctrl_readout_T", "exp1_D_s3", "E2_raw")})
    absent = {"verdict": "not evaluable", "reason": "the set is absent from the run"}
    for t, sets in Q2_SETS.items():
        if t not in T:
            continue
        q["Q2"][t] = {s: (vd.q2(grid(T[t]["sets"][s]["bootstrap"], "E2_s3_minus_ctrl_D_s3"),
                                grid(T[t]["sets"][s]["bootstrap"], "E2_s3_minus_ctrl_readout_T"))
                          if s in T[t]["sets"] else dict(absent)) for s in sets}
    for t, s in Q3_SETS.items():
        if t not in T:
            continue
        if s not in T[t]["sets"]:
            q["Q3"][t] = dict(absent, set=s)
            continue
        met, boot = T[t]["sets"][s]["metrics"], T[t]["sets"][s]["bootstrap"]
        q["Q3"][t] = vd.q3({"ctrl_" + j: met["ctrl_" + j]["grid"]["log_loss"] for j in CTRL},
                           {"ctrl_" + j: grid(boot, "E2_s3_minus_ctrl_" + j) for j in CTRL})
        q["Q3"][t]["set"] = s
    if "score" in T and "test/lsvq" in keep.get("score", {}):
        sub, p, rows = keep["score"]["test/lsvq"]
        pp = cm.prior_probs(prior, len(sub["label"]))
        rs = et.row_scores(pp, sub["label"], "score")
        g = np.isin(np.asarray(sub["view"]), ht.GRID_VIEWS)
        dlt = rows["E2_s3"][1]["log_loss"] - rs["log_loss"]
        minus_prior = et.boot_diff(dlt, sub["video_id"], [("grid", g & rows["E2_s3"][0])], n_boot, seed)["grid"]
        met = T["score"]["sets"]["test/lsvq"]["metrics"]
        sp = {h: met[h]["full_d"].get("spearman") for h in ("E2_s3", "E2_raw", "ctrl_raw", "ctrl_readout_T",
                                                             "ctrl_D_s3", "exp1_raw", "exp1_D_s3")}
        sp["frozen_references"] = {"raw": 0.452, "exp1_D_s3": 0.577}
        q["Q5"] = vd.q5(minus_prior, per_item_full_minus_none(rows, "E2_s3", sub, n_boot, seed), sp,
                        float(rs["log_loss"][g].mean()))
    if all(t in T for t in cm.TYPES):
        q["overall"] = vd.overall(q["Q1"], q["Q2"], q["Q3"])
    else:
        q["overall"] = {"verdict": "not computed", "reason": "types missing: %s" % q["missing_types"]}
    return q


# ---------------------------------------------------------------- tables

def f4(x, fmt="%.4f"):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else fmt % x


def ci_txt(x):
    if not x:
        return "-"
    return "%+.4f [%s, %s]" % (x["point"], f4(x["ci95"][0], "%+.4f"), f4(x["ci95"][1], "%+.4f"))


def text_tables(res):
    L = ["EXPERIMENT 2 EVALUATION (SPEC_EXP2 §6; decision rules EXPECTATIONS_EXP2_20261130 §4). Run: %s" %
         res["settings"]["run"],
         "Judges: E2_raw = LoRA readout; E2_s3 = one categorical temperature per type on the step-3 rows; ctrl_* = "
         "same-split frozen control; exp1_* = Experiment 1 judges (context only). grid = 10 trained views pooled. "
         "Differences: paired by (item_id, view), 1,000 video resamples, seed 0.", ""]
    q = res["rules"]
    L.append("OVERALL VERDICT: %s" % q["overall"]["verdict"])
    for k, v in (q["overall"].get("conditions") or {}).items():
        L.append("   %-50s %s" % (k, v))
    L.append("")
    L.append("Q1 evidence sensitivity (win4 hit - miss, E2_s3; pass: rho >= 0.6 and the d_conf and d_acc CIs wholly "
             "above 0, ERRATA_EXP2 X3; not evaluable unless the d_acc CI is wholly above 0)")
    for t, x in q["Q1"].items():
        w = x["win4"] or {}
        L.append("   %-7s %-14s rho %s  pairs %s  d acc %s  d conf %s%s" % (
            t, x["status"], f4(x["rho"], "%.3f"), w.get("n_pairs"), ci_txt(w.get("d_accuracy")),
            ci_txt(w.get("d_confidence")), ("  (%s)" % x["reason"]) if x.get("reason") else ""))
        hp = x.get("halves_pooled") or {}
        if hp.get("n_pairs"):
            L.append("   %-7s halves pooled  rho %s  pairs %d  d acc %s  d conf %s" % (
                t, f4(x.get("halves_rho"), "%.3f"), hp["n_pairs"], ci_txt(hp["d_accuracy"]),
                ci_txt(hp["d_confidence"])))
        L.append("   %-7s reference rho (win4): %s" % (t, ", ".join("%s %s" % (k, f4(v, "%.3f"))
                                                               for k, v in x["references_rho"].items())))
    L.append("")
    L.append("Q2 in-domain calibration (grid log loss, E2_s3 minus control; better = both CIs below 0)")
    for t, sets in q["Q2"].items():
        for s, x in sets.items():
            L.append("   %-7s %-22s %-7s vs ctrl_D_s3 %s  vs ctrl_readout_T %s" % (
                t, s, x["verdict"], ci_txt(x["E2_s3_minus_ctrl_D_s3"]), ci_txt(x["E2_s3_minus_ctrl_readout_T"])))
    L.append("")
    L.append("Q3 transfer (E2_s3 minus the best control judge <= +0.01 and its CI not wholly above +0.01)")
    for t, x in q["Q3"].items():
        L.append("   %-7s %-26s %-17s best %s (%s)  E2_s3 - best %s" % (
            t, x.get("set"), x["verdict"], x.get("best_control_judge"), f4(x.get("best_control_grid_log_loss")),
            ci_txt(x.get("E2_s3_minus_best"))))
    ad = res.get("addendum_ptest") or {}
    if ad.get("status") == "read":
        L.append("   score Perception Test counts, Experiment 1 addendum held-out fit (%s), grid log loss: %s" % (
            ad["setting"], ", ".join("%s %s" % (j, f4(v)) for j, v in ad["grid_log_loss"].items())))
    else:
        L.append("   Experiment 1 addendum held-out Perception Test fit: %s (%s)" % (ad.get("status"), ad.get("path")))
    L.append("")
    q4 = res.get("Q4") or {}
    L.append("Q4 off-task caption drift: %s" % (
        "selected row %s, drift %.4f (limit %.2f; within %s), max up to selected %.4f; trend %s" % (
            q4["selected_row"], q4["drift_selected"], q4["limit"], q4["within_limit"], q4["max_drift_up_to_selected"],
            q4["trend"]) if q4.get("status") == "reported" else "%s (%s)" % (q4.get("status"), q4.get("reason"))))
    L.append("")
    q5 = q["Q5"]
    if q5:
        L.append("Q5 Score shape (LSVQ test, E2_s3): holds %s; (a) below prior %s: E2_s3 - prior (grid; prior %.4f) %s; "
                 "(b) full_d below none %s: full_d - none %s" % (
                     q5["holds"], q5["a_below_prior"], q5["prior_grid_log_loss"], ci_txt(q5["E2_s3_minus_prior_grid"]),
                     q5["b_full_d_below_none"], ci_txt(q5["full_d_minus_none"])))
        L.append("   Spearman at full_d: %s" % ", ".join("%s %s" % (k, f4(v, "%.3f")) for k, v in
                                                       q5["spearman_full_d"].items() if not isinstance(v, dict)))
    L.append("")
    sc = res["types"].get("score") or {}
    sens = sc.get("sensitivity")
    if sens:
        w, c = sens["E2_s3_without"], sens.get("ctrl_readout_T_without") or {}
        L.append("Score step-3 %s: the step-3 temperature refitted WITHOUT %s (%d step-3 rows, label %s, role h %.3f); "
                 "the primary fit keeps it (SPEC_EXP2)" % (sens["label"], w["excluded_item"], w["excluded_rows"],
                                                          w["excluded_item_labels"], w["excluded_item_role_h"]))
        if w.get("T") is None:
            L.append("   %s" % w.get("note"))
        else:
            L.append("   T primary -> without: E2_s3 %.4f -> %.4f; ctrl_readout_T %.4f -> %s" % (
                sc["E2_s3_fit"]["T"], w["T"], sc["control_readout_T_fit"]["T"], f4(c.get("T"))))
            for name, g in sens["grid_log_loss"].items():
                L.append("   %-22s grid log loss primary -> without: E2_s3 %s -> %s; ctrl_readout_T %s -> %s" % (
                    name, f4(g.get("E2_s3")), f4(g.get("E2_s3_without")), f4(g.get("ctrl_readout_T")),
                    f4(g.get("ctrl_readout_T_without"))))
        v, cv = sens["E2_s3_view_weights"], sens.get("ctrl_readout_T_view_weights") or {}
        L.append("Score step-3 %s: the step-3 temperature WITHOUT the per-dataset factor (SPEC §3 view weights only, "
                 "ERRATA_EXP2 X1); the primary fit keeps the factor" % sens["label"])
        L.append("   T primary -> view weights only: E2_s3 %.4f -> %.4f; ctrl_readout_T %.4f -> %s" % (
            sc["E2_s3_fit"]["T"], v["T"], sc["control_readout_T_fit"]["T"], f4(cv.get("T"))))
        for name, g in sens["grid_log_loss"].items():
            L.append("   %-22s grid log loss primary -> view weights only: E2_s3 %s -> %s; ctrl_readout_T %s -> %s" % (
                name, f4(g.get("E2_s3")), f4(g.get("E2_s3_view_weights")), f4(g.get("ctrl_readout_T")),
                f4(g.get("ctrl_readout_T_view_weights"))))
        L.append("")
    for t, e in res["types"].items():
        L.append("== %s: E2_s3 T %.4f on %d step-3 rows (control readout_T T %.4f)" % (
            t, e["E2_s3_fit"]["T"], e["E2_s3_fit"]["n_rows"], e["control_readout_T_fit"]["T"]))
        ctx = e.get("context_addendum") or {}
        ctx_rows = (ctx.get("rows") or {}) if ctx.get("status") == "read" else {}
        if ctx_rows:
            L.append("   ctx.* rows = CONTEXT ONLY, read from the Experiment 1 addendum (%s): ctx.S0.* = S0 in-domain, "
                     "trained with Perception Test; ctx.S3.* = S3, Perception Test held out (training sets = Experiment "
                     "2's option C), zero-shot step 3; ctx.S3.*_s3dev = S3 dev refit (step 3 on Perception Test val)" %
                     ctx["path"])
        for name, s in e["sets"].items():
            L.append("-- %s (%d rows, %d videos)" % (name, s["n_rows"], s["n_videos"]))
            extra = {"noul": ["auroc"], "score": ["spearman", "rps"]}.get(t, [])
            L.append("%-16s %-14s %6s %7s %7s %7s %7s %7s " % ("judge", "part", "n", "LL", "ECE", "Brier", "acc",
                                                                "conf") + " ".join("%7s" % x for x in extra))
            shown = list(s["metrics"].items()) + [(r["name"], r["metrics"]) for r in ctx_rows.get(name, [])]
            for h, mh in shown:
                for part in ("grid", "never_trained"):
                    m = mh.get(part)
                    if not m or not m.get("n"):
                        continue
                    L.append("%-16s %-14s %6d %7s %7s %7s %7s %7s " % (
                        h, part, m["n"], f4(m["log_loss"]), f4(m["ece"]), f4(m["brier"]), f4(m["accuracy"]),
                        f4(m["mean_conf"])) + " ".join("%7s" % f4(m.get(x)) for x in extra))
            for k, b in s["bootstrap"].items():
                if k.endswith(":log_loss") and "grid" in b:
                    L.append("   %-34s grid %s" % (k.split(":")[0].replace("_minus_", " - "), ci_txt(b["grid"])))
        ev = e.get("evidence")
        if ev:
            L.append("-- evidence (NExT-QA test): %d items with a span; win4 seed check %d/%d" % (
                ev["n_items_with_span"], ev["win4_seed_check"]["checked"] - ev["win4_seed_check"]["mismatches"],
                ev["win4_seed_check"]["checked"]))
            for k in ("pooled", "d", "m", "s", "win4"):
                block = ev["win4"] if k == "win4" else ev["halves"][k]
                for h, x in block.items():
                    if x.get("n_pairs"):
                        L.append("   %-6s %-16s pairs %4d  d acc %s  d conf %s  rho %s" % (
                            k, h, x["n_pairs"], ci_txt(x["d_accuracy"]), ci_txt(x["d_confidence"]),
                            f4(cm.rho(x), "%.3f")))
        L.append("-- fixed-family check: overconfidence (mean confidence - accuracy), never-trained minus grid")
        for name, block in e["fixed_family"].items():
            for h, x in block.items():
                oc = x.get("overconfidence")
                if oc:
                    L.append("   %-24s %-8s grid %+.4f never %+.4f change %s" % (
                        name, h, oc["grid"]["point"], oc["never"]["point"], ci_txt(oc["never_minus_grid"])))
        L.append("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- driver

def evaluate(run_dir, control_dir, out_dir, types=cm.TYPES, drift_log=None, items_dir=cm.ITEMS_DIR,
             spans=cm.SPANS_TEST, figures=True, log=print, addendum_path=cm.ADDENDUM_RESULTS):
    """The whole evaluation; returns the results dict (also written to out_dir)."""
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    frozen = cm.check_frozen()
    log("frozen files match their sha256: %s" % ", ".join("%s %s..." % (k, v[:8]) for k, v in frozen.items()))
    items = et.load_items(items_dir)
    log("items: %d from %s" % (len(items), items_dir))
    res = {"settings": {"frozen_sha256": frozen, "run": os.path.abspath(run_dir), "control": os.path.abspath(control_dir),
                        "items": items_dir, "spans": spans, "comparators": {"control": ["ctrl_" + j for j in CTRL],
                                                                            "experiment_1": ["exp1_" + j for j in EXP1],
                                                                            "e2": ["E2_raw"]},
                        "bootstrap": "%d video resamples, seed %d (eval_typed.boot_diff), paired by (item_id, view)" % (
                            et.N_BOOT, et.BOOT_SEED),
                        "readings": dict(cm.READINGS, **vd.READINGS)},
           "types": {}}
    keep, cres = {}, None
    for t in types:
        res["types"][t], keep[t], cres = run_type(t, run_dir, control_dir, items, spans, log, out_dir, figures)
    prior = None
    if "score" in res["types"]:
        prior = np.asarray(cres["types"]["score"]["lsvq_train_prior"]["p"], dtype=np.float64)
    res["rules"] = rule_inputs(res, keep, prior)
    res["addendum_ptest"] = addendum_ptest(addendum_path)
    if "score" in res["types"]:
        res["types"]["score"]["context_addendum"] = addendum_context(addendum_path)
    res["Q4"] = vd.q4(drift_log)
    res["runtime_s"] = round(time.time() - t0, 1)
    cm.write_json(os.path.join(out_dir, "results.json"), res)
    with open(os.path.join(out_dir, "tables.txt"), "w") as f:
        f.write(text_tables(res))
    log("verdict: %s" % res["rules"]["overall"]["verdict"])
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Experiment 2 evaluation and decision rules (CPU).")
    ap.add_argument("--run", required=True, help="SPEC §6 run folder with the Experiment 2 rows")
    ap.add_argument("--control", default=cm.CONTROL_OUT, help="the same-split control's results folder")
    ap.add_argument("--out", default=None, help="default: results/eval_exp2/<run folder name>")
    ap.add_argument("--drift_log", default=None, help="Q4: train_exp2.py's runs/<run>/train_done.json")
    ap.add_argument("--types", default=",".join(cm.TYPES))
    args = ap.parse_args(argv)
    out_dir = os.path.abspath(args.out or os.path.join(cm.EVAL_OUT, os.path.basename(os.path.normpath(args.run))))
    for p in (cm.PKG, os.path.abspath(args.run)):
        if os.path.commonpath([out_dir, p]) == p:
            raise SystemExit("refusing to write under %s" % p)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    lines = []

    def log(msg):
        lines.append("[%7.1f s] %s" % (time.time() - t0, msg))
        print(lines[-1], flush=True)

    try:
        log("threads: OMP %s MKL %s OPENBLAS %s; host %s" % (os.environ.get("OMP_NUM_THREADS"),
                                                          os.environ.get("MKL_NUM_THREADS"),
                                                          os.environ.get("OPENBLAS_NUM_THREADS"), os.uname()[1]))
        evaluate(args.run, args.control, out_dir, [t for t in args.types.split(",") if t], args.drift_log, log=log)
        log("wrote %s" % out_dir)
    finally:
        with open(os.path.join(out_dir, "eval_exp2.log"), "w") as f:
            f.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    main()
