"""Same-split frozen control of Experiment 2 (SPEC_EXP2 §6, EXPECTATIONS_EXP2 §3) on Experiment 1's stored rows, with
the Experiment 1 regression check that proves the plumbing. CPU only. vcdm_typed is imported read-only; this script
writes only into its --out folder (default vcdm_lora/results/control_same_split).

  python3 same_split_control.py [--types choice,noul,score] [--out DIR]

Per type, on the stored rows of vcdm_typed/runs/mass_{ch,nu,sc}_20261129 (one pipeline; only the row selection differs):
  1. Experiment 1 regression: fit rows = split 'train', step-3 rows = split 'val' (Experiment 1's own). The pipeline
     must reproduce vcdm_typed/results/mass_*/results_typed.json to 1e-6: metrics of raw, T_global, T_view, A, A_s3, D,
     D_s3 on every stored test and transfer set (not the Milestone 2 film / Test B Noul sets) and part, the stored
     bootstrap intervals among these judges, the floored shares, the evidence block, the fixed-family check and the
     fitted temperatures; any mismatch stops the run. The per-row probabilities of these re-fitted Experiment 1 judges
     go to probs_exp1_<type>.npz for eval/eval_exp2.py.
  2. Control: fit and step-3 rows of the E2 split (exp2_common.e2_masks). Judges: raw; readout_T (one temperature on
     the step-3 rows, categorical; the frozen twin of E2_s3); T_global and T_view (fitted on the fit rows); A_s3 and
     D_s3 (heads_typed.fit_type: PCA-64 state map and heads on the fit rows, step 3 = T, c on the step-3 rows); also A
     and D before step 3. Per-row probabilities of every judge -> probs_<type>.npz (with the step-3 and fit keys).
Evaluation (SPEC §8 through eval_typed): the test and transfer sets as eval_typed.run_type groups them; metrics per
part (grid, never-trained, all, each view); paired video bootstraps (1,000 resamples, seed 0); evidence tests (halves,
win4) on NExT-QA test for Choice and Noul; the fixed-family check; reliability figures. Score: the LSVQ constant train
prior (Q5 of EXPECTATIONS_EXP2) is recomputed and checked against diag_score_baselines.json.
"""
import argparse
import json
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import exp2_common as cm  # noqa: E402  (puts vcdm_typed and vlm2vcdm on the path, read-only)

ht, et = cm.ht, cm.et
TOL = 1e-6
REG_JUDGES = ("raw", "T_global", "T_view", "A", "A_s3", "D", "D_s3")
CONTROL_JUDGES = ("raw", "readout_T", "T_global", "T_view", "A_s3", "D_s3")         # EXPECTATIONS_EXP2 §3
SAVED_CONTROL = ("raw", "readout_T", "T_global", "T_view", "A", "A_s3", "D", "D_s3")
FF_JUDGES = tuple(et.SHIPPED) + ("readout_T",)


def comparisons(judges):
    """eval_typed.comparisons plus the readout_T comparisons, restricted to the judges present."""
    c = et.comparisons(list(judges)) + [("D_s3", "readout_T"), ("A_s3", "readout_T"), ("readout_T", "raw"),
                                        ("readout_T", "T_global"), ("readout_T", "T_view")]
    return [(a, b) for a, b in c if a in judges and b in judges]


def no_h(d):
    return {k: v for k, v in d.items() if k != "h"}


# ---------------------------------------------------------------- fit and evaluate one row selection

def fit_judges(d, fit, s3, n_pca=ht.N_PCA, kinds=("A", "D"), log=print):
    """eval_typed.fit_type_from_run with the rows given: state map on the fit rows (eval_typed.attach_states), T_global,
    T_view, heads and their step 3 (heads_typed.fit_type, step 3 on the s3 rows), plus readout_T on the s3 rows."""
    states, _ = et.attach_states(d, fit, n_pca, False, ht.N_PCA_OPT)
    base = no_h(d)
    dtr, ds3 = ht.subset(base, fit), ht.subset(base, s3)
    wtr, ws3 = ht.row_weights(dtr["weight"], dtr["dataset"]), ht.row_weights(ds3["weight"], ds3["dataset"])
    models = ht.fit_type(dtr, wtr, kinds=kinds, step3="val", d_val=ds3, w_val=ws3)
    rt = cm.fit_readout_T(ds3, ws3)
    clipped = [v for v in sorted(models["T_view"]) if models["T_view"][v]["clipped"]]
    info = {"note": "n_train_rows = fit rows, n_val_rows = step-3 rows",
            "n_train_rows": int(fit.sum()), "n_train_videos": int(len(set(dtr["video_id"].tolist()))),
            "n_train_items": int(len(set(dtr["item_id"].tolist()))),
            "n_val_rows": int(s3.sum()), "n_val_videos": int(len(set(ds3["video_id"].tolist()))),
            "n_val_items": int(len(set(ds3["item_id"].tolist()))), "states": states,
            "T_global": models["T_global"], "T_view": models["T_view"], "T_view_clipped": clipped,
            "n_T_view_clipped": len(clipped), "heads": models["heads"], "readout_T": rt,
            "train_datasets": {ds: {"n_rows": int((dtr["dataset"] == ds).sum()),
                                    "total_weight": float(wtr[dtr["dataset"] == ds].sum())}
                               for ds in sorted(set(dtr["dataset"].tolist()))},
            "step3_datasets": {ds: {"n_rows": int((ds3["dataset"] == ds).sum()),
                                    "total_weight": float(ws3[ds3["dataset"] == ds].sum())}
                               for ds in sorted(set(ds3["dataset"].tolist()))},
            "train_views": sorted(set(dtr["view"].tolist()))}
    log("  fitted on %d rows (%d items, %d videos), step 3 on %d rows (%d items, %d videos); D lambda %s; step 3 %s; "
        "readout_T T %.4f%s; T_global %.4f; %s" % (
            info["n_train_rows"], info["n_train_items"], info["n_train_videos"], info["n_val_rows"],
            info["n_val_items"], info["n_val_videos"],
            "%.4g" % models["heads"]["D"]["lam"] if "D" in models["heads"] else "-",
            ", ".join("%s T %.4f c %+.4f" % (k, h["step3"]["T"], h["step3"]["c"]) for k, h in models["heads"].items())
            or "-", rt["T"], " (CLIPPED: %s)" % rt["note"] if rt["clipped"] else "", models["T_global"]["T"],
            ht.clip_summary(models)))
    return models, rt, info


def predict(models, rt, sub):
    logits, info = ht.predict_type(models, sub)
    p = et.head_probs(models["form"], logits)
    p["readout_T"] = cm.readout_T_probs(rt, sub)
    return p, info


def evaluate_selection(type_, d, fit, s3, items, spans, e2, log, fig_dir=None, kinds=("A", "D"),
                       n_boot=et.N_BOOT, seed=et.BOOT_SEED):
    """Fit on the selection, then evaluate every test / transfer set (eval_typed.run_type's groups). Returns (result,
    kept rows {field: array} and probabilities {judge: p} of the per-dataset sets, figure paths)."""
    cm.check_selection(d, fit, s3, e2=e2)
    models, rt, fit_info = fit_judges(d, fit, s3, kinds=kinds, log=log)
    base = no_h(d)
    out = {"fit": fit_info, "sets": {}, "fixed_family": {}}
    kept_rows, kept_p, figs = [], [], []
    for name, m, per_ds in cm.eval_groups(base):
        sub = ht.subset(base, m)
        p, info = predict(models, rt, sub)
        rows = cm.judge_rows(p, sub, type_)
        out["sets"][name] = {"n_rows": int(len(sub["label"])), "n_videos": int(len(set(sub["video_id"].tolist()))),
                             "T_view_rules": info["T_view_rules"],
                             "slope_info": {k: v for k, v in info.items() if k != "T_view_rules"},
                             "metrics": cm.judge_metrics(p, sub, type_, per_ds),
                             "bootstrap": cm.paired_boot(rows, comparisons(list(p)), sub, n_boot, seed)}
        out["fixed_family"][name] = cm.fixed_family_block(p, sub, type_, [h for h in FF_JUDGES if h in p], per_ds,
                                                          n_boot, seed)
        if type_ in ("noul", "choice") and name == "test/nextqa" and items:
            out["evidence"] = et.evidence_block(type_, sub, rows, items, spans, n_boot, seed)
        if not name.endswith("/all"):
            kept_rows.append(cm.row_fields(sub, [name] * len(sub["label"])))
            kept_p.append(p)
        if fig_dir is not None:
            figs += cm.reliability(os.path.join(fig_dir, "reliability_%s_%s" % (type_, name.replace("/", "_"))), p,
                                   sub, rows, [h for h in CONTROL_JUDGES if h in p],
                                   "control, %s, %s" % (type_, name))
        mm = out["sets"][name]["metrics"]
        part = "grid" if "grid" in mm["raw"] else "all"
        log("  %s %s: LL %s %s" % (type_, name, part, " ".join(
            "%s %.4f" % (h, mm[h][part]["log_loss"]) for h in CONTROL_JUDGES if h in mm and mm[h][part].get("n"))))
    rows_all = {k: np.concatenate([r[k] for r in kept_rows]) for k in kept_rows[0]}
    p_all = {h: np.concatenate([p[h] for p in kept_p]) for h in kept_p[0]}
    return out, rows_all, p_all, figs, rt


# ---------------------------------------------------------------- the Experiment 1 regression check

def _cmp(a, b, path, tol, acc):
    """Recomputed (JSON-clean) value a against stored value b; numbers within tol, ints and strings exact, a stored
    null only against null."""
    if isinstance(b, dict):
        if not isinstance(a, dict):
            acc["mism"].append("%s: stored a dict, recomputed %r" % (path, a))
            return
        if set(a) != set(b):
            acc["mism"].append("%s: keys only recomputed %s, only stored %s" % (path, sorted(set(a) - set(b)),
                                                                                sorted(set(b) - set(a))))
        for k in b:
            if k in a:
                _cmp(a[k], b[k], "%s/%s" % (path, k), tol, acc)
    elif isinstance(b, list):
        if not isinstance(a, list) or len(a) != len(b):
            acc["mism"].append("%s: stored list of %d, recomputed %r" % (path, len(b), a))
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _cmp(x, y, "%s[%d]" % (path, i), tol, acc)
    else:
        acc["n"] += 1
        if b is None or a is None or isinstance(b, (bool, str)) or isinstance(a, (bool, str)):
            if a != b:
                acc["mism"].append("%s: recomputed %r, stored %r" % (path, a, b))
            return
        diff = abs(float(a) - float(b))
        acc["max"] = max(acc["max"], diff)
        exact = isinstance(a, int) and isinstance(b, int)
        if (exact and a != b) or diff > tol:
            acc["mism"].append("%s: recomputed %r, stored %r (diff %.3g)" % (path, a, b, diff))


def regression_check(mine, stored, judges=REG_JUDGES, tol=TOL):
    """Experiment 1's stored results of one type (results_typed.json['types'][type]) against the recomputed ones."""
    import analyze
    mine = analyze.clean(mine)
    acc = {"n": 0, "max": 0.0, "mism": []}
    skipped = []
    for name, ss in stored["sets"].items():
        if name.startswith("m2/"):
            skipped.append(name)
            continue
        ms = mine["sets"].get(name)
        if ms is None:
            acc["mism"].append("set %s not recomputed" % name)
            continue
        for k in ("n_rows", "n_videos", "T_view_rules"):
            _cmp(ms[k], ss[k], "%s/%s" % (name, k), tol, acc)
        for j in judges:
            _cmp(ms["metrics"].get(j), ss["metrics"][j], "%s/metrics/%s" % (name, j), tol, acc)
        for kind in ("A", "D"):
            _cmp(ms["slope_info"].get(kind), ss["slope_info"][kind], "%s/slope_info/%s" % (name, kind), tol, acc)
        for key, sb in ss["bootstrap"].items():
            a, b = key.split(":")[0].split("_minus_")
            if a in judges and b in judges:
                _cmp(ms["bootstrap"].get(key), sb, "%s/bootstrap/%s" % (name, key), tol, acc)
    if "evidence" in stored:
        em, es = mine.get("evidence") or {}, stored["evidence"]
        for k in ("n_items_with_span", "n_items_span_without_frame_meta", "win4_seed_check"):
            _cmp(em.get(k), es[k], "evidence/%s" % k, tol, acc)
        for part, block in es["halves"].items():
            for j in judges:
                _cmp((em.get("halves") or {}).get(part, {}).get(j), block[j], "evidence/halves/%s/%s" % (part, j),
                     tol, acc)
        for j in judges:
            _cmp((em.get("win4") or {}).get(j), es["win4"][j], "evidence/win4/%s" % j, tol, acc)
    for name, block in stored["fixed_family"].items():
        if name.startswith("m2/"):
            continue
        for j, sb in block.items():
            if j in judges:
                _cmp(mine["fixed_family"].get(name, {}).get(j), sb, "fixed_family/%s/%s" % (name, j), tol, acc)
    fm, fs = mine["fit"], stored["fit"]
    for k in ("n_train_rows", "n_train_videos", "n_val_rows"):
        _cmp(fm[k], fs[k], "fit/%s" % k, tol, acc)
    _cmp(fm["states"]["pca_explained_variance"], fs["states"]["pca_explained_variance"],
         "fit/states/pca_explained_variance", tol, acc)
    for k in ("T", "tau_fitted", "clipped"):
        _cmp(fm["T_global"][k], fs["T_global"][k], "fit/T_global/%s" % k, tol, acc)
    for v, t in fs["T_view"].items():
        _cmp(fm["T_view"].get(v, {}).get("T"), t["T"], "fit/T_view/%s/T" % v, tol, acc)
    for kind in ("A", "D"):
        hm, hs = fm["heads"][kind], fs["heads"][kind]
        _cmp(hm["lam"], hs["lam"], "fit/heads/%s/lam" % kind, tol, acc)
        for k in ("T", "c", "clipped"):
            _cmp(hm["step3"][k], hs["step3"][k], "fit/heads/%s/step3/%s" % (kind, k), tol, acc)
    return {"status": "PASS" if not acc["mism"] else "FAIL", "numbers_compared": acc["n"],
            "max_abs_diff": acc["max"], "tolerance": tol, "judges": list(judges), "n_mismatches": len(acc["mism"]),
            "mismatches": acc["mism"][:100], "skipped_sets": skipped,
            "compared": "metrics (every part and field), floored shares, stored bootstrap intervals among the judges, "
                        "evidence block, fixed-family check, fitted temperatures, lambdas and step 3"}


# ---------------------------------------------------------------- the LSVQ train prior

def prior_block(d, diag_path=cm.DIAG_SCORE, tol=TOL):
    """The constant LSVQ train prior and its log loss on the LSVQ test rows (grid, full_d, none), checked against
    diag_score_baselines.json (label_prior) unless diag_path is None."""
    prior = cm.lsvq_train_prior(d)
    diag = None
    if diag_path is not None:
        with open(diag_path) as f:
            diag = json.load(f)
    out = {"p": prior.tolist(), "rule": "SPEC §3 view-weighted label frequencies of the LSVQ train rows, grid views",
           "diag": diag_path, "parts": {}}
    bad = []
    view, test = np.asarray(d["view"]), (np.asarray(d["split"]) == "test") & (np.asarray(d["dataset"]) == "lsvq")
    for part, pm in (("grid", np.isin(view, ht.GRID_VIEWS)), ("full_d", view == "full_d"), ("none", view == "none")):
        m = test & pm
        ll = float(-np.log(np.clip(prior[np.asarray(d["label"])[m]], et.EPS, 1.0)).mean())
        out["parts"][part] = {"n": int(m.sum()), "log_loss": ll}
        if diag is None:
            continue
        want = diag["lsvq"]["parts"][part]["label_prior"]["LL"]
        out["parts"][part].update(diag=want, abs_diff=abs(ll - want))
        if abs(ll - want) > tol:
            bad.append("%s: %.6f vs diag %.6f" % (part, ll, want))
    if bad:
        raise SystemExit("LSVQ train prior differs from diag_score_baselines: " + "; ".join(bad))
    return out


# ---------------------------------------------------------------- one type

def split_block(log):
    vids = cm.nextqa_val_videos()
    sm = cm.split_map(vids)
    n_tr = sum(1 for s in sm.values() if s == "train")
    out = {"n_val_videos": len(vids), "E2_train": n_tr, "E2_holdout": len(vids) - n_tr,
           "rule": "u = int(sha256('exp2|val|<video_id>').hexdigest()[:16], 16) / 2^64; E2-train if u < 0.70",
           "roles": "h = int(sha256('exp2|role|<item_id>').hexdigest()[:16], 16) / 2^64; Score step 3: h < 0.5"}
    if os.path.exists(cm.SPLIT_FILE):
        theirs = cm.read_split_file(cm.SPLIT_FILE)
        if theirs != sm:
            diff = sorted(set(theirs) ^ set(sm)) + sorted(v for v in set(theirs) & set(sm) if theirs[v] != sm[v])
            raise SystemExit("data/split_exp2.json differs from the SPEC_EXP2 §1 split: %d videos (first %s)" % (
                len(diff), diff[:5]))
        out["split_file_check"] = "match (%s, %d videos)" % (cm.SPLIT_FILE, len(theirs))
    else:
        out["split_file_check"] = "not checked: %s does not exist yet" % cm.SPLIT_FILE
    log("split: %d NExT-QA val videos -> E2-train %d, E2-holdout %d; split file: %s" % (
        len(vids), n_tr, len(vids) - n_tr, out["split_file_check"]))
    return out


def run_type(type_, items, log, out_dir, run_dir=None, stored_path=None, spans=cm.SPANS_TEST, e2_masks=cm.e2_masks,
             e2_check=True, kinds=("A", "D"), figures=True, prior_diag=cm.DIAG_SCORE):
    """Regression (Experiment 1's selection) then control (E2 selection) for one type; writes probs_exp1_<type>.npz
    and probs_<type>.npz into out_dir. Returns the type's result block."""
    t0 = time.time()
    run_dir = run_dir or cm.EXP1_RUNS[type_]
    stored_path = stored_path or cm.EXP1_RESULTS[type_]
    rows_, h, _, cov = ht.load_run(run_dir, types=(type_,), with_optend=False, allow_partial=False)
    d = ht.typed_data(rows_, h)
    del rows_, h
    if type_ == "score":
        d["raw_label"] = et.raw_labels(d, items)
    log("%s: %d rows from %s (complete %s)" % (type_, len(d["label"]), run_dir, cov["complete"]))
    with open(stored_path) as f:
        stored = json.load(f)["types"][type_]
    log("%s: Experiment 1 regression (fit = train rows, step 3 = val rows)" % type_)
    fit1, s31 = cm.exp1_masks(d)
    reg_res, reg_rows, reg_p, _, _ = evaluate_selection(type_, d, fit1, s31, items, spans, False, log, kinds=kinds)
    reg = regression_check(reg_res, stored)
    log("%s: regression %s: %d numbers compared, max |diff| %.3g (tolerance %.0e)%s" % (
        type_, reg["status"], reg["numbers_compared"], reg["max_abs_diff"], TOL,
        "" if reg["status"] == "PASS" else "; first mismatches:\n    " + "\n    ".join(reg["mismatches"][:20])))
    out = {"exp1_regression": reg, "coverage": cov}
    if reg["status"] != "PASS":
        return out
    cm.save_probs(os.path.join(out_dir, "probs_exp1_%s.npz" % type_), reg_rows,
                  {j: reg_p[j] for j in REG_JUDGES})
    log("%s: control (E2 split)" % type_)
    fit2, s32 = e2_masks(d)
    ctl, rows_c, p_c, figs, rt = evaluate_selection(type_, d, fit2, s32, items, spans, e2_check, log,
                                                    fig_dir=out_dir if figures else None, kinds=kinds)
    base = no_h(d)
    extra = {"step3_key": base["key"][s32], "step3_label": base["label"][s32], "step3_video_id": base["video_id"][s32],
             "step3_dataset": base["dataset"][s32], "step3_split": base["split"][s32],
             "step3_weight": base["weight"][s32], "fit_key": base["key"][fit2]}
    saved = {j: p_c[j] for j in SAVED_CONTROL if j in p_c}
    if type_ == "score":
        infos, p_sens = score_sensitivity(base, s32, rows_c, p_c, log)
        ctl["fit"]["readout_T_sensitivity"] = infos["readout_T_sens"]
        ctl["fit"]["readout_T_sensitivity_view_weights"] = infos["readout_T_vw"]
        saved.update(p_sens)
    cm.save_probs(os.path.join(out_dir, "probs_%s.npz" % type_), rows_c, saved, extra)
    ctl["selection"] = {"fit": {"rows": int(fit2.sum()), "items": int(len(set(base["item_id"][fit2].tolist()))),
                                "videos": int(len(set(base["video_id"][fit2].tolist()))),
                                "by_dataset_split": _counts(base, fit2)},
                        "step3": {"rows": int(s32.sum()), "items": int(len(set(base["item_id"][s32].tolist()))),
                                  "videos": int(len(set(base["video_id"][s32].tolist()))),
                                  "by_dataset_split": _counts(base, s32)}}
    out["control"] = ctl
    out["figures"] = [os.path.basename(p) for p in figs]
    if type_ == "score":
        out["lsvq_train_prior"] = prior_block(d, prior_diag)
        log("score: LSVQ train prior %s; test grid log loss %.6f (diag %s)" % (
            np.round(out["lsvq_train_prior"]["p"], 4).tolist(), out["lsvq_train_prior"]["parts"]["grid"]["log_loss"],
            out["lsvq_train_prior"]["parts"]["grid"].get("diag", "not checked")))
    out["runtime_s"] = round(time.time() - t0, 1)
    return out


def score_sensitivity(base, s3, rows_c, p_c, log):
    """The supervisor's Score sensitivity lines (reporting only, used in no rule), each with its T and the grid log
    loss per Score set beside the primary readout_T:
      readout_T_sens  readout_T refitted without the single LSVQ val item at level 1 (exp2_common.SENS_ITEM);
      readout_T_vw    readout_T with the SPEC §3 view weights alone, no per-dataset factor (ERRATA_EXP2 X1).
    Returns ({name: info}, {name: per-row probabilities on the evaluated rows in rows_c's order})."""
    d_s3 = ht.subset(base, s3)
    pos = {k: i for i, k in enumerate(base["key"].tolist())}
    sub = ht.subset(base, np.array([pos[k] for k in rows_c["key"].tolist()]))
    fits = {"readout_T_sens": cm.fit_readout_T_without(d_s3), "readout_T_vw": cm.fit_readout_T_view_weighted(d_s3)}
    what = {"readout_T_sens": "readout_T without %s" % cm.SENS_ITEM,
            "readout_T_vw": "readout_T without the per-dataset factor (view weights only, ERRATA_EXP2 X1)"}
    infos, probs = {}, {}
    for name, (fit, info) in fits.items():
        infos[name] = info
        if fit is None:
            log("score: %s: %s: %s" % (cm.SENS_LABEL, what[name], info["note"]))
            continue
        p = probs[name] = cm.readout_T_probs(fit, sub)
        info["grid_log_loss"] = {}
        for set_name in dict.fromkeys(rows_c["set"].tolist()):
            m = rows_c["set"] == set_name
            ss = ht.subset(sub, m)
            info["grid_log_loss"][set_name] = {"readout_T": cm.grid_log_loss(p_c["readout_T"][m], ss, "score"),
                                               name: cm.grid_log_loss(p[m], ss, "score")}
        log("score: %s: %s: T %.4f%s; grid log loss %s" % (
            cm.SENS_LABEL, what[name], info["T"], " (clipped: identity)" if info.get("clipped") else "",
            ", ".join("%s %.4f -> %.4f" % (k, v["readout_T"], v[name]) for k, v in info["grid_log_loss"].items())))
    return infos, probs


def _counts(d, m):
    out = {}
    for ds, sp in sorted(set(zip(d["dataset"][m].tolist(), d["split"][m].tolist()))):
        mm = m & (d["dataset"] == ds) & (d["split"] == sp)
        out["%s/%s" % (ds, sp)] = {"rows": int(mm.sum()), "items": int(len(set(d["item_id"][mm].tolist())))}
    return out


# ---------------------------------------------------------------- tables

def f3(x, fmt="%.4f"):
    return "   -   " if x is None or (isinstance(x, float) and not np.isfinite(x)) else fmt % x


def summary_lines(res):
    L = ["SAME-SPLIT FROZEN CONTROL (SPEC_EXP2 §6) on Experiment 1's stored rows. Fit rows: Choice/Noul = NExT-QA val "
         "rows on E2-train videos; Score = LSVQ train + NExT-QA train counts + NExT-QA val counts on E2-train videos. "
         "Step-3 rows: the E2 step-3 rows (SPEC_EXP2 §1). readout_T = one categorical temperature on the step-3 rows "
         "(frozen twin of E2_s3). Perception Test is never fitted (its Score test set is transfer).", ""]
    sp = res.get("split", {})
    L.append("split: %s NExT-QA val videos -> E2-train %s, E2-holdout %s; split file: %s" % (
        sp.get("n_val_videos"), sp.get("E2_train"), sp.get("E2_holdout"), sp.get("split_file_check")))
    L.append("")
    L.append("Experiment 1 regression (Experiment 1's fit/step-3 rows through this pipeline, against "
             "results_typed.json; judges %s):" % ", ".join(REG_JUDGES))
    for t, e in res["types"].items():
        r = e["exp1_regression"]
        L.append("  %-7s %s  %d numbers, max |diff| %.3g, tolerance %.0e%s" % (
            t, r["status"], r["numbers_compared"], r["max_abs_diff"], r["tolerance"],
            ("; skipped sets %s" % ", ".join(r["skipped_sets"])) if r["skipped_sets"] else ""))
    L.append("")
    L.append("KEY TABLE: grid log loss (10 trained views pooled) per type and set")
    L.append("%-7s %-26s %8s %8s %8s %8s %8s %8s" % ("type", "set", "raw", "readT", "T_glob", "T_view", "A_s3",
                                                    "D_s3"))
    for t, e in res["types"].items():
        if "control" not in e:
            continue
        for name, s in e["control"]["sets"].items():
            mm = s["metrics"]
            L.append("%-7s %-26s %s" % (t, name, " ".join(
                "%8s" % f3(mm[h]["grid"]["log_loss"]) if h in mm and mm[h].get("grid", {}).get("n") else "%8s" % "-"
                for h in CONTROL_JUDGES)))
    L.append("")
    L.append("KEY TABLE: evidence (NExT-QA test), rho = d confidence / d accuracy of hit - miss pairs")
    for t, e in res["types"].items():
        ev = (e.get("control") or {}).get("evidence")
        if not ev:
            continue
        for h in ("readout_T", "D_s3", "A_s3", "raw"):
            w, hv = ev["win4"].get(h), ev["halves"]["pooled"].get(h)
            if not w:
                continue
            L.append("  %-7s %-9s win4: pairs %d d acc %+.4f [%+.4f, %+.4f] d conf %+.4f [%+.4f, %+.4f] rho %s | halves "
                     "pooled: pairs %d d acc %+.4f d conf %+.4f rho %s" % (
                         t, h, w["n_pairs"], w["d_accuracy"]["point"], *w["d_accuracy"]["ci95"],
                         w["d_confidence"]["point"], *w["d_confidence"]["ci95"], f3(cm.rho(w), "%.3f"),
                         hv["n_pairs"], hv["d_accuracy"]["point"], hv["d_confidence"]["point"],
                         f3(cm.rho(hv), "%.3f")))
    L.append("")
    for t, e in res["types"].items():
        if "control" not in e:
            continue
        f = e["control"]["fit"]
        rt = f["readout_T"]
        L.append("%s: readout_T T %.4f (fitted 1/T %.4f) on %d step-3 rows %s; T_global %.4f; A_s3 step 3 T %.4f c %+.4f; "
                 "D_s3 step 3 T %.4f c %+.4f; D lambda %.4g" % (
                     t, rt["T"], rt["tau_fitted"], rt["n_rows"], rt["datasets"], f["T_global"]["T"],
                     f["heads"]["A"]["step3"]["T"], f["heads"]["A"]["step3"]["c"], f["heads"]["D"]["step3"]["T"],
                     f["heads"]["D"]["step3"]["c"], f["heads"]["D"]["lam"]))
        if t == "score" and "lsvq_train_prior" in e:
            pr = e["lsvq_train_prior"]
            L.append("score: LSVQ constant train prior %s: LSVQ test grid log loss %.4f (diag %s)" % (
                np.round(pr["p"], 4).tolist(), pr["parts"]["grid"]["log_loss"],
                f3(pr["parts"]["grid"].get("diag"))))
        sens = f.get("readout_T_sensitivity") or {}
        if sens.get("T") is not None:
            L.append("score: %s: readout_T refitted without %s (%d step-3 rows, label %s): T %.4f (primary %.4f); "
                     "grid log loss primary -> without: %s" % (
                         cm.SENS_LABEL, sens["excluded_item"], sens["excluded_rows"], sens["excluded_item_labels"],
                         sens["T"], rt["T"], ", ".join("%s %.4f -> %.4f" % (k, v["readout_T"], v["readout_T_sens"])
                                                       for k, v in sens["grid_log_loss"].items())))
        elif t == "score" and sens:
            L.append("score: %s: %s" % (cm.SENS_LABEL, sens.get("note")))
        vw = f.get("readout_T_sensitivity_view_weights") or {}
        if vw.get("T") is not None:
            L.append("score: %s: readout_T without the per-dataset factor (view weights only, ERRATA_EXP2 X1): T %.4f "
                     "(primary %.4f); grid log loss primary -> without: %s" % (
                         cm.SENS_LABEL, vw["T"], rt["T"], ", ".join("%s %.4f -> %.4f" % (k, v["readout_T"],
                                                                                         v["readout_T_vw"])
                                                                    for k, v in vw["grid_log_loss"].items())))
        if rt.get("clipped"):
            L.append("%s: readout_T CLIPPED: %s" % (t, rt["note"]))
    L.append("")
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(description="Same-split frozen control of Experiment 2 + Experiment 1 regression.")
    ap.add_argument("--types", default="choice,noul,score")
    ap.add_argument("--out", default=cm.CONTROL_OUT)
    args = ap.parse_args(argv)
    out_dir = os.path.abspath(args.out)
    if os.path.commonpath([out_dir, cm.PKG]) == cm.PKG:
        raise SystemExit("refusing to write under %s" % cm.PKG)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    lines = []

    def log(msg):
        lines.append("[%7.1f s] %s" % (time.time() - t0, msg))
        print(lines[-1], flush=True)

    def flush():
        with open(os.path.join(out_dir, "control.log"), "w") as f:
            f.write("\n".join(lines) + "\n")

    try:
        frozen = cm.check_frozen()
        log("frozen files match their sha256: %s" % ", ".join("%s %s..." % (k, v[:8]) for k, v in frozen.items()))
        log("threads: OMP %s MKL %s OPENBLAS %s; host %s" % (os.environ.get("OMP_NUM_THREADS"),
                                                          os.environ.get("MKL_NUM_THREADS"),
                                                          os.environ.get("OPENBLAS_NUM_THREADS"), os.uname()[1]))
        items = et.load_items(cm.ITEMS_DIR)
        log("items: %d from %s" % (len(items), cm.ITEMS_DIR))
        res = {"settings": {"frozen_sha256": frozen, "exp1_runs": cm.EXP1_RUNS, "exp1_results": cm.EXP1_RESULTS,
                            "items": cm.ITEMS_DIR, "spans": cm.SPANS_TEST, "n_pca": ht.N_PCA,
                            "lambda_grid": list(ht.LAMBDAS), "slope_floor": ht.SLOPE_FLOOR,
                            "bootstrap": "%d video resamples, seed %d (eval_typed.boot_diff)" % (et.N_BOOT,
                                                                                               et.BOOT_SEED),
                            "readings": cm.READINGS, "regression_tolerance": TOL,
                            "control_judges": list(CONTROL_JUDGES)},
               "split": split_block(log), "types": {}}
        failed = []
        for t in [x for x in args.types.split(",") if x]:
            res["types"][t] = run_type(t, items, log, out_dir)
            if res["types"][t]["exp1_regression"]["status"] != "PASS":
                failed.append(t)
                break
        res["runtime_s"] = round(time.time() - t0, 1)
        cm.write_json(os.path.join(out_dir, "results.json"), res)
        if failed:
            raise SystemExit("Experiment 1 regression FAILED for %s: the control was not run (see control.log)" %
                             ", ".join(failed))
        with open(os.path.join(out_dir, "tables.txt"), "w") as f:
            f.write("\n".join(summary_lines(res)) + "\n")
            f.write("FULL TABLES (eval_typed.text_tables layout; 'train rows' = fit rows, 'val rows' = step-3 rows; "
                    "readout_T added as a judge)\n\n")
            f.write(et.text_tables({"types": {t: e["control"] for t, e in res["types"].items()}}))
        log("wrote %s (results.json, tables.txt, probs_*.npz, figures)" % out_dir)
    finally:
        flush()
    return 0


if __name__ == "__main__":
    main()
