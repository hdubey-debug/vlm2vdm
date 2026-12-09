"""Decision rules of EXPECTATIONS_EXP2_20261130 §4 (frozen) as pure functions of the numbers eval_exp2.py computes.
Every number a rule consumes is returned beside its verdict. "CI" = the 95 % percentile interval of the paired video
bootstrap (1,000 resamples, Experiment 1's seed); "grid" = log loss pooled over the 10 grid views.

  Q1 evidence sensitivity (NExT-QA test win4 hit-vs-miss pairs; Choice and Noul separately): rho = d_conf / d_acc of
     E2_s3 (hit minus miss). "CI excludes 0" = wholly ABOVE 0 (ERRATA_EXP2 X3): 'not evaluable' unless d_acc's CI lies
     wholly above 0 (it includes 0, or lies wholly below 0); else 'pass' if rho >= 0.6 and d_conf's CI lies wholly
     above 0; else 'fail'.
  Q2 in-domain calibration (grid log loss, E2_s3 minus a control judge): 'better' if below BOTH control D_s3 and
     control readout_T with each CI wholly below 0; 'worse' if above EITHER with its CI wholly above 0; else 'equal'.
  Q3 transfer: 'no transfer loss' if E2_s3 minus the best control judge on the set is <= +0.01 (point) and its CI
     does not lie wholly above +0.01; else 'transfer loss'.
  Q4 off-task: the caption drift of the selected checkpoint and its trend (reported; no verdict).
  Q5 Score shape (LSVQ test, E2_s3): (a) grid log loss below the constant train prior with the CI wholly below;
     (b) log loss at full_d below that at none with the CI wholly below; Spearman at full_d reported.
  Overall: 'LoRA adds evidence-sensitive calibration' if Q1 passes for Choice or Noul AND Q2 is not 'worse' for
     Choice or Noul AND Q3 holds on VideoCon and Perception Test Choice; else 'LoRA improves calibration, not evidence
     sensitivity' if Q2 is 'better' for at least one type and Q1 fails both (= passes for neither type, ERRATA_EXP2
     X4); else 'no gain'.
Where the frozen text leaves a choice, the reading used is in READINGS (written into results.json); the supervisor's
rulings X3-X5 of ERRATA_EXP2.md fix them.
"""
import json

RHO_MIN = 0.6
TRANSFER_MARGIN = 0.01
DRIFT_MAX = 0.10
VERDICT_1 = "LoRA adds evidence-sensitive calibration"
VERDICT_2 = "LoRA improves calibration, not evidence sensitivity"
VERDICT_3 = "no gain"
READINGS = {
    "q1_fails_both": "ERRATA_EXP2 X4: 'Q1 fails both' = Q1 passes for neither type ('not evaluable' counts as not "
                     "passing), which makes the three verdicts exhaustive",
    "q1_direction": "ERRATA_EXP2 X3: 'CI excludes 0' = wholly ABOVE 0 for both d_conf and d_acc (hit minus miss); a "
                    "d_acc CI wholly below 0 makes Q1 'not evaluable'",
    "q2_not_worse": "ERRATA_EXP2 X5: 'Q2 is not worse for Choice or Noul' = neither Choice nor Noul is 'worse'",
    "q2_better_type": "ERRATA_EXP2 X5: a type counts as 'better' when any of its Q2 sets is 'better' (Score: LSVQ test "
                      "or NExT-QA counts test)",
    "q3_best": "ERRATA_EXP2 X5: best control judge = the lowest grid log loss on the set among the control judges raw, "
               "readout_T, T_global, T_view, A_s3, D_s3 (point estimates)",
    "q5_cis": "ERRATA_EXP2 X5: (a) paired per-row (E2_s3 - constant LSVQ train prior) log loss on the LSVQ test grid "
              "rows; (b) paired per item (full_d - none) log loss of E2_s3; video bootstrap",
    "q4": "from --drift_log = train_exp2.py's runs/<run>/train_done.json (selected checkpoint and validation history) "
          "when given; otherwise 'not available'",
}


def _ci(x):
    ci = (x or {}).get("ci95") or [None, None]
    return ci[0], ci[1]


def ci_below(x, bound=0.0):
    _, hi = _ci(x)
    return hi is not None and hi < bound


def ci_above(x, bound=0.0):
    lo, _ = _ci(x)
    return lo is not None and lo > bound


def q1(win4, halves_pooled=None, references=None):
    """win4 / halves_pooled: eval_typed.paired_evidence results of E2_s3; references: {name: rho} reported only."""
    out = {"win4": win4, "halves_pooled": halves_pooled, "references_rho": references or {}, "rho": None}
    if not win4 or not win4.get("n_pairs"):
        out.update(status="not evaluable", reason="no win4 hit-miss pairs")
        return out
    dacc, dconf = win4["d_accuracy"], win4["d_confidence"]
    if dacc["point"]:
        out["rho"] = dconf["point"] / dacc["point"]
    if halves_pooled and halves_pooled.get("n_pairs") and halves_pooled["d_accuracy"]["point"]:
        out["halves_rho"] = halves_pooled["d_confidence"]["point"] / halves_pooled["d_accuracy"]["point"]
    if not ci_above(dacc):                                    # ERRATA_EXP2 X3: evaluable only if wholly above 0
        out.update(status="not evaluable", reason="d_acc's CI %s %s" % (
            list(_ci(dacc)), "lies wholly below 0" if ci_below(dacc) else "includes 0"))
        return out
    checks = {"rho >= %.1f" % RHO_MIN: out["rho"] is not None and out["rho"] >= RHO_MIN,
              "d_conf CI wholly above 0": ci_above(dconf), "d_acc CI wholly above 0": True}
    out["checks"] = checks
    out["status"] = "pass" if all(checks.values()) else "fail"
    return out


def q2(vs_D, vs_T):
    """vs_D, vs_T: {point, ci95, n} of E2_s3 minus control D_s3 / control readout_T, grid log loss."""
    better = ci_below(vs_D) and ci_below(vs_T)
    worse = ci_above(vs_D) or ci_above(vs_T)
    return {"verdict": "better" if better else ("worse" if worse else "equal"),
            "E2_s3_minus_ctrl_D_s3": vs_D, "E2_s3_minus_ctrl_readout_T": vs_T}


def q3(control_grid_ll, diffs):
    """control_grid_ll: {control judge: grid log loss}; diffs: {control judge: {point, ci95, n} of E2_s3 minus it}."""
    known = [(j, v) for j, v in control_grid_ll.items() if v is not None]
    if not known:
        return {"verdict": "not evaluable", "reason": "no control judge has a grid log loss"}
    best = min(known, key=lambda jv: jv[1])[0]
    d = diffs[best]
    holds = d["point"] <= TRANSFER_MARGIN and not ci_above(d, TRANSFER_MARGIN)
    return {"verdict": "no transfer loss" if holds else "transfer loss", "best_control_judge": best,
            "best_control_grid_log_loss": control_grid_ll[best], "E2_s3_minus_best": d,
            "control_grid_log_loss": control_grid_ll, "margin": TRANSFER_MARGIN}


def q5(minus_prior, full_minus_none, spearman_full_d=None, prior_grid_log_loss=None):
    a = minus_prior["point"] < 0 and ci_below(minus_prior)
    b = full_minus_none["point"] < 0 and ci_below(full_minus_none)
    return {"a_below_prior": bool(a), "b_full_d_below_none": bool(b), "holds": bool(a and b),
            "E2_s3_minus_prior_grid": minus_prior, "full_d_minus_none": full_minus_none,
            "prior_grid_log_loss": prior_grid_log_loss, "spearman_full_d": spearman_full_d or {}}


def q4(path):
    """Caption drift of the selected checkpoint and its trend, from train_exp2.py's runs/<run>/train_done.json:
        {"stop_reason": ..., "selected": {"row", "checkpoint", "metric", "drift"} or null,
         "history": [{"row", "opt_step", "metric", "caption_nll", "drift", "checkpoint"}, ...], ...}
    (drift = caption NLL minus NLL at row 0, nats/token). None: 'not available'."""
    if path is None:
        return {"status": "not available", "reason": "no --drift_log given (train_exp2.py's runs/<run>/train_done.json)"}
    with open(path) as f:
        obj = json.load(f)
    vals = sorted(((int(h["row"]), None if h.get("drift") is None else float(h["drift"])) for h in obj["history"]),
                  key=lambda rv: rv[0])
    out = {"path": path, "stop_reason": obj.get("stop_reason"), "limit": DRIFT_MAX, "trend": [[r, d] for r, d in vals]}
    sel = obj.get("selected")
    if not sel:
        out.update(status="no selected checkpoint", reason="train_done.json selects none (no validation with drift "
                                                           "<= %.2f)" % DRIFT_MAX)
        return out
    row = int(sel["row"])
    at = [d for r, d in vals if r == row]
    if len(at) != 1 or at[0] is None or abs(at[0] - float(sel["drift"])) > 1e-12:
        raise ValueError("%s: the selected row %d is not exactly one validation with its drift" % (path, row))
    upto = [d for r, d in vals if r <= row and d is not None]
    out.update(status="reported", selected_row=row, drift_selected=at[0], within_limit=at[0] <= DRIFT_MAX,
               max_drift_up_to_selected=max(upto))
    return out


def overall(q1s, q2s, q3s):
    """q1s: {'choice': q1(...), 'noul': q1(...)}; q2s: {type: {set: q2(...)}}; q3s: {type: q3(...)}."""
    st = {t: q1s[t]["status"] for t in ("choice", "noul")}
    q1_any_pass = any(s == "pass" for s in st.values())
    q1_fails_both = not q1_any_pass                   # ERRATA_EXP2 X4: passes for neither ('not evaluable' included)
    q2_worse_cn = [t for t in ("choice", "noul") if any(v["verdict"] == "worse" for v in q2s[t].values())]
    q2_better_types = [t for t in q2s if any(v["verdict"] == "better" for v in q2s[t].values())]
    q3_ok = {t: q3s[t]["verdict"] == "no transfer loss" for t in ("noul", "choice")}
    cond = {"Q1 passes for Choice or Noul": q1_any_pass, "Q2 not worse for Choice and Noul": not q2_worse_cn,
            "Q3 holds on VideoCon and Perception Test Choice": all(q3_ok.values()),
            "Q2 better for at least one type": bool(q2_better_types),
            "Q1 fails both (passes for neither)": q1_fails_both}
    if q1_any_pass and not q2_worse_cn and all(q3_ok.values()):
        verdict = VERDICT_1
    elif q2_better_types and q1_fails_both:
        verdict = VERDICT_2
    else:
        verdict = VERDICT_3
    return {"verdict": verdict, "conditions": cond, "q1_status": st, "q2_better_types": q2_better_types,
            "q2_worse_types": q2_worse_cn, "q3_holds": q3_ok}
