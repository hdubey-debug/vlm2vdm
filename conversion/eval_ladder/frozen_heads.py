"""Frozen Route 2 variants of film15_eval INTERFACE §7 (CPU only, numpy). Nothing here is fitted on benchmark rows.

Every parameter comes from a stored file; the only thing that is not stored, the PCA-64 state maps of head D, is
recomputed from Experiment 1's stored rows with the code that made them (gate_frozen.py), checked against the stored
probability arrays and frozen into a bundle (frozen_params.npz + frozen_params.json). The scorer reads only that bundle.

Variants per type (all on run A rows, except E2_s3 on run B rows):
  raw        Route 1, heads_typed.predict_type 'raw' (Choice: softmax of cand_logp; Noul, Score: the cumulative scores
             s_k, whose level probabilities are the candidate probabilities)
  T_global   Experiment 1 one temperature per type, fitted on train rows (results_typed.json fit.T_global)
  T_view     Experiment 1 temperature per view name (fit.T_view): own temperature at full_d, full_m, full_s and none;
             at v30 'not defined' (heads_typed.view_temperature_logits: not a fitted view and not 16 frames), so NaN
  A_s3       Experiment 1 head A (record r = n_frames/16, covered_share, mean_gap_seconds, is_none) + its step 3
  D_s3       Experiment 1 head D (x = standardised PCA-64 of the layer-28 answer state; PCA and scaling recomputed on the
             TRAIN rows of the type, all views, as eval_typed.attach_states did) + its step 3
  ctrl_D_s3  the same-split control's head D + its step 3 (vcdm_lora/results/control_same_split/results.json); x by
             the control's own PCA, recomputed on its fit rows (exp2_common.e2_masks), as same_split_control did
  Lc_s3      Score only: Step 1's full-train fit (setting S0 of exp1_wrapup_20261130) of head Lc + its step 3, slope
             floor -> step 3 -> monotone rearrangement (ordered_k.predict_k); x by the Experiment 1 Score state map
             (S0 refits it on the same train rows, explained variance identical)
  E2_s3      Experiment 2 LoRA rows (run B): p = softmax(cand_logp * tau) with tau = E2_s3_fit.tau of
             vcdm_lora/results/eval_exp2/eval_train_20261130/results.json (settings.readings.step3_form), i.e.
             exp2_common.readout_T_probs; the rows' own p_e2 is checked against it
Heads that use r or n_frames/16, flagged at v30 (n_frames/16 = 1.875, outside training): A_s3 (every type), D_s3 and
ctrl_D_s3 for Choice (the d_pos(i) (1 - n_frames/16) term). Head O (option-end states) is not a §7 variant, so the
option-end PCA is not recomputed.
"""
import glob
import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True          # never write .pyc files into the read-only packages
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
VCDM = os.path.join(PROJECT, "vcdm_typed")
CONTROL_CODE = os.path.join(PROJECT, "vcdm_lora", "control")
ADDENDUM_CODE = os.path.join(PROJECT, "exp1_wrapup_20261130", "addendum")
for _p in (VCDM, CONTROL_CODE, ADDENDUM_CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import heads_typed as ht  # noqa: E402  (puts ../vlm2vcdm on the path)
import eval_typed as et  # noqa: E402
import exp2_common as cm  # noqa: E402
import ordered_k as ok  # noqa: E402

TYPES = ("noul", "choice", "score")
FORMS = ht.TYPES
EXP1_RUN_NAMES = {"choice": "mass_ch_20261129", "noul": "mass_nu_20261129", "score": "mass_sc_20261129"}
EXP1_RUNS = {t: os.path.join(VCDM, "runs", r) for t, r in EXP1_RUN_NAMES.items()}
EXP1_RESULTS = {t: os.path.join(VCDM, "results", r, "results_typed.json") for t, r in EXP1_RUN_NAMES.items()}
CONTROL_DIR = os.path.join(PROJECT, "vcdm_lora", "results", "control_same_split")
CONTROL_RESULTS = os.path.join(CONTROL_DIR, "results.json")
STEP1_DIR = os.path.join(PROJECT, "exp1_wrapup_20261130", "results")
STEP1_RESULTS = os.path.join(STEP1_DIR, "addendum_results.json")
E2_DIR = os.path.join(PROJECT, "vcdm_lora", "results", "eval_exp2", "eval_train_20261130")
E2_RESULTS = os.path.join(E2_DIR, "results.json")
E2_RUN = os.path.join(PROJECT, "vcdm_lora", "runs", "eval_train_20261130")
SOURCES = dict([("exp1_results_%s" % t, p) for t, p in EXP1_RESULTS.items()] +
               [("control_results", CONTROL_RESULTS), ("step1_results", STEP1_RESULTS), ("e2_results", E2_RESULTS)])

VARIANTS = {"noul": ("raw", "T_global", "T_view", "A_s3", "D_s3", "ctrl_D_s3", "E2_s3"),
            "choice": ("raw", "T_global", "T_view", "A_s3", "D_s3", "ctrl_D_s3", "E2_s3"),
            "score": ("raw", "T_global", "T_view", "A_s3", "D_s3", "ctrl_D_s3", "E2_s3", "Lc_s3")}
USES_RECORD = {"noul": ("A_s3",), "choice": ("A_s3", "D_s3", "ctrl_D_s3"), "score": ("A_s3",)}
MAP_FIELDS = ("pca_mean", "pca_components", "x_mean", "x_sd")
MAP_KINDS = ("exp1", "ctrl")
DESCRIPTION = {
    "raw": "Route 1 readout of the row (cand_logp), heads_typed.predict_type 'raw'",
    "T_global": "Experiment 1 T_global (one temperature per type, train rows; results_typed.json fit.T_global)",
    "T_view": "Experiment 1 T_view (temperature per view name, train rows); v30 not defined (NaN)",
    "A_s3": "Experiment 1 head A (view record r) + step 3 (results_typed.json fit.heads.A)",
    "D_s3": "Experiment 1 head D (PCA-64 of the layer-28 answer state, PCA recomputed on Experiment 1 train rows) + "
            "step 3 (results_typed.json fit.heads.D)",
    "ctrl_D_s3": "same-split control head D (PCA recomputed on the control's fit rows, exp2_common.e2_masks) + step 3 "
                 "(control_same_split/results.json types.<t>.control.fit.heads.D)",
    "Lc_s3": "Step 1 head Lc, full-train fit S0 (addendum_results.json S0.heads_k.Lc) + step 3, monotone "
             "rearrangement; x by the Experiment 1 Score state map",
    "E2_s3": "Experiment 2 LoRA rows: p_e2 = softmax(cand_logp * tau), tau = E2_s3_fit.tau (eval_train_20261130 "
             "results.json), one per type; checked against exp2_common.readout_T_probs",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------- stored parameters

def load_params():
    """{type: {exp1: {form, T_global, T_view, A, D, states}, ctrl: {D, states}, lc: head or None, e2: step 3}} from
    the stored result files, unchanged (head dicts as heads_typed / ordered_k wrote them, step 3 inside)."""
    ctrl = _load(CONTROL_RESULTS)["types"]
    step1 = _load(STEP1_RESULTS)
    e2 = _load(E2_RESULTS)["types"]
    out = {}
    for t in TYPES:
        fit = _load(EXP1_RESULTS[t])["types"][t]["fit"]
        cf = ctrl[t]["control"]["fit"]
        if ctrl[t]["exp1_regression"]["status"] != "PASS":
            raise SystemExit("control results.json: the Experiment 1 regression of %s did not pass" % t)
        out[t] = {"exp1": {"form": FORMS[t], "T_global": fit["T_global"], "T_view": fit["T_view"],
                           "A": fit["heads"]["A"], "D": fit["heads"]["D"], "states": fit["states"],
                           "n_train_rows": fit["n_train_rows"]},
                  "ctrl": {"D": cf["heads"]["D"], "states": cf["states"], "n_train_rows": cf["n_train_rows"]},
                  "lc": None, "e2": e2[t]["E2_s3_fit"]}
        if t == "score":
            s0 = step1["S0"]
            if s0["held_out"] is not None:
                raise SystemExit("addendum S0 is not the full-train setting")
            out[t]["lc"] = s0["heads_k"]["Lc"]
            out[t]["lc_states"] = s0["fit"]["states"]
            out[t]["lc_n_train_rows"] = s0["fit"]["n_train_rows"]
    return out


# ---------------------------------------------------------------- the recomputed state maps

def exp1_rows(type_):
    """(d, h): the stored Experiment 1 rows of one type (all splits and views) exactly as eval_typed.run_type and
    same_split_control.run_type load them (heads_typed.load_run order), d without h."""
    rows_, h, _, cov = ht.load_run(EXP1_RUNS[type_], types=(type_,), with_optend=False, allow_partial=False)
    d = ht.typed_data(rows_)
    return d, h, cov


def state_maps(d, h):
    """{exp1: state map on the train rows, ctrl: state map on the control's fit rows} (heads_typed.fit_state_map =
    ladder_v2.state_map: heads.fit_pca's eigh order and signs, then standardised scores), and the fit masks."""
    train = np.asarray(d["split"]) == "train"
    fit_c, s3_c = cm.e2_masks(d)
    cm.check_selection(d, fit_c, s3_c, e2=True)
    maps = {"exp1": ht.fit_state_map(h[train], ht.N_PCA), "ctrl": ht.fit_state_map(h[fit_c], ht.N_PCA)}
    return maps, {"exp1": train, "ctrl": fit_c}


# ---------------------------------------------------------------- rows

def typed_rows(rows, h=None):
    """heads_typed.typed_data for rows that may show more than 16 frames (v30): typed_data writes positions into a
    16-wide array, so it gets the rows without positions and the positions are put back, -1 padded to the widest row.
    Every other array is typed_data's own (r checked against route2.record_vector of the record, labels checked)."""
    d = ht.typed_data([dict(r, positions=[]) for r in rows], h)
    width = max([16] + [len(r["positions"]) for r in rows])
    pos = np.full((len(rows), width), -1, dtype=np.int16)
    for i, r in enumerate(rows):
        pos[i, :len(r["positions"])] = r["positions"]
    d["positions"] = pos
    return d


def _probs(form, logits):
    """eval_typed.head_probs of one logit array (NaN rows where there is no prediction)."""
    return et.head_probs(form, {"x": logits})["x"]


# ---------------------------------------------------------------- prediction

def predict(type_, params, maps, d, h):
    """({variant: p [n, K]}, info) for rows of ONE type: raw, T_global, T_view, A, A_s3, D, D_s3, ctrl_D, ctrl_D_s3 and
    (Score) Lc, Lc_s3. d: typed_rows / heads_typed.typed_data of the rows; h [n, hidden]: their layer-28 answer states.
    NaN rows: no prediction (T_view at a view it does not define). The labels are removed before any head sees the
    rows, so no prediction can depend on them."""
    form = FORMS[type_]
    pt, mp = params[type_], maps[type_]
    base = {k: v for k, v in d.items() if k not in ("label", "h", "x")}
    d1 = dict(base, x=ht.project_state(h, mp["exp1"]))
    models = {"form": form, "T_global": pt["exp1"]["T_global"], "T_view": pt["exp1"]["T_view"],
              "heads": {"A": pt["exp1"]["A"], "D": pt["exp1"]["D"]}}
    logits, info = ht.predict_type(models, d1)
    p = {k: _probs(form, v) for k, v in logits.items()}
    dc = dict(base, x=ht.project_state(h, mp["ctrl"]))
    head = pt["ctrl"]["D"]
    u, info["ctrl_D"] = ht.head_logits(head, dc)
    p["ctrl_D"] = _probs(form, u)
    p["ctrl_D_s3"] = _probs(form, ht.apply_step3(form, u, head["step3"]))
    if pt.get("lc") is not None:
        lc = pt["lc"]
        p["Lc"], _ = ok.predict_k(lc, d1, None)
        p["Lc_s3"], fi = ok.predict_k(lc, d1, lc["step3"])
        info["Lc_s3"] = {"floored_share": fi["floored_share"], "rearranged_share": fi["rearranged_share"],
                         "min_slope": fi["min_slope"]}
    return p, info


def predict_e2(type_, params, d):
    """E2_s3 recomputed from the rows' cand_logp: softmax(cand_logp * tau) over each row's candidates
    (exp2_common.readout_T_probs with the stored E2_s3_fit). Labels are removed first."""
    base = {k: v for k, v in d.items() if k != "label"}
    return cm.readout_T_probs(params[type_]["e2"], base)


# ---------------------------------------------------------------- the frozen bundle

def save_bundle(npz_path, json_path, params, maps, meta):
    """frozen_params.npz (state maps, float64) + frozen_params.json (stored parameters and metadata); both written
    to a temporary file first. Returns their sha256."""
    arrays = {}
    for t in maps:
        for kind in MAP_KINDS:
            for f in MAP_FIELDS:
                arrays["%s__%s__%s" % (t, kind, f)] = np.asarray(maps[t][kind][f], dtype=np.float64)
    os.makedirs(os.path.dirname(os.path.abspath(npz_path)), exist_ok=True)
    tmp = npz_path[:-4] + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, npz_path)
    tmp = json_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"params": params, "meta": meta}, f, indent=1)
        f.write("\n")
    os.replace(tmp, json_path)
    return {"npz_sha256": sha256_file(npz_path), "json_sha256": sha256_file(json_path)}


def load_bundle(npz_path, json_path):
    """(params, maps, meta) of a frozen bundle written by save_bundle."""
    with open(json_path) as f:
        obj = json.load(f)
    maps = {}
    with np.load(npz_path, allow_pickle=False) as z:
        for key in z.files:
            t, kind, f = key.split("__")
            maps.setdefault(t, {}).setdefault(kind, {})[f] = z[key]
    return obj["params"], maps, obj["meta"]


# ---------------------------------------------------------------- jsonl rows without states (run B, E2 rows)

def read_rows(run_dir, types=None):
    """(rows, info): every line of every <stem>.jsonl directly in run_dir (heads_typed._read_jsonl: a torn last line is
    skipped and counted); a key seen twice raises. No states are read, so a run without h stores is fine."""
    rows, seen, info = [], set(), {"shards": [], "torn_lines": 0}
    for path in sorted(glob.glob(os.path.join(run_dir, "*.jsonl"))):
        lines, torn = ht._read_jsonl(path)
        for ln in lines:
            if ln["key"] in seen:
                raise ValueError("duplicate row %s (%s)" % (ln["key"], os.path.basename(path)))
            seen.add(ln["key"])
        info["shards"].append({"file": os.path.basename(path), "lines": len(lines), "torn": torn})
        info["torn_lines"] += torn
        rows += [ln for ln in lines if types is None or ln["type"] in types]
    return rows, info
