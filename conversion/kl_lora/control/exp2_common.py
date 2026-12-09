"""Experiment 2 definitions shared by the same-split frozen control (control/same_split_control.py) and the
Experiment 2 evaluation (eval/eval_exp2.py): the E2 split and roles (SPEC_EXP2 §1), the step-3 temperature of
SPEC_EXP2 §6 (readout_T = the frozen twin of E2_s3) and the SPEC §8 metric helpers of vcdm_typed. CPU only;
vcdm_typed and vlm2vcdm are imported read-only (no bytecode is written into them).

Split of the 570 NExT-QA val videos, once, across all types:
    u = int(sha256("exp2|val|<video_id>").hexdigest()[:16], 16) / 2^64;   E2-train if u < 0.70, else E2-holdout.
Roles inside E2-holdout:  h = int(sha256("exp2|role|<item_id>").hexdigest()[:16], 16) / 2^64.
    Step-3 rows: Choice, Noul = the Experiment 1 val items on E2-holdout videos; Score = LSVQ val items with h < 0.5
    plus NExT-QA val counts on E2-holdout videos with h < 0.5. The 10 grid views.
Control fit rows (Experiment 1's stored rows): Choice, Noul = the val rows on E2-train videos; Score = LSVQ train +
    NExT-QA train counts + NExT-QA val counts on E2-train videos. Perception Test is never fitted (option C).
Step-3 temperature (readout_T, E2_s3): one T per type by weighted NLL on the step-3 rows, p = softmax(cand_logp / T)
    over each row's candidates (heads_typed.fit_step3 in its choice form): Choice l_i / T on the letter log-probs; Noul
    the two-candidate case, p(Yes) = sigmoid(s / T) with no bias; Score the categorical log-probs z_i / T (not the
    cumulative logits). Row weights = heads_typed.row_weights on the step-3 rows (SPEC §3 view weight x per-dataset
    factor, ERRATA_EXP2 X1). Rows are sorted by key before the fit, so the fitted T does not depend on the order of the
    rows on disk. A fitted 1/T <= 0 makes step 3 the identity, flagged (ERRATA_EXP2 X2 = SPEC_ERRATA E8).
Supervisor's rulings: ERRATA_EXP2.md, checked by sha256 with SPEC_EXP2 and EXPECTATIONS_EXP2 (check_frozen).
"""
import csv
import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True          # never write .pyc files into ../vcdm_typed or ../vlm2vcdm
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LORA = os.path.dirname(HERE)
PROJECT = os.path.dirname(LORA)
PKG = os.path.join(PROJECT, "vcdm_typed")
if PKG not in sys.path:
    sys.path.insert(0, PKG)
import heads_typed as ht  # noqa: E402  (puts ../vlm2vcdm on the path)
import eval_typed as et  # noqa: E402

VAL_CSV = os.environ.get("VLM2VDM_ROOT", ".") + "/06-datasets/vlm2vcdm_train/nextqa_train/annotations/val.csv"
ITEMS_DIR = os.path.join(PKG, "data")
SPANS_TEST = et.SPANS_TEST
EXP1_RUN_NAMES = {"choice": "mass_ch_20261129", "noul": "mass_nu_20261129", "score": "mass_sc_20261129"}
EXP1_RUNS = {t: os.path.join(PKG, "runs", r) for t, r in EXP1_RUN_NAMES.items()}
EXP1_RESULTS = {t: os.path.join(PKG, "results", r, "results_typed.json") for t, r in EXP1_RUN_NAMES.items()}
DIAG_SCORE = os.path.join(PKG, "logs", "diag", "diag_score_baselines.json")
SPLIT_FILE = os.path.join(LORA, "data", "split_exp2.json")
CONTROL_OUT = os.path.join(LORA, "results", "control_same_split")
EVAL_OUT = os.path.join(LORA, "results", "eval_exp2")
ADDENDUM_RESULTS = os.path.join(PROJECT, "exp1_wrapup_20261130", "results", "addendum_results.json")
TYPES = ("choice", "noul", "score")
TRAIN_SHARE, STEP3_H = 0.70, 0.5
N_LEVELS_SCORE = 5
ERRATA = os.path.join(LORA, "ERRATA_EXP2.md")
ERRATA_SHA256 = "07e0b0987d887692ff2dfdcfa7844e141c8f116b2121e815131eacd10636ad61"    # rulings X1-X5, implemented
FROZEN = (("SPEC_EXP2.md", "SPEC_EXP2.sha256"), ("EXPECTATIONS_EXP2_20261130.md", "EXPECTATIONS_EXP2_20261130.sha256"))
READINGS = {
    "rulings": "ERRATA_EXP2.md (supervisor, 2026-11-30, sha256 %s...): X1-X5 implemented" % ERRATA_SHA256[:8],
    "step3_form": "readout_T / E2_s3: p = softmax(cand_logp / T) over the row's candidates, one T per type "
                  "(heads_typed.fit_step3, choice form): Choice l_i/T; Noul sigmoid(s/T), no bias; Score categorical "
                  "z_i/T, not the cumulative logits",
    "step3_weights": "ERRATA_EXP2 X1: heads_typed.row_weights on the step-3 rows (SPEC §3 view weight x per-dataset "
                     "factor giving every dataset the same total weight), as Experiment 1's step 3; the Score "
                     "temperature without the per-dataset factor is a sensitivity line, used in no rule",
    "step3_row_order": "step-3 rows sorted by key before the fit (the fitted T does not depend on the row order on disk)",
    "step3_clip": "ERRATA_EXP2 X2: a fitted 1/T <= 0 makes step 3 the identity (T = 1), flagged 'clipped' with the "
                  "fitted value (Experiment 1's SPEC_ERRATA E8)",
}


def check_frozen(lora=LORA):
    """sha256 of the frozen design files (SPEC_EXP2, EXPECTATIONS_EXP2: against their recorded .sha256 files) and of
    the supervisor's rulings ERRATA_EXP2.md (against the version implemented here, ERRATA_SHA256). Refuses to run on a
    mismatch: a changed errata must be implemented before anything is computed under it."""
    out = {}
    for doc, rec in FROZEN:
        with open(os.path.join(lora, doc), "rb") as f:
            got = hashlib.sha256(f.read()).hexdigest()
        with open(os.path.join(lora, rec)) as f:
            want = f.read().split()[0]
        if got != want:
            raise SystemExit("%s has sha256 %s, recorded %s: refusing to run" % (doc, got, want))
        out[doc] = got
    with open(os.path.join(lora, os.path.basename(ERRATA)), "rb") as f:
        got = hashlib.sha256(f.read()).hexdigest()
    if got != ERRATA_SHA256:
        raise SystemExit("ERRATA_EXP2.md has sha256 %s, the implemented version is %s: implement its rulings and update "
                         "exp2_common.ERRATA_SHA256 before running" % (got, ERRATA_SHA256))
    out["ERRATA_EXP2.md"] = got
    return out


# ---------------------------------------------------------------- split and roles (SPEC_EXP2 §1)

def unit_hash(text):
    """int(sha256(text).hexdigest()[:16], 16) / 2^64, in [0, 1)."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16) / float(2 ** 64)


def video_u(video_id):
    return unit_hash("exp2|val|%s" % video_id)


def video_side(video_id):
    """'train' (E2-train, u < 0.70) or 'holdout' (E2-holdout)."""
    return "train" if video_u(video_id) < TRAIN_SHARE else "holdout"


def role_h(item_id):
    return unit_hash("exp2|role|%s" % item_id)


def nextqa_val_videos(path=VAL_CSV):
    """The NExT-QA val videos (val.csv, column 'video'), sorted."""
    with open(path, newline="") as f:
        return sorted({row["video"] for row in csv.DictReader(f)})


def split_map(videos):
    return {str(v): video_side(v) for v in videos}


def _side_name(value):
    s = str(value).strip().lower()
    if "hold" in s:
        return "holdout"
    if "train" in s:
        return "train"
    raise ValueError("unrecognised side %r" % (value,))


def read_split_file(path=SPLIT_FILE):
    """{video: 'train' | 'holdout'} from the GPU harness's data/split_exp2.json (written by build_items_exp2.py as
    {"counts": ..., "rule": ..., "videos": {video: side}}). Accepted layouts: a {video: side} map under one of the keys
    'split', 'videos', 'video_side', 'sides', 'map'; lists of videos under keys naming the sides (e.g. 'train' /
    'holdout'); or a flat map whose keys are the (all-digit) video ids. Side names: any string containing 'hold'
    (E2-holdout) or 'train' (E2-train). Anything else raises (an unrecognised layout must fail, not pass)."""
    with open(path) as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError("%s: expected a JSON object" % path)
    for key in ("split", "videos", "video_side", "sides", "map"):
        if isinstance(obj.get(key), dict):
            return {str(v): _side_name(s) for v, s in obj[key].items()}
    lists = {k: v for k, v in obj.items() if isinstance(v, list)}
    if lists and all(isinstance(x, (str, int)) for v in lists.values() for x in v):
        out = {}
        for k, vids in lists.items():
            side = _side_name(k)
            for v in vids:
                if str(v) in out:
                    raise ValueError("%s: video %s listed twice" % (path, v))
                out[str(v)] = side
        return out
    flat = {k: v for k, v in obj.items() if str(k).isdigit()}          # NExT-QA video ids are digits
    if flat:
        return {str(v): _side_name(s) for v, s in flat.items()}
    raise ValueError("%s: unrecognised layout (keys %s)" % (path, sorted(obj)[:10]))


# ---------------------------------------------------------------- row selections on Experiment 1 rows

def e2_masks(d):
    """(fit, step3) boolean masks over the rows of ONE type (Experiment 1 rows or E2 rows) under the E2 split."""
    t = d["type"]
    split, ds = np.asarray(d["split"]), np.asarray(d["dataset"])
    side = np.array([video_side(v) for v in np.asarray(d["video_id"]).tolist()])
    h = np.array([role_h(i) for i in np.asarray(d["item_id"]).tolist()])
    nq_val = (ds == "nextqa") & (split == "val")
    if t in ("choice", "noul"):
        fit = nq_val & (side == "train")
        s3 = nq_val & (side == "holdout")
    elif t == "score":
        fit = ((ds == "lsvq") & (split == "train")) | ((ds == "nextqa") & (split == "train")) | (
            nq_val & (side == "train"))
        s3 = ((ds == "lsvq") & (split == "val") & (h < STEP3_H)) | (nq_val & (side == "holdout") & (h < STEP3_H))
    else:
        raise ValueError("unknown type %r" % t)
    return fit, s3


def exp1_masks(d):
    """Experiment 1's own selection (SPEC §7): fit = train rows, step 3 = val rows."""
    split = np.asarray(d["split"])
    return split == "train", split == "val"


def check_selection(d, fit, s3, e2=True):
    """Every fit or step-3 row: a grid view with a finite weight, never a test or transfer row; fit and step 3 are
    disjoint; under the E2 split no Perception Test or VideoCon row and no row of a NExT-QA test video."""
    fit, s3 = np.asarray(fit, dtype=bool), np.asarray(s3, dtype=bool)
    problems = []
    if not fit.any() or not s3.any():
        problems.append("%d fit rows, %d step-3 rows: both are needed" % (fit.sum(), s3.sum()))
    if (fit & s3).any():
        problems.append("%d rows are both fit and step-3 rows" % int((fit & s3).sum()))
    sel = fit | s3
    view, split, ds = np.asarray(d["view"]), np.asarray(d["split"]), np.asarray(d["dataset"])
    if not np.isin(view[sel], ht.GRID_VIEWS).all():
        problems.append("a selected row has a test-only view")
    if not np.isfinite(np.asarray(d["weight"], dtype=np.float64)[sel]).all():
        problems.append("a selected row has weight null")
    if np.isin(split[sel], ("test", "transfer")).any():
        problems.append("a test or transfer row is selected")
    if e2 and np.isin(ds[sel], ("perception_test", "videocon")).any():
        problems.append("a Perception Test or VideoCon row is selected under the E2 split")
    if problems:
        raise ValueError("row selection refused: " + "; ".join(problems))


# ---------------------------------------------------------------- judges on the readout

def cand_valid(d):
    """[n, K] mask of each row's real candidates (cand_logp is -inf padded beyond them)."""
    K = np.asarray(d["cand_logp"]).shape[1]
    return np.arange(K)[None, :] < np.asarray(d["n_cand"])[:, None]


def fit_readout_T(d, w):
    """One temperature by weighted NLL of p = softmax(cand_logp / T) on the rows of d (the step-3 rows), rows sorted
    by key first. Returns heads_typed.fit_step3's dict (T, tau = 1/T, fitted values) with the form and row count.
    A fitted 1/T <= 0 raises SystemExit (no rule in SPEC_EXP2)."""
    order = np.argsort(np.asarray(d["key"]), kind="stable")
    valid = cand_valid(d)[order]
    z = np.where(valid, np.asarray(d["cand_logp"], dtype=np.float64)[order], 0.0)
    sub = {"label": np.asarray(d["label"])[order], "valid": valid,
           "weight": np.asarray(d["weight"], dtype=np.float64)[order]}
    s3 = ht.fit_step3("choice", z, sub, np.asarray(w, dtype=np.float64)[order])
    if s3["clipped"]:                    # ERRATA_EXP2 X2 = SPEC_ERRATA E8: fit_step3 already returns the identity
        s3["note"] = ("fitted 1/T = %.6g <= 0: step 3 is the identity (T = 1), ERRATA_EXP2 X2 / SPEC_ERRATA E8" %
                      s3["tau_fitted"])
    s3["form"] = READINGS["step3_form"]
    s3["n_rows"] = int(len(order))
    s3["datasets"] = {ds: int((np.asarray(d["dataset"]) == ds).sum()) for ds in sorted(set(np.asarray(
        d["dataset"]).tolist()))}
    return s3


SENS_ITEM = "lsvq_ia-batch20__MTPockets05_201701"     # the single LSVQ val item at level 1 (label 0), a step-3 row
SENS_LABEL = "sensitivity (not used in any rule)"


def fit_readout_T_without(d_s3, item_id=SENS_ITEM):
    """Score step-3 sensitivity (supervisor, 2026-11-30; reporting only): the step-3 temperature refitted on the
    step-3 rows WITHOUT the rows of one item (default: the single LSVQ val item at level 1), weights recomputed by
    heads_typed.row_weights on the remaining rows. The primary fit keeps the item, as SPEC_EXP2 says.
    Returns (fit or None when the item is not among the rows, info)."""
    item = np.asarray(d_s3["item_id"])
    drop = item == item_id
    lab, ds = np.asarray(d_s3["label"]), np.asarray(d_s3["dataset"])
    info = {"label": SENS_LABEL, "excluded_item": item_id, "excluded_rows": int(drop.sum()),
            "excluded_item_labels": sorted(set(lab[drop].tolist())), "excluded_item_role_h": role_h(item_id),
            "lsvq_step3_items_at_level_1": sorted(set(item[(ds == "lsvq") & (lab == 0)].tolist()))}
    if not drop.any():
        info["note"] = "the item is not among the step-3 rows: no sensitivity fit"
        return None, info
    sub = ht.subset(d_s3, ~drop)
    s3 = fit_readout_T(sub, ht.row_weights(sub["weight"], sub["dataset"]))
    info.update(T=s3["T"], tau=s3["tau"], tau_fitted=s3["tau_fitted"], n_rows=s3["n_rows"], datasets=s3["datasets"])
    return s3, info


def fit_readout_T_view_weighted(d_s3):
    """ERRATA_EXP2 X1 sensitivity (reporting only): the step-3 temperature with the SPEC §3 view weights alone, without
    the per-dataset factor of heads_typed.row_weights. Returns (fit, info)."""
    w = np.asarray(d_s3["weight"], dtype=np.float64)
    s3 = fit_readout_T(d_s3, w / w.sum())
    return s3, {"label": SENS_LABEL, "weights": "SPEC §3 view weight only, no per-dataset factor (ERRATA_EXP2 X1)",
                "T": s3["T"], "tau": s3["tau"], "tau_fitted": s3["tau_fitted"], "clipped": s3["clipped"],
                "n_rows": s3["n_rows"], "datasets": s3["datasets"]}


def grid_log_loss(p, d, type_):
    """Mean log loss over the grid-view rows (eval_typed.row_scores)."""
    g = np.isin(np.asarray(d["view"]), ht.GRID_VIEWS)
    return float(et.row_scores(p, d["label"], type_)["log_loss"][g].mean())


def readout_T_probs(s3, d):
    """p [n, K] = softmax(cand_logp * tau) over each row's candidates (0 on padded candidates)."""
    valid = cand_valid(d)
    lg = ht.apply_step3("choice", np.where(valid, np.asarray(d["cand_logp"], dtype=np.float64), 0.0), s3)
    return ht.probs("choice", np.where(valid, lg, -np.inf))


def raw_probs(d):
    """Route 1 raw probabilities, computed exactly as heads_typed.predict_type's 'raw' + eval_typed.head_probs."""
    form = d["form"]
    valid = np.asarray(d["valid"], dtype=bool)
    base = np.asarray(d["s"] if form == "ordered" else d["z"], dtype=np.float64)
    return et.head_probs(form, {"raw": np.where(valid, np.where(valid, base, 0.0), -np.inf)})["raw"]


# ---------------------------------------------------------------- SPEC §8 metrics over {judge: p}

def judge_rows(p, d, type_):
    """{judge: (ok, per-row scores)} as eval_typed.evaluate_rows builds them (ok = the judge predicts the row)."""
    out = {}
    for h, ph in p.items():
        ok = np.isfinite(ph).all(axis=1)
        out[h] = (ok, et.row_scores(np.where(ok[:, None], ph, 1.0 / ph.shape[1]), d["label"], type_))
    return out


def set_parts(view, grid_parts=True):
    view = np.asarray(view)
    if grid_parts:
        return et.part_masks(view)
    return [("all", np.ones(len(view), dtype=bool))] + [(v, view == v) for v in sorted(set(view.tolist()))]


def judge_metrics(p, d, type_, use_raw, grid_parts=True):
    """eval_typed.metrics of every judge on every part (eval_typed.part_masks), on the rows where it predicts."""
    parts = set_parts(d["view"], grid_parts)
    raw = d.get("raw_label") if use_raw else None
    y = np.asarray(d["label"])
    met = {}
    for h, ph in p.items():
        ok = np.isfinite(ph).all(axis=1)
        met[h] = {}
        for name, m in parts:
            mm = m & ok
            met[h][name] = et.metrics(ph[mm], y[mm], type_, None if raw is None else raw[mm])
    return met


def paired_boot(rows, pairs, d, n_boot=et.N_BOOT, seed=et.BOOT_SEED, grid_parts=True, scores=("log_loss", "brier")):
    """{'<a>_minus_<b>:<score>': {part: {point, ci95, n}}}: per-row differences on the rows where both judges
    predict, video bootstrap over the set's videos (eval_typed.boot_diff, as evaluate_rows)."""
    parts = set_parts(d["view"], grid_parts)
    out = {}
    for a, b in pairs:
        both = rows[a][0] & rows[b][0]
        for score in scores:
            dlt = rows[a][1][score] - rows[b][1][score]
            out["%s_minus_%s:%s" % (a, b, score)] = et.boot_diff(dlt, d["video_id"], [(n, m & both) for n, m in parts],
                                                                 n_boot, seed)
    return out


def eval_groups(d):
    """[(set name, row mask, per_dataset)] as eval_typed.run_type groups the test and transfer rows."""
    groups = []
    split, ds = np.asarray(d["split"]), np.asarray(d["dataset"])
    for sp in ("test", "transfer"):
        ms = split == sp
        if not ms.any():
            continue
        dsets = sorted(set(ds[ms].tolist()))
        groups += [("%s/%s" % (sp, x), ms & (ds == x), True) for x in dsets]
        if len(dsets) > 1:
            groups.append(("%s/all" % sp, ms, False))
    return groups


def fixed_family_block(p, d, type_, judges, per_ds, n_boot=et.N_BOOT, seed=et.BOOT_SEED):
    """eval_typed.fixed_family of each judge on the rows where it predicts (eval_typed.run_type's call)."""
    out = {}
    for h in judges:
        ok = np.isfinite(p[h]).all(axis=1)
        out[h] = et.fixed_family(p[h][ok], np.asarray(d["label"])[ok], np.asarray(d["view"])[ok],
                                 np.asarray(d["video_id"])[ok], type_,
                                 raw_label=None if not (per_ds and "raw_label" in d) else d["raw_label"][ok],
                                 n_boot=n_boot, seed=seed)
    return out


def reliability(path_stem, p, d, rows, judges, title):
    g = np.isin(np.asarray(d["view"]), ht.GRID_VIEWS)
    where = "the grid views"
    if not g.any():
        g, where = np.ones(len(g), dtype=bool), "all views"
    panels = [(h, rows[h][1]["conf"][g & rows[h][0]], rows[h][1]["correct"][g & rows[h][0]]) for h in judges]
    return et.reliability_figure(path_stem, panels, "%s: reliability on %s" % (title, where))


def rho(win4):
    """Delta confidence / Delta accuracy of a paired_evidence result (None when undefined)."""
    if not win4 or not win4.get("n_pairs"):
        return None
    a, c = win4["d_accuracy"]["point"], win4["d_confidence"]["point"]
    return None if a == 0 else float(c / a)


# ---------------------------------------------------------------- the LSVQ constant train prior (Q5)

def lsvq_train_prior(d):
    """SPEC §3 view-weighted label frequencies of the LSVQ train rows on the grid views (diag_score_baselines'
    label_prior, the addendum's train_prior)."""
    m = (np.asarray(d["split"]) == "train") & (np.asarray(d["dataset"]) == "lsvq") & np.isin(
        np.asarray(d["view"]), ht.GRID_VIEWS)
    vw = np.array([ht.VIEW_WEIGHTS[v] for v in np.asarray(d["view"])[m].tolist()])
    return np.bincount(np.asarray(d["label"])[m], weights=vw, minlength=N_LEVELS_SCORE) / vw.sum()


def prior_probs(prior, n):
    return np.tile(np.asarray(prior, dtype=np.float64), (n, 1))


# ---------------------------------------------------------------- per-row probabilities on disk

ROW_FIELDS = ("key", "item_id", "view", "set", "video_id", "dataset", "split", "label", "n_cand", "positions")


def save_probs(path, rows, probs, extra=None):
    """npz with the row fields (ROW_FIELDS), p__<judge> [n, K] float64 (NaN where a judge has no prediction) and any
    extra arrays; written atomically."""
    arrays = {k: np.asarray(v) for k, v in rows.items()}
    for j, pj in probs.items():
        arrays["p__" + j] = np.asarray(pj, dtype=np.float64)
    arrays.update({k: np.asarray(v) for k, v in (extra or {}).items()})
    keys = arrays["key"]
    if len(set(keys.tolist())) != len(keys):
        raise ValueError("%s: duplicate keys" % path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return path


def load_probs(path):
    """(rows {field: array}, probs {judge: p}, extra {name: array})."""
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    rows = {k: arrays.pop(k) for k in ROW_FIELDS if k in arrays}
    probs = {k[3:]: arrays.pop(k) for k in list(arrays) if k.startswith("p__")}
    return rows, probs, arrays


def row_fields(d, set_names):
    return {"key": np.asarray(d["key"]), "item_id": np.asarray(d["item_id"]), "view": np.asarray(d["view"]),
            "set": np.asarray(set_names), "video_id": np.asarray(d["video_id"]), "dataset": np.asarray(d["dataset"]),
            "split": np.asarray(d["split"]), "label": np.asarray(d["label"]), "n_cand": np.asarray(d["n_cand"]),
            "positions": np.asarray(d["positions"])}


def write_json(path, obj):
    import ladder_v2
    ladder_v2.write_json(path, obj)
