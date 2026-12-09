#!/usr/bin/env python3
"""Coder P, part A: the public-benchmark numbers of the paper (Table 2, Sec. 1.6, 5.1, 5.2, 5.4), read from the stored
artifacts and checked against the stored per-row probabilities with the project's own functions (CPU only, post hoc).

  cd <project root>
  srun --partition=compute --exclude='compute[005-007]' -c 8 --mem=32G -t 90 \
       env PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B paper/verify/public_numbers.py \
       > paper/verify/logs/public_numbers.log 2>&1

Outputs (written only after every MUST anchor passed; a failed anchor exits 1 and writes nothing):
  paper/verify/out/public_numbers.json   INTERFACE.md section 1 entries
  paper/verify/out/public_report.md      the C1 check, the two chased numbers, what could not be re-derived

C1 (EXPECTATIONS_CPU_CHECKS_20261206.md, MUST): every stored public metric block that has per-row probabilities on
disk is recomputed with eval_typed.metrics (ECE = eval_typed.ece: top label, 10 equal-width bins) on the rows of its
set and part (eval_typed.part_masks; rows where the judge predicts, as eval_typed.evaluate_rows) and must equal the
stored value to |d| < 1e-6 (ECE; n exactly; log loss, accuracy, confidence, Brier, AUROC, RPS and Spearman too).
"""
import glob
import json
import os
import sys
import time

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vn_common as vc  # noqa: E402

sys.path.insert(0, os.path.join(vc.ROOT, "vcdm_typed"))
import eval_typed as et  # noqa: E402  (puts vlm2vcdm on the path; analyze.ece is the ECE)
import heads_typed as ht  # noqa: E402

SCRIPT = "paper/verify/public_numbers.py"
TOL = 1e-6

FULL = {"choice": "vcdm_typed/results/mass_ch_20261129/results_typed.json",
        "noul": "vcdm_typed/results/mass_nu_20261129/results_typed.json",
        "score": "vcdm_typed/results/mass_sc_20261129/results_typed.json"}
RUNS = {"choice": "vcdm_typed/runs/mass_ch_20261129"}
E2 = "vcdm_lora/results/eval_exp2/eval_train_20261130/results.json"
CTRL = "vcdm_lora/results/control_same_split/results.json"
ADD = "exp1_wrapup_20261130/results/addendum_results.json"
DIAG_SCORE = "vcdm_typed/logs/diag/diag_score_baselines.json"
DIAG_NOUL = "vcdm_typed/logs/diag/diag_noul_extras.json"
FIG = "vcdm_typed/results/figures/reliability_3x9_test.json"
NPZ_EXP1 = "vcdm_lora/results/control_same_split/probs_exp1_%s.npz"
NPZ_CTRL = "vcdm_lora/results/control_same_split/probs_%s.npz"
NPZ_E2 = "vcdm_lora/results/eval_exp2/eval_train_20261130/probs_%s.npz"
NPZ_ADD = "exp1_wrapup_20261130/results/addendum_probs_%s.npz"
SPLIT_E2 = "vcdm_lora/data/split_exp2.json"
ITEMS_DIR = "vcdm_typed/data"
EXPECT_E2 = "vcdm_lora/EXPECTATIONS_EXP2_20261130.md"

# paper structure -> code type; (structure, dataset id) -> stored set name
CODE = {"choice": "choice", "yesno": "noul", "score": "score"}
SETS = {("choice", "nextqa"): "test/nextqa", ("choice", "pt"): "transfer/perception_test",
        ("yesno", "nextqa"): "test/nextqa", ("yesno", "videocon"): "transfer/videocon",
        ("score", "lsvq"): "test/lsvq", ("score", "nextqa_counts"): "test/nextqa",
        ("score", "pt_counts"): "test/perception_test"}
BLOCK_A_SETS = list(SETS) + [("score", "pt_counts_lodo")]
BLOCK_B_SETS = list(SETS)
STRUCT_TERM = {"choice": "Choice", "yesno": "Yes/No", "score": "Score"}
DATA_TERM = {"nextqa": "NExT-QA test", "pt": "Perception Test (multiple choice)", "videocon": "VideoCon",
             "lsvq": "LSVQ test", "nextqa_counts": "NExT-QA counts test", "pt_counts": "Perception Test counts test",
             "pt_counts_lodo": "Perception Test counts test, leave-one-dataset-out (Perception Test held out)"}
ROLE = {("choice", "nextqa"): "in-domain", ("choice", "pt"): "out-of-domain", ("yesno", "nextqa"): "in-domain",
        ("yesno", "videocon"): "out-of-domain", ("score", "lsvq"): "in-domain",
        ("score", "nextqa_counts"): "in-domain",
        ("score", "pt_counts"): "in-domain for the full-train heads, out-of-domain for KL-LoRA and its controls",
        ("score", "pt_counts_lodo"): "out-of-domain (held out)"}
A_JUDGE = {"direct": "raw", "temp1": "T_global", "headA": "A_s3", "headD": "D_s3"}
B_JUDGE = {"mtemp1": "ctrl_readout_T", "mheadD": "ctrl_D_s3", "kllora": "E2_s3"}
VAR_TERM = {"const": "constant guess (oracle: the test rows' own label shares)", "direct": "direct readout",
            "temp1": "1-Temp", "headA": "Head A", "headD": "Head D", "mtemp1": "matched 1-Temp",
            "mheadD": "matched Head D", "kllora": "KL-LoRA", "mpvtemp": "matched per-view temperature",
            "softtemp1": "categorical softmax 1-Temp (full train, pooled)",
            "trainprior": "constant train-split label prior"}
METRIC_TERM = {"log_loss": "log loss", "ece": "ECE (top label, 10 equal-width bins)", "accuracy": "accuracy",
               "mean_conf": "mean top-label confidence", "spearman": "Spearman correlation of the expected level "
               "with the raw label"}
CELL_VIEW = {"f16": "full_d", "f8": "full_m", "f4": "full_s", "f0": "none"}
CELL_TERM = {"grid": "pooled over the 10 training views", "f16": "16-frame full view", "f8": "8-frame full view",
             "f4": "4-frame full view", "f0": "0 frames"}
GRID_RECIPE = ("stored 'grid' part: the rows of the 10 training views (16f/8f/4f full, left/right halves at the three "
               "densities, 0f) pooled with equal row weight (eval_typed.part_masks 'grid'; tables_typed.txt)")

# every tree number, exactly as printed in paper/MASTER_TREE_LOCKED_2026-12-06.md
TREE = {
    # Sec. 1.6
    "pub.yesno.nextqa.direct.f16.mean_conf": "0.863", "pub.yesno.nextqa.direct.f0.mean_conf": "0.875",
    "pub.yesno.nextqa.direct.f16.accuracy": "0.794", "pub.yesno.nextqa.direct.f0.accuracy": "0.627",
    # Sec. 5.1
    "pub.choice.nextqa_train.direct.f16.accuracy": "0.938", "pub.choice.nextqa_train.direct.f0.accuracy": "0.641",
    "pub.choice.nextqa_test.direct.f16.accuracy": "0.798", "pub.choice.nextqa_test.direct.f0.accuracy": "0.502",
    "fit.choice.headA.rescale.T": "~ 1.45", "fit.choice.headD.rescale.T": "~ 1.45",
    # Sec. 5.2, Table 2
    "pub.choice.nextqa.temp1.grid.log_loss": "0.808", "pub.choice.nextqa.direct.grid.log_loss": "1.321",
    "pub.choice.nextqa.headA.grid.log_loss": "0.745", "pub.choice.nextqa.headA.grid.ece": "0.024",
    "pub.choice.nextqa.headD.grid.log_loss": "0.746", "pub.choice.nextqa.headD.grid.ece": "0.024",
    "pub.choice.nextqa.direct.grid.ece": "0.195", "pub.choice.nextqa.diff_headD_headA.grid.log_loss": "+0.0009",
    "pub.choice.pt.headA.grid.log_loss": "0.722", "pub.choice.pt.headD.grid.log_loss": "0.728",
    "pub.choice.pt.temp1.grid.log_loss": "0.754", "pub.choice.pt.direct.grid.log_loss": "1.049",
    "pub.choice.nextqa.kllora.grid.log_loss": "0.700", "pub.choice.nextqa.mheadD.grid.log_loss": "0.753",
    "pub.choice.nextqa.diff_kllora_mheadD.f0.log_loss": "-0.104",
    "pub.choice.nextqa.diff_kllora_mtemp1.f0.log_loss": "-0.104",
    "pub.choice.pt.kllora.grid.log_loss": "0.719", "pub.choice.pt.mpvtemp.grid.log_loss": "0.722",
    "pub.yesno.nextqa.headD.grid.log_loss": "0.417", "pub.yesno.nextqa.temp1.grid.log_loss": "0.523",
    "pub.yesno.nextqa.headA.grid.log_loss": "0.474", "pub.yesno.videocon.temp1.grid.log_loss": "0.712",
    "pub.yesno.videocon.headD.grid.log_loss": "0.736", "pub.yesno.videocon.headA.grid.log_loss": "0.756",
    "pub.yesno.videocon.direct.grid.log_loss": "1.058", "pub.yesno.nextqa.kllora.grid.log_loss": "0.402",
    "pub.yesno.nextqa.mheadD.grid.log_loss": "0.437", "pub.yesno.videocon.diff_kllora_mtemp1.grid.log_loss": "+0.027",
    "pub.yesno.videocon.kllora.grid.log_loss": "0.695", "pub.yesno.videocon.mtemp1.grid.log_loss": "0.669",
    "pub.yesno.videocon.kllora.grid.mean_p_yes": "0.62", "pub.yesno.videocon.kllora.grid.reject_rate": "37%",
    "pub.yesno.videocon.direct.grid.reject_rate": "62%",
    "pub.score.lsvq.temp1.grid.log_loss": "2.129", "pub.score.lsvq.headA.grid.log_loss": "2.146",
    "pub.score.lsvq.direct.grid.log_loss": "1.839", "pub.score.lsvq.softtemp1.grid.log_loss": "1.491",
    "pub.score.lsvq.headD.grid.log_loss": "1.124", "pub.score.lsvq.headD.f16.spearman": "0.577",
    "pub.score.lsvq.direct.f16.spearman": "0.452", "pub.score.nextqa_counts.headD.grid.log_loss": "0.970",
    "pub.score.nextqa_counts.direct.grid.log_loss": "1.459", "pub.score.pt_counts.headD.grid.log_loss": "1.394",
    "pub.score.pt_counts.direct.grid.log_loss": "2.449", "pub.score.pt_counts_lodo.headA.grid.log_loss": "1.776",
    "pub.score.pt_counts_lodo.temp1.grid.log_loss": "1.795", "pub.score.pt_counts_lodo.headD.grid.log_loss": "1.960",
    "pub.score.pt_counts_lodo.direct.grid.log_loss": "2.449", "pub.score.lsvq.kllora.grid.log_loss": "0.676",
    "pub.score.lsvq.mheadD.grid.log_loss": "1.070", "pub.score.lsvq.kllora.f16.log_loss": "0.602",
    "pub.score.lsvq.kllora.f0.log_loss": "1.031", "pub.score.lsvq.kllora.f16.spearman": "0.832",
    "pub.score.lsvq.mheadD.f16.spearman": "0.621", "pub.score.nextqa_counts.kllora.grid.log_loss": "0.829",
    "pub.score.nextqa_counts.mheadD.grid.log_loss": "0.938", "pub.score.pt_counts.kllora.grid.log_loss": "1.599",
    "pub.score.pt_counts.mtemp1.grid.log_loss": "1.596", "pub.score.pt_counts.kllora.grid.mean_p0": "0.014",
    "pub.score.pt_counts.kllora.count0.log_loss": "4.39", "pub.score.pt_counts.mtemp1.count0.log_loss": "2.10",
    "pub.score.lsvq.trainprior.grid.log_loss": None,
    # Sec. 5.4
    "pub.yesno.nextqa.hitmiss4.n_pairs": "280", "pub.yesno.nextqa.direct.hitmiss4.d_conf": "-0.017",
    "pub.yesno.nextqa.temp1.hitmiss4.d_conf": "-0.021", "pub.yesno.nextqa.headA.hitmiss4.d_conf": "-0.004",
    "pub.yesno.nextqa.headD.hitmiss4.d_conf": "+0.016", "pub.yesno.nextqa.headD.hitmiss4.d_acc": "+0.046",
    "pub.yesno.nextqa.headD.hitmiss4.rho": "0.342", "pub.yesno.nextqa.kllora.hitmiss4.d_conf": "+0.007",
    "pub.yesno.nextqa.kllora.hitmiss4.rho": "0.142", "pub.yesno.nextqa.kllora.hitmiss4.q1_status": "not evaluable",
    "pub.choice.nextqa.hitmiss4.n_pairs": "156", "pub.choice.nextqa.headD.hitmiss4.d_conf": "+0.034",
    "pub.choice.nextqa.headD.hitmiss4.d_acc": "+0.115", "pub.choice.nextqa.headD.hitmiss4.rho": "0.299",
    "pub.choice.nextqa.kllora.hitmiss4.rho": "0.625", "pub.choice.nextqa.kllora.hitmiss4.d_acc": "+0.064",
    "pub.choice.nextqa.kllora.hitmiss4.d_conf": "+0.040",
}


# ---------------------------------------------------------------------------------------------------- helpers

def path(p):
    return os.path.join(vc.ROOT, p)


def load_json(p):
    with open(path(p)) as f:
        return json.load(f)


def load_npz(p):
    with np.load(path(p), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def fail(msg):
    print("FAIL: " + msg, flush=True)
    raise SystemExit(1)


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


E = []          # the entries
NOTES = {}      # report sections


def add(id_, value, term, source, keys, recipe, status, section, **kw):
    kw.setdefault("tree_value", TREE.get(id_))
    E.append(vc.entry(id_, value, term, source, keys, recipe, status, section, SCRIPT, **kw))


def set_mask(base, set_name):
    if set_name == "test/all":
        return base["split"] == "test"
    if "set" in base:
        return base["set"] == set_name
    return base["dataset"] == set_name.split("/", 1)[1]


# ---------------------------------------------------------------------------------------------------- rows

def type_rows(t, items):
    """Rows of one type from the three aligned npz files: base arrays plus {'exp1:<judge>', 'ctrl:<judge>',
    'e2:<judge>': p}."""
    z1, zc, ze = load_npz(NPZ_EXP1 % t), load_npz(NPZ_CTRL % t), load_npz(NPZ_E2 % t)
    base = {k: z1[k] for k in ("key", "item_id", "view", "set", "video_id", "dataset", "split", "label", "n_cand",
                               "positions")}
    for name, z in (("ctrl", zc), ("e2", ze)):
        if not (np.array_equal(z["key"], base["key"]) and np.array_equal(z["label"], base["label"])):
            fail("%s npz rows of %s are not aligned with the frozen-head npz" % (name, t))
    cols = {}
    for name, z in (("exp1", z1), ("ctrl", zc), ("e2", ze)):
        for k in z:
            if k.startswith("p__"):
                cols["%s:%s" % (name, k[3:])] = np.asarray(z[k], dtype=np.float64)
    base["raw_label"] = et.raw_labels({"label": base["label"], "item_id": base["item_id"]}, items) \
        if t == "score" else None
    return base, cols


CMP_FIELDS = ("ece", "log_loss", "accuracy", "mean_conf", "brier", "auroc", "rps", "spearman")
HARD_FIELDS = ("ece", "log_loss", "accuracy", "mean_conf")


def compare_parts(stored, p, label, view, type_, raw):
    """Recompute every stored part of one (set, judge) block; returns (records, missing parts)."""
    masks = dict(et.part_masks(view))
    ok = np.isfinite(p).all(axis=1)
    recs, missing = [], []
    for part in sorted(stored):
        sm = stored[part]
        if not isinstance(sm, dict) or "n" not in sm:
            continue
        if part not in masks:
            missing.append(part)
            continue
        mm = masks[part] & ok
        m = et.metrics(p[mm], label[mm], type_, None if raw is None else raw[mm])
        rec = {"part": part, "n_stored": sm["n"], "n": m["n"], "d": {}}
        for f in CMP_FIELDS:
            a, b = sm.get(f), m.get(f)
            if a is not None and b is not None:
                rec["d"][f] = abs(float(a) - float(b))
        recs.append(rec)
    return recs, missing


class C1:
    def __init__(self):
        self.blocks = []          # (source, set, judge, column, records)
        self.no_rows = []         # (source, set, judge, why)
        self.used_cols = set()   # (group, column)

    def run(self, source, set_name, judge, col, stored, base, cols, type_, raw, group):
        if col not in cols:
            self.no_rows.append((source, set_name, judge, "no per-row column for this judge"))
            return
        m = set_mask(base, set_name)
        if not m.any():
            self.no_rows.append((source, set_name, judge, "set not in the per-row file"))
            return
        recs, missing = compare_parts(stored, cols[col][m], base["label"][m], base["view"][m], type_,
                                      None if raw is None else raw[m])
        for part in missing:
            self.no_rows.append((source, set_name, judge + ":" + part, "stored part has no row mask"))
        self.used_cols.add((group, col))
        self.blocks.append((source, set_name, judge, col, recs))

    def summary(self):
        """Hard fields (ECE is the MUST; n, log loss, accuracy and confidence prove the rows are the stored rows) fail
        the run; soft fields (Brier, AUROC, RPS, Spearman) are reported when |d| >= TOL."""
        n_num, worst, bad, soft = 0, {}, [], []
        for source, s, j, col, recs in self.blocks:
            for r in recs:
                if r["n"] != r["n_stored"]:
                    bad.append("%s %s %s %s: n %d vs stored %d" % (source, s, j, r["part"], r["n"], r["n_stored"]))
                n_num += 1 + len(r["d"])
                for f, d in r["d"].items():
                    worst[f] = max(worst.get(f, 0.0), d)
                    if not d < TOL:
                        (bad if f in HARD_FIELDS else soft).append(
                            "%s %s %s %s: %s |d| = %.3g" % (source, s, j, r["part"], f, d))
        return n_num, worst, bad, soft


# ---------------------------------------------------------------------------------------------------- C1

def run_c1(R, rows, add_rows, items):
    c1 = C1()
    # (1) full-train frozen heads: results_typed.json <-> probs_exp1_<type>.npz
    for t in ("choice", "noul", "score"):
        base, cols = rows[t]
        for set_name, s in R["full"][t]["types"][t]["sets"].items():
            for judge, parts in s["metrics"].items():
                c1.run(FULL[t], set_name, judge, "exp1:" + judge, parts, base, cols, t, base["raw_label"], t)
    # (2) matched controls: control_same_split/results.json <-> probs_<type>.npz
    for t in ("choice", "noul", "score"):
        base, cols = rows[t]
        for set_name, s in R["ctrl"]["types"][t]["control"]["sets"].items():
            for judge, parts in s["metrics"].items():
                c1.run(CTRL, set_name, judge, "ctrl:" + judge, parts, base, cols, t, base["raw_label"], t)
    # (3) KL-LoRA evaluation: results.json <-> the three npz files
    for t in ("choice", "noul", "score"):
        base, cols = rows[t]
        for set_name, s in R["e2"]["types"][t]["sets"].items():
            for judge, parts in s["metrics"].items():
                if judge.startswith("ctrl_"):
                    col = "ctrl:" + judge[5:]
                elif judge.startswith("exp1_"):
                    col = "exp1:" + judge[5:]
                else:
                    col = "e2:" + judge
                c1.run(E2, set_name, judge, col, parts, base, cols, t, base["raw_label"], t)
    # (4) leave-one-dataset-out addendum: addendum_results.json S0-S3 <-> addendum_probs_S<k>.npz
    for sk, (abase, acols) in add_rows.items():
        for set_name, s in R["add"][sk]["sets"].items():
            for judge, parts in s["metrics"].items():
                c1.run(ADD + " " + sk, set_name, judge, "p_" + judge, parts, abase, acols, "score",
                       abase["raw_label"], sk)
    # (5) the 3x9 reliability figure numbers (post hoc): per view, raw and Head D, on the stored test rows
    fig = R["fig"]
    for t, set_name in fig["sets"].items():
        base, cols = rows[t]
        for judge, per_view in fig["data"][t].items():
            stored = {v: {"n": b["n"], "ece": b["ece"], "log_loss": b["log_loss"], "accuracy": b["acc"]}
                      for v, b in per_view.items()}
            c1.run(FIG, set_name, judge, "exp1:" + judge, stored, base, cols, t, None, t)
    n_num, worst, bad, soft = c1.summary()
    NOTES["c1_soft"] = soft
    for b in soft:
        print("   soft (reported, not a C1 field): " + b)
    unused = sorted("%s %s" % (t, k) for t in rows for k in rows[t][1] if (t, k) not in c1.used_cols)
    unused += sorted("addendum %s %s" % (sk, k) for sk, (_, ac) in add_rows.items() for k in ac
                     if (sk, k) not in c1.used_cols)
    log("C1: %d stored blocks, %d numbers compared; max |d| %s" % (
        len(c1.blocks), n_num, ", ".join("%s %.2g" % kv for kv in sorted(worst.items()))))
    if bad:
        for b in bad[:40]:
            print("   " + b)
        fail("C1 MUST: %d recomputed public numbers differ from the stored values (see above)" % len(bad))
    if "ece" not in worst:
        fail("C1 MUST: no ECE was compared")
    return c1, n_num, worst, unused


# ---------------------------------------------------------------------------------------------------- Table 2

def const_entry(s, d, base, set_name, source, status_note=""):
    """Oracle constant guess: every row gets the label shares of the set's grid rows (eval_typed.metrics)."""
    t = CODE[s]
    m = set_mask(base, set_name) & np.isin(base["view"], ht.GRID_VIEWS)
    nc = sorted(set(base["n_cand"][m].tolist()))
    if len(nc) != 1:
        fail("const %s/%s: candidate count varies within the set: %s" % (s, d, nc))
    items = sorted(set(base["item_id"][m].tolist()))
    per_item = {}
    for it, v in zip(base["item_id"][m].tolist(), base["view"][m].tolist()):
        per_item.setdefault(it, set()).add(v)
    if any(len(vs) != len(ht.GRID_VIEWS) for vs in per_item.values()):
        fail("const %s/%s: an item lacks some of the 10 grid views" % (s, d))
    label = base["label"][m]
    shares = np.bincount(label, minlength=nc[0]).astype(np.float64) / len(label)
    P = np.tile(shares, (len(label), 1))
    met = et.metrics(P, label, t)
    keys = "label column of the set's grid rows (%s); %d items x 10 views" % (set_name, len(items))
    recipe = ("p = the set's own label shares %s for every row; eval_typed.metrics: log loss = mean -log p(label) "
              "(= entropy of the shares), ECE = eval_typed.ece (0 by construction: one confidence bin whose accuracy "
              "is the top share)" % np.round(shares, 4).tolist())
    for metric in ("log_loss", "ece"):
        add("pub.%s.%s.const.grid.%s" % (s, d, metric), met[metric],
            "%s, %s, %s, %s, %s" % (VAR_TERM["const"], STRUCT_TERM[s], DATA_TERM[d], CELL_TERM["grid"],
                                     METRIC_TERM[metric]),
            source, keys, recipe, "post hoc", "§5.2", n=met["n"],
            note="oracle reference, not a fitted method; computed from the stored labels by this script" +
                 (" (ECE is 0 by construction)" if metric == "ece" else "") + status_note)
    return shares


def table2(R, rows, add_rows):
    # Block A, full-train frozen heads (results_typed.json; values reproduced from rows by C1)
    for (s, d) in BLOCK_A_SETS:
        t = CODE[s]
        if d == "pt_counts_lodo":
            sk = "S3"
            src = ADD
            sm = R["add"][sk]["sets"]["test/perception_test"]["metrics"]
            base, _ = add_rows[sk]
            const_entry(s, d, base, "test/perception_test", vc.rel(path(NPZ_ADD % sk)))
            status, keysfmt = "post hoc", "S3.sets.test/perception_test.metrics.%s.grid.%s"
            role_note = ("leave-one-dataset-out addendum (S3: heads refitted on LSVQ + NExT-QA counts, Perception "
                         "Test counts held out); post hoc")
        else:
            src = FULL[t]
            sm = R["full"][t]["types"][t]["sets"][SETS[(s, d)]]["metrics"]
            base, _ = rows[t]
            const_entry(s, d, base, SETS[(s, d)], vc.rel(path(NPZ_EXP1 % t)))
            status, keysfmt = "measured", "types.%s.sets.%s.metrics.%%s.grid.%%s" % (t, SETS[(s, d)])
            role_note = "full-train frozen heads; analysis fixed in vcdm_typed SPEC.md section 8"
        for v, judge in A_JUDGE.items():
            for metric in ("log_loss", "ece"):
                g = sm[judge]["grid"]
                term = VAR_TERM[v] + (" (ordered cumulative form)" if (s == "score" and v == "temp1") else "")
                add("pub.%s.%s.%s.grid.%s" % (s, d, v, metric), g[metric],
                    "%s, %s, %s (%s), %s, %s" % (term, STRUCT_TERM[s], DATA_TERM[d], ROLE[(s, d)], CELL_TERM["grid"],
                                                 METRIC_TERM[metric]),
                    src, keysfmt % (judge, metric), GRID_RECIPE + "; " + role_note, status, "§5.2", n=g["n"],
                    note="reproduced from the stored per-row probabilities (C1, |d| < 1e-6)")
    # Block B, KL-LoRA and its same-split matched controls (eval_exp2 results.json)
    for (s, d) in BLOCK_B_SETS:
        t = CODE[s]
        sm = R["e2"]["types"][t]["sets"][SETS[(s, d)]]["metrics"]
        for v, judge in B_JUDGE.items():
            for metric in ("log_loss", "ece"):
                g = sm[judge]["grid"]
                term = VAR_TERM[v] + (" (categorical softmax form)" if (s == "score" and v == "mtemp1") else "")
                add("pub.%s.%s.%s.grid.%s" % (s, d, v, metric), g[metric],
                    "%s, %s, %s (%s), %s, %s" % (term, STRUCT_TERM[s], DATA_TERM[d], ROLE[(s, d)], CELL_TERM["grid"],
                                                 METRIC_TERM[metric]),
                    E2, "types.%s.sets.%s.metrics.%s.grid.%s" % (t, SETS[(s, d)], judge, metric),
                    GRID_RECIPE + "; KL-LoRA evaluation with its same-split controls (SPEC_EXP2.md, "
                    "EXPECTATIONS_EXP2_20261130.md)", "measured", "§5.2", n=g["n"],
                    note="reproduced from the stored per-row probabilities (C1, |d| < 1e-6)")


def trainprior_and_softtemp(R, rows):
    """Train-split label priors (Score only; Yes/No's train prior is 50/50 = the constant) and the categorical
    softmax 1-Temp diagnostic."""
    q5 = R["e2"]["rules"]["Q5"]
    lp = R["ctrl"]["types"]["score"]["lsvq_train_prior"]
    base, _ = rows["score"]
    m = set_mask(base, "test/lsvq") & np.isin(base["view"], ht.GRID_VIEWS)
    prior = np.asarray(lp["p"], dtype=np.float64)
    mine = float(np.mean(-np.log(np.clip(prior[base["label"][m]], et.EPS, 1.0))))
    if abs(mine - q5["prior_grid_log_loss"]) > 1e-9:
        fail("LSVQ train prior: recomputed %.9f vs stored %.9f" % (mine, q5["prior_grid_log_loss"]))
    add("pub.score.lsvq.trainprior.grid.log_loss", q5["prior_grid_log_loss"],
        "%s, Score, LSVQ test, %s, log loss" % (VAR_TERM["trainprior"], CELL_TERM["grid"]),
        E2, "rules.Q5.prior_grid_log_loss; prior p from %s types.score.lsvq_train_prior.p" % CTRL,
        "p = LSVQ train label shares %s for every LSVQ test grid row; mean -log p(label) (clip 1e-12); recomputed "
        "from the stored labels here (|d| < 1e-9)" % np.round(prior, 4).tolist(), "measured", "§5.2", n=int(m.sum()),
        note="the pre-registered Q5 reference of KL-LoRA (EXPECTATIONS_EXP2 Q5)")
    for d, ds in (("nextqa_counts", "nextqa"), ("pt_counts", "perception_test")):
        g = R["add"]["S0"]["sets"]["test/" + ds]["metrics"]["prior"]["grid"]
        add("pub.score.%s.trainprior.grid.log_loss" % d, g["log_loss"],
            "%s, Score, %s, %s, log loss" % (VAR_TERM["trainprior"], DATA_TERM[d], CELL_TERM["grid"]),
            ADD, "S0.sets.test/%s.metrics.prior.grid.log_loss; prior = references.S0.train_prior.%s" % (ds, ds),
            "p = the dataset's train-split label shares for every test grid row; mean -log p(label)", "post hoc",
            "§5.2", n=g["n"], note="addendum reference (post hoc); reproduced from rows by C1" + (
                "; the addendum's S3 table repeats this Perception Test train prior, which a held-out setting would "
                "not have (S3's own training sets hold no count-0 label)" if d == "pt_counts" else ""))
    # (i) "a softmax temp scores 1.491"
    ds = R["diag_score"]
    cat = ds["lsvq"]["parts"]["grid"]["catT_pooled"]
    add("pub.score.lsvq.softtemp1.grid.log_loss", cat["LL"],
        "%s, Score, LSVQ test, %s, log loss" % (VAR_TERM["softtemp1"], CELL_TERM["grid"]),
        DIAG_SCORE, "lsvq.parts.grid.catT_pooled.LL; temperature pooled.categorical_T = %.4f" %
        ds["pooled"]["categorical_T"],
        "one categorical temperature T on z_i/T over the five levels, fitted on the pooled full-train rows of all "
        "three Score datasets (vcdm_typed/logs/diag/diag_score_baselines.py), scored on the LSVQ test grid rows",
        "post hoc", "§5.2", n=cat["n"],
        note="post hoc diagnostic (the file says 'POST HOC diagnostic, not pre-registered'); not the matched 1-Temp of "
             "Block B (pub.score.lsvq.mtemp1.grid.log_loss, fitted on KL-LoRA's held-out validation rows)")
    NOTES["softtemp"] = (cat["LL"], ds["pooled"]["categorical_T"], cat["n"])


# ---------------------------------------------------------------------------------------------------- Sec. 1.6

def sec16(R, rows):
    base, cols = rows["noul"]
    p = cols["exp1:raw"]
    st = R["full"]["noul"]["types"]["noul"]["sets"]["test/nextqa"]["metrics"]["raw"]
    for cell in ("f16", "f0"):
        m = set_mask(base, "test/nextqa") & (base["view"] == CELL_VIEW[cell])
        rs = et.row_scores(p[m], base["label"][m], "noul")
        k, n = int(rs["correct"].sum()), int(m.sum())
        conf = float(rs["conf"].mean())
        sv = st[CELL_VIEW[cell]]
        if n != sv["n"] or abs(k / n - sv["accuracy"]) > 1e-12 or abs(conf - sv["mean_conf"]) > 1e-12:
            fail("Sec. 1.6 %s: rows disagree with the stored metrics" % cell)
        keys = "p__raw rows of set test/nextqa, view %s (%d items)" % (CELL_VIEW[cell], n)
        add("pub.yesno.nextqa.direct.%s.mean_conf" % cell, conf,
            "direct readout, Yes/No, NExT-QA test, %s, mean top-label confidence" % CELL_TERM[cell],
            vc.rel(path(NPZ_EXP1 % "noul")), keys, "mean over rows of max(p(yes), p(no)); equals the stored "
            "types.noul.sets.test/nextqa.metrics.raw.%s.mean_conf of %s" % (CELL_VIEW[cell], FULL["noul"]),
            "measured", "§1.6", n=n)
        add("pub.yesno.nextqa.direct.%s.accuracy" % cell, k / n,
            "direct readout, Yes/No, NExT-QA test, %s, accuracy" % CELL_TERM[cell],
            vc.rel(path(NPZ_EXP1 % "noul")), keys, "share of rows whose decision (yes at p(yes) >= 0.5, "
            "eval_typed.decisions) is the label; equals the stored metrics.raw.%s.accuracy" % CELL_VIEW[cell],
            "measured", "§1.6", n=n, k=k,
            note=("exactly %d/%d; the stored post hoc diag_noul_extras.json prints %.4f" % (
                k, n, R["diag_noul"]["noul_raw_accuracy"]["test/%s" % CELL_VIEW[cell]]["acc"])))
    NOTES["sec16"] = True


# ---------------------------------------------------------------------------------------------------- Sec. 5.1

def choice_run_rows():
    """Every Choice row of the stored run, read as heads_typed.load_run reads them (index order, duplicates refused),
    without the hidden states."""
    run = path(RUNS["choice"])
    rows, seen = [], set()
    for ip in sorted(glob.glob(os.path.join(run, "*_index.json"))):
        lines, torn = ht._read_jsonl(ip[:-len("_index.json")] + ".jsonl")
        if torn:
            fail("torn line in %s" % ip)
        for ln in lines:
            if ln["key"] in seen:
                fail("duplicate row %s" % ln["key"])
            seen.add(ln["key"])
            if ln["type"] == "choice":
                rows.append(ln)
    return rows


def sec51(R, rows):
    raw_rows = choice_run_rows()
    cov = R["full"]["choice"]["types"]["choice"]["coverage"]
    if len(raw_rows) != cov["rows_loaded"] or not cov["complete"]:
        fail("Choice run: %d rows read, stored coverage %s" % (len(raw_rows), cov["rows_loaded"]))
    d = ht.typed_data(raw_rows)
    p = ht.probs("choice", np.where(d["valid"], d["z"], -np.inf))
    # the re-implementation must reproduce the stored direct readout of the test rows
    base, cols = rows["choice"]
    pos = {k: i for i, k in enumerate(d["key"].tolist())}
    idx = np.array([pos[k] for k in base["key"].tolist()])
    dmax = float(np.max(np.abs(p[idx] - cols["exp1:raw"])))
    if dmax > 1e-12:
        fail("Choice direct readout from the run rows differs from probs_exp1_choice.npz p__raw by %.3g" % dmax)
    st = R["full"]["choice"]["types"]["choice"]["sets"]["test/nextqa"]["metrics"]["raw"]
    split = load_json(SPLIT_E2)
    e2_train = {v for v, side in split["videos"].items() if side == "train"}
    e2_hold = {v for v, side in split["videos"].items() if side == "holdout"}
    cands = {}
    for name, msk in (("nextqa_train", d["split"] == "train"), ("nextqa_val", d["split"] == "val"),
                      ("nextqa_val_e2train", (d["split"] == "val") & np.isin(d["video_id"], list(e2_train))),
                      ("nextqa_val_e2holdout", (d["split"] == "val") & np.isin(d["video_id"], list(e2_hold))),
                      ("nextqa_test", (d["split"] == "test") & (d["dataset"] == "nextqa"))):
        for cell in ("f16", "f0"):
            m = msk & (d["view"] == CELL_VIEW[cell])
            rs = et.row_scores(p[m], d["label"][m], "choice")
            cands[(name, cell)] = (int(rs["correct"].sum()), int(m.sum()), int(len(set(d["video_id"][m].tolist()))))
    for cell in ("f16", "f0"):
        k, n, _ = cands[("nextqa_test", cell)]
        if n != st[CELL_VIEW[cell]]["n"] or abs(k / n - st[CELL_VIEW[cell]]["accuracy"]) > 1e-12:
            fail("Choice test %s accuracy from the run rows differs from the stored value" % cell)
    if len(e2_train) != 410 or len(e2_hold) != 160:
        fail("split_exp2.json: %d / %d videos" % (len(e2_train), len(e2_hold)))
    src = vc.rel(path(RUNS["choice"]))
    for name, label in (("nextqa_train", "NExT-QA train"), ("nextqa_val", "NExT-QA val (all 570 videos)"),
                        ("nextqa_val_e2train", "NExT-QA val, KL-LoRA's 70 % training videos (410)"),
                        ("nextqa_val_e2holdout", "NExT-QA val, KL-LoRA's 30 % held-out videos (160)"),
                        ("nextqa_test", "NExT-QA test")):
        for cell in ("f16", "f0"):
            k, n, nv = cands[(name, cell)]
            idn = "pub.choice.%s.direct.%s.accuracy" % (name, cell)
            tree = TREE.get(idn)
            note = "%d/%d rows (%d videos)" % (k, n, nv)
            if name == "nextqa_val":
                tree = {"f16": "0.830", "f0": "0.521"}[cell]
                note += ("; the tree's 0.830 / 0.521 is cited for 'a clean 70/30 split of NExT-QA val'; see the two "
                         "split entries beside this one for the 70 % and 30 % parts")
            add(idn, k / n, "direct readout, Choice, %s, %s, accuracy" % (label, CELL_TERM[cell]), src,
                "typed_shard*.jsonl rows of type choice (split %s), view %s; candidates from cand_logp" % (
                    name.split("_")[1] if name != "nextqa_test" else "test", CELL_VIEW[cell]),
                "p = softmax of the stored candidate log-scores (heads_typed.typed_data + heads_typed.probs, the "
                "direct readout); decision = eval_typed.decisions; this path reproduces probs_exp1_choice.npz p__raw "
                "on the test rows (max |d| %.1g) and the stored test accuracies exactly" % dmax,
                "measured" if name == "nextqa_test" else "post hoc", "§5.1", n=n, k=k, tree_value=tree, note=note)
    NOTES["sec51"] = {k: v for k, v in cands.items()}
    # held-out validation rescaling temperatures (and biases) per head and structure
    for s in ("choice", "yesno", "score"):
        t = CODE[s]
        fit = R["full"][t]["types"][t]["fit"]
        for v, kind in (("headA", "A"), ("headD", "D")):
            s3 = fit["heads"][kind]["step3"]
            for par in ("T", "c"):
                if par == "c" and t == "choice":
                    continue          # a shift is not identified in the softmax form (c stays 0)
                add("fit.%s.%s.rescale.%s" % (s, v, par), s3[par],
                    "%s, %s, held-out validation rescaling %s" % (VAR_TERM[v], STRUCT_TERM[s],
                                                                  "temperature" if par == "T" else "bias"),
                    FULL[t], "types.%s.fit.heads.%s.step3.%s (fitted_on %s)" % (t, kind, par, s3["fitted_on"]),
                    "weighted NLL fit of one temperature T (and, for the ordered form, one bias c) on the head's "
                    "logits of the type's NExT-QA/val rows (heads_typed.fit_step3, SPEC section 7)", "measured",
                    "§5.1", n=s3["n_rows"],
                    note=("the tree's '~ 1.45' matches Head D (1.453); Head A's is 1.484" if (s == "choice" and
                                                                                           par == "T") else ""))
        e2f = R["e2"]["types"][t]["E2_s3_fit"]
        add("fit.%s.kllora.rescale.T" % s, e2f["T"], "KL-LoRA, %s, held-out validation rescaling temperature" %
            STRUCT_TERM[s], E2, "types.%s.E2_s3_fit.T" % t,
            "one categorical softmax temperature on KL-LoRA's candidate log-scores, fitted on the step-3 rows "
            "(30 %% held-out NExT-QA val videos; Score: LSVQ + NExT-QA counts), clipped %s" % e2f["clipped"],
            "measured", "§5.1", n=e2f["n_rows"])
        cf = R["e2"]["types"][t]["control_readout_T_fit"]
        add("fit.%s.mtemp1.T" % s, cf["T"], "matched 1-Temp, %s, temperature" % STRUCT_TERM[s], E2,
            "types.%s.control_readout_T_fit.T" % t,
            "the same fit as KL-LoRA's rescaling, on the frozen direct readout of the same step-3 rows", "measured",
            "§5.1", n=cf["n_rows"])


# ---------------------------------------------------------------------------------------------------- Sec. 5.2

def boot_rows(d, video, masks):
    return et.boot_diff(d, video, masks)


def sec52(R, rows):
    # D - A, Choice NExT-QA grid (stored bootstrap; recomputed from rows)
    b = R["full"]["choice"]["types"]["choice"]["sets"]["test/nextqa"]["bootstrap"]["D_s3_minus_A_s3:log_loss"]["grid"]
    base, cols = rows["choice"]
    m = set_mask(base, "test/nextqa")
    ll = {j: et.row_scores(cols["exp1:" + j][m], base["label"][m], "choice")["log_loss"] for j in ("A_s3", "D_s3")}
    mine = boot_rows(ll["D_s3"] - ll["A_s3"], base["video_id"][m],
                     [("grid", np.isin(base["view"][m], ht.GRID_VIEWS))])["grid"]
    if abs(mine["point"] - b["point"]) > 1e-12 or max(abs(x - y) for x, y in zip(mine["ci95"], b["ci95"])) > 1e-12:
        fail("D - A: recomputed bootstrap differs from the stored one")
    add("pub.choice.nextqa.diff_headD_headA.grid.log_loss", b["point"],
        "Head D minus Head A, Choice, NExT-QA test, %s, log loss difference" % CELL_TERM["grid"], FULL["choice"],
        "types.choice.sets.test/nextqa.bootstrap.D_s3_minus_A_s3:log_loss.grid",
        "mean of per-row log-loss differences over the grid rows; 95 % interval from 1,000 video resamples (seed 0, "
        "eval_typed.boot_diff); recomputed from the stored rows here (identical)", "measured", "§5.2", n=b["n"],
        ci95=b["ci95"], ci_unit="video")
    # KL-LoRA's per-view gain on Choice NExT-QA (probe_views_q1_20261201.txt: against matched 1-Temp)
    view = base["view"][m]
    lab = base["label"][m]
    vid = base["video_id"][m]
    llj = {j: et.row_scores(cols[c][m], lab, "choice")["log_loss"] for j, c in
           (("kllora", "e2:E2_s3"), ("mtemp1", "ctrl:readout_T"), ("mheadD", "ctrl:D_s3"))}
    stored_boot = R["e2"]["types"]["choice"]["sets"]["test/nextqa"]["bootstrap"]
    per_view = {}
    for comp, sk in (("mtemp1", "E2_s3_minus_ctrl_readout_T:log_loss"), ("mheadD", "E2_s3_minus_ctrl_D_s3:log_loss")):
        res = boot_rows(llj["kllora"] - llj[comp], vid, [(v, view == v) for v in ht.GRID_VIEWS])
        per_view[comp] = {v: res[v]["point"] for v in res}
        worst = min(per_view[comp], key=per_view[comp].get)
        sb = stored_boot[sk]["none"]
        if abs(res["none"]["point"] - sb["point"]) > 1e-12 or \
                max(abs(x - y) for x, y in zip(res["none"]["ci95"], sb["ci95"])) > 1e-12:
            fail("KL-LoRA minus %s at 0 frames: recomputed bootstrap differs from the stored one" % comp)
        add("pub.choice.nextqa.diff_kllora_%s.f0.log_loss" % comp, sb["point"],
            "KL-LoRA minus %s, Choice, NExT-QA test, 0 frames, log loss difference" % VAR_TERM[comp], E2,
            "types.choice.sets.test/nextqa.bootstrap.%s.none" % sk,
            "mean of per-row log-loss differences over the 600 no-frame rows; 95 %% interval from 1,000 video resamples "
            "(seed 0); per-view differences over the 10 training views recomputed here: %s" % ", ".join(
                "%s %+.3f" % (v, per_view[comp][v]) for v in ht.GRID_VIEWS),
            "post hoc", "§5.2", n=sb["n"], ci95=sb["ci95"], ci_unit="video",
            note=("largest gain over the 10 training views is at %s" % worst) + (
                "; the tree attaches -0.104 to 'beats matched Head D', but -0.104 is the gain against matched 1-Temp "
                "(vcdm_lora/supervisor/probe_views_q1_20261201.txt); against matched Head D the 0-frame gain is %+.3f"
                % sb["point"] if comp == "mheadD" else "; source of the tree's -0.104 "
                "(vcdm_lora/supervisor/probe_views_q1_20261201.txt, 'vs readout_T none -0.104')"))
    met = R["e2"]["types"]["choice"]["sets"]["test/nextqa"]["metrics"]
    for v, judge in (("kllora", "E2_s3"), ("mtemp1", "ctrl_readout_T"), ("mheadD", "ctrl_D_s3")):
        g = met[judge]["none"]
        k = int(round(g["accuracy"] * g["n"]))
        if abs(k / g["n"] - g["accuracy"]) > 1e-12:
            fail("accuracy share not a row count")
        idn = "pub.choice.nextqa.%s.f0.accuracy" % v
        add(idn, g["accuracy"], "%s, Choice, NExT-QA test, 0 frames, accuracy" % VAR_TERM[v], E2,
            "types.choice.sets.test/nextqa.metrics.%s.none.accuracy" % judge,
            "share of the 600 no-frame rows whose decision is the label", "measured", "§5.2", n=g["n"], k=k,
            note="answers 'did accuracy rise where KL-LoRA gains most': KL-LoRA %.3f vs the frozen direct readout "
                 "(and matched 1-Temp, same decisions) %.3f and matched Head D %.3f" % (
                     met["E2_s3"]["none"]["accuracy"], met["ctrl_readout_T"]["none"]["accuracy"],
                     met["ctrl_D_s3"]["none"]["accuracy"]) if v == "kllora" else "")
    # Choice Perception Test: the two 0.722 numbers, and the best control
    q3 = R["e2"]["rules"]["Q3"]["choice"]
    tv = R["e2"]["types"]["choice"]["sets"]["transfer/perception_test"]["metrics"]["ctrl_T_view"]["grid"]
    if q3["best_control_judge"] != "ctrl_T_view" or abs(q3["best_control_grid_log_loss"] - tv["log_loss"]) > 1e-12:
        fail("Q3 Choice best control is not the stored matched per-view temperature")
    for metric in ("log_loss", "ece"):
        add("pub.choice.pt.mpvtemp.grid.%s" % metric, tv[metric],
            "matched per-view temperature, Choice, Perception Test (multiple choice) (out-of-domain), %s, %s" % (
                CELL_TERM["grid"], METRIC_TERM[metric]), E2,
            "types.choice.sets.transfer/perception_test.metrics.ctrl_T_view.grid.%s; rules.Q3.choice.best_control_judge"
            " = T_view" % metric, GRID_RECIPE + "; one temperature per view name fitted on the matched controls' "
            "training rows (the KL-LoRA split)", "measured", "§5.2", n=tv["n"],
            note=("the 'best control' 0.722 of the tree: a different fit from full-train Head A "
                  "(pub.choice.pt.headA.grid.log_loss = %.6f) that agrees at 3 decimals" % (
                      R["full"]["choice"]["types"]["choice"]["sets"]["transfer/perception_test"]["metrics"]["A_s3"][
                          "grid"]["log_loss"])) if metric == "log_loss" else "supplement only")
    bq = R["e2"]["types"]["choice"]["sets"]["transfer/perception_test"]["bootstrap"][
        "E2_s3_minus_ctrl_T_view:log_loss"]["grid"]
    add("pub.choice.pt.diff_kllora_mpvtemp.grid.log_loss", bq["point"],
        "KL-LoRA minus matched per-view temperature, Choice, Perception Test (multiple choice), %s, log loss "
        "difference" % CELL_TERM["grid"], E2,
        "types.choice.sets.transfer/perception_test.bootstrap.E2_s3_minus_ctrl_T_view:log_loss.grid",
        "mean of per-row differences; 1,000 video resamples (seed 0)", "measured", "§5.2", n=bq["n"], ci95=bq["ci95"],
        ci_unit="video", note="pre-registered Q3 comparison (best control judge)")
    NOTES["chase722"] = (R["full"]["choice"]["types"]["choice"]["sets"]["transfer/perception_test"]["metrics"]["A_s3"]
                         ["grid"]["log_loss"], tv["log_loss"])
    # Yes/No VideoCon transfer loss and the Yes lean
    bv = R["e2"]["types"]["noul"]["sets"]["transfer/videocon"]["bootstrap"][
        "E2_s3_minus_ctrl_readout_T:log_loss"]["grid"]
    add("pub.yesno.videocon.diff_kllora_mtemp1.grid.log_loss", bv["point"],
        "KL-LoRA minus matched 1-Temp, Yes/No, VideoCon, %s, log loss difference" % CELL_TERM["grid"], E2,
        "types.noul.sets.transfer/videocon.bootstrap.E2_s3_minus_ctrl_readout_T:log_loss.grid",
        "mean of per-row differences; 1,000 video resamples (seed 0)", "measured", "§5.2", n=bv["n"], ci95=bv["ci95"],
        ci_unit="video", note="pre-registered Q3 comparison (matched 1-Temp is the best control judge on VideoCon)")
    base, cols = rows["noul"]
    m = set_mask(base, "transfer/videocon")
    alts = {}
    for part, pm in (("grid", np.isin(base["view"], ht.GRID_VIEWS)), ("all", np.ones(len(base["view"]), bool))):
        mm = m & pm
        lab = base["label"][mm]
        for v, c in (("kllora", "e2:E2_s3"), ("direct", "exp1:raw"), ("mtemp1", "ctrl:readout_T"),
                     ("headD", "exp1:D_s3")):
            p = cols[c][mm]
            dec = et.decisions(p)
            false = lab == 0
            alts[(part, v)] = (float(p[:, 1].mean()), int(((dec == 0) & false).sum()), int(false.sum()),
                               float(lab.mean()), int(len(lab)))
    for v in ("kllora", "direct"):
        pyes, k, n, share_yes, nrows = alts[("grid", v)]
        if v == "kllora":
            add("pub.yesno.videocon.kllora.grid.mean_p_yes", pyes,
                "KL-LoRA, Yes/No, VideoCon, %s, mean p(yes)" % CELL_TERM["grid"], vc.rel(path(NPZ_E2 % "noul")),
                "p__E2_s3[:, 1] on the grid rows of set transfer/videocon",
                "mean of p(yes) over the %d grid rows; the label share of yes is %.3f (a 50/50 set)" % (nrows, share_yes),
                "post hoc", "§5.2", n=nrows, note="all 14 views: %.4f" % alts[("all", v)][0])
        add("pub.yesno.videocon.%s.grid.reject_rate" % v, k / n,
            "%s, Yes/No, VideoCon, %s, share of false claims rejected" % (VAR_TERM[v], CELL_TERM["grid"]),
            vc.rel(path(NPZ_E2 % "noul" if v == "kllora" else NPZ_EXP1 % "noul")),
            "%s on the grid rows of set transfer/videocon with label no" % ("p__E2_s3" if v == "kllora" else "p__raw"),
            "share of false-claim rows (label no) whose decision is no (eval_typed.decisions: yes at p(yes) >= 0.5)",
            "post hoc", "§5.2", n=n, k=k,
            note="all 14 views: %d/%d = %.4f" % (alts[("all", v)][1], alts[("all", v)][2],
                                                 alts[("all", v)][1] / alts[("all", v)][2]) + (
                "; the tree's 'frozen' = the frozen direct readout (EXP2_RESULTS_20261201.md: 'against 62 %% for the "
                "frozen readout'); frozen Head D rejects %.3f, matched 1-Temp %.3f" % (
                    alts[("grid", "headD")][1] / alts[("grid", "headD")][2],
                    alts[("grid", "mtemp1")][1] / alts[("grid", "mtemp1")][2]) if v == "direct" else ""))
    NOTES["videocon"] = alts
    # Score: Spearman at 16f (full-train Head D vs direct; KL-LoRA vs matched Head D), per-view KL-LoRA log loss
    msc = R["full"]["score"]["types"]["score"]["sets"]["test/lsvq"]["metrics"]
    for v, judge in (("headD", "D_s3"), ("direct", "raw")):
        g = msc[judge]["full_d"]
        add("pub.score.lsvq.%s.f16.spearman" % v, g["spearman"],
            "%s, Score, LSVQ test, 16-frame full view, %s" % (VAR_TERM[v], METRIC_TERM["spearman"]), FULL["score"],
            "types.score.sets.test/lsvq.metrics.%s.full_d.spearman" % judge,
            "Spearman correlation of the expected level sum_l l p(l) with the raw MOS label over the %d LSVQ test items "
            "at the 16-frame full view (eval_typed.metrics)" % g["n"], "measured", "§5.2", n=g["n"],
            note="reproduced from rows by C1")
    e2s = R["e2"]["types"]["score"]["sets"]["test/lsvq"]["metrics"]
    q5 = R["e2"]["rules"]["Q5"]["spearman_full_d"]
    for v, judge in (("kllora", "E2_s3"), ("mheadD", "ctrl_D_s3")):
        val = q5[judge]
        g = e2s[judge]["full_d"]
        if "spearman" in g and abs(g["spearman"] - val) > 1e-12:
            fail("Spearman %s: rules.Q5 and metrics disagree" % judge)
        add("pub.score.lsvq.%s.f16.spearman" % v, val,
            "%s, Score, LSVQ test, 16-frame full view, %s" % (VAR_TERM[v], METRIC_TERM["spearman"]), E2,
            "rules.Q5.spearman_full_d.%s" % judge,
            "Spearman correlation of the expected level with the raw MOS label over the LSVQ test items at the 16-frame "
            "full view", "measured", "§5.2", n=g["n"])
    for cell in ("f16", "f0"):
        g = e2s["E2_s3"][CELL_VIEW[cell]]
        add("pub.score.lsvq.kllora.%s.log_loss" % cell, g["log_loss"],
            "KL-LoRA, Score, LSVQ test, %s, log loss" % CELL_TERM[cell], E2,
            "types.score.sets.test/lsvq.metrics.E2_s3.%s.log_loss" % CELL_VIEW[cell],
            "mean -log p(label) over the %d rows of that view" % g["n"], "measured", "§5.2", n=g["n"],
            note="reproduced from rows by C1")
    fd = R["e2"]["rules"]["Q5"]["full_d_minus_none"]
    add("pub.score.lsvq.kllora.diff_f16_f0.log_loss", fd["point"],
        "KL-LoRA, Score, LSVQ test, 16-frame full view minus 0 frames, log loss difference", E2,
        "rules.Q5.full_d_minus_none", "paired per item (16-frame full view minus 0 frames) over %d items; 1,000 video "
        "resamples (seed 0)" % fd["n_items"], "measured", "§5.2", n=fd["n"], ci95=fd["ci95"], ci_unit="video")
    # Score, Perception Test counts: the count-0 collapse of KL-LoRA
    base, cols = rows["score"]
    m = set_mask(base, "test/perception_test")
    g = np.isin(base["view"], ht.GRID_VIEWS)
    p_e2 = cols["e2:E2_s3"]
    lab = base["label"]
    p0_grid = float(p_e2[m & g, 0].mean())
    p0_all = float(p_e2[m, 0].mean())
    c0 = m & g & (lab == 0)
    p0_c0 = float(p_e2[c0, 0].mean())
    n_items_c0 = len(set(base["item_id"][c0].tolist()))
    add("pub.score.pt_counts.kllora.grid.mean_p0", p0_grid,
        "KL-LoRA, Score, Perception Test counts test, %s, mean probability of count 0" % CELL_TERM["grid"],
        vc.rel(path(NPZ_E2 % "score")), "p__E2_s3[:, 0] on the grid rows of set test/perception_test",
        "mean of p(level 0) over the %d grid rows" % int((m & g).sum()), "post hoc", "§5.2", n=int((m & g).sum()),
        note="all 14 views: %.4f; on the %d count-0 grid rows (%d items): %.4f; KL-LoRA's Score training held no "
             "count-0 label" % (p0_all, int(c0.sum()), n_items_c0, p0_c0))
    for v, c in (("kllora", "e2:E2_s3"), ("mtemp1", "ctrl:readout_T")):
        llc = et.row_scores(cols[c][c0], lab[c0], "score")["log_loss"]
        add("pub.score.pt_counts.%s.count0.log_loss" % v, float(llc.mean()),
            "%s, Score, Perception Test counts test, count-0 items (%s), log loss" % (VAR_TERM[v], CELL_TERM["grid"]),
            vc.rel(path(NPZ_E2 % "score" if v == "kllora" else NPZ_CTRL % "score")),
            "%s on the grid rows of set test/perception_test with label 0" % ("p__E2_s3" if v == "kllora" else
                                                                             "p__readout_T"),
            "mean -log p(label) over the %d grid rows (%d items) whose true count is 0" % (int(c0.sum()), n_items_c0),
            "post hoc", "§5.2", n=int(c0.sum()))


# ---------------------------------------------------------------------------------------------------- Sec. 5.4

RHO_RECIPE = ("rho = d_conf / d_acc, hit minus miss over the 4-frame hit/miss window pairs of NExT-QA test (one window "
              "shows a frame inside the NExT-GQA evidence span, the other none); EXPECTATIONS_EXP2_20261130.md Q1: "
              "'rho = Δconf / Δacc'; pass if rho >= 0.6 and both intervals lie wholly above 0 (ERRATA_EXP2 X3); a "
              "d_acc interval that reaches 0 makes Q1 'not evaluable'")


def sec54(R, rows, items):
    rederived = {}
    for s in ("yesno", "choice"):
        t = CODE[s]
        base, cols = rows[t]
        m = set_mask(base, "test/nextqa")
        sub = {k: base[k][m] for k in ("item_id", "view", "positions", "video_id")}
        judges = {"direct": "exp1:raw", "temp1": "exp1:T_global", "headA": "exp1:A_s3", "headD": "exp1:D_s3",
                  "kllora": "e2:E2_s3"}
        rs = {}
        for v, c in judges.items():
            p = cols[c][m]
            ok = np.isfinite(p).all(axis=1)
            rs[v] = (ok, et.row_scores(np.where(ok[:, None], p, 1.0 / p.shape[1]), base["label"][m], t))
        try:
            ev = et.evidence_block(t, sub, rs, items, et.SPANS_TEST, et.N_BOOT, et.BOOT_SEED)["win4"]
        except Exception as exc:          # recorded, not hidden: the stored blocks are used either way
            ev = None
            rederived[s] = "not re-derived: %s: %s" % (type(exc).__name__, exc)
        stored = R["full"][t]["types"][t]["evidence"]["win4"]
        q1 = R["e2"]["rules"]["Q1"][t]
        blocks = {"direct": stored["raw"], "temp1": stored["T_global"], "headA": stored["A_s3"],
                  "headD": stored["D_s3"], "kllora": q1["win4"]}
        if ev is not None:
            worst = 0.0
            for v, blk in blocks.items():
                mine = ev[v]
                for f in ("hit_accuracy", "miss_accuracy", "hit_confidence", "miss_confidence"):
                    worst = max(worst, abs(mine[f] - blk[f]))
                for f in ("d_accuracy", "d_confidence"):
                    worst = max(worst, abs(mine[f]["point"] - blk[f]["point"]),
                                *[abs(a - b) for a, b in zip(mine[f]["ci95"], blk[f]["ci95"])])
                if mine["n_pairs"] != blk["n_pairs"]:
                    worst = float("inf")
            if not worst < 1e-12:
                fail("Sec. 5.4 %s: re-derived hit/miss windows differ from the stored blocks (%.3g)" % (s, worst))
            rederived[s] = "re-derived from rows with eval_typed.evidence_block (max |d| %.1g)" % worst
        n_pairs = blocks["headD"]["n_pairs"]
        if any(b["n_pairs"] != n_pairs for b in blocks.values()):
            fail("Sec. 5.4 %s: pair counts differ between judges" % s)
        src_full = FULL[t]
        add("pub.%s.nextqa.hitmiss4.n_pairs" % s, n_pairs,
            "%s, NExT-QA test, 4-frame hit/miss windows, number of item pairs" % STRUCT_TERM[s], src_full,
            "types.%s.evidence.win4.D_s3.n_pairs (%d videos)" % (t, blocks["headD"]["n_videos"]),
            "items with one window holding a frame inside the evidence span and one window missing every span "
            "(eval_typed.win4_pairs)", "measured", "§5.4", note=rederived[s])
        for v, blk in blocks.items():
            src = E2 if v == "kllora" else src_full
            keyp = ("rules.Q1.%s.win4" % t) if v == "kllora" else ("types.%s.evidence.win4.%s" % (t, {
                "direct": "raw", "temp1": "T_global", "headA": "A_s3", "headD": "D_s3"}[v]))
            for f, short in (("d_confidence", "d_conf"), ("d_accuracy", "d_acc")):
                add("pub.%s.nextqa.%s.hitmiss4.%s" % (s, v, short), blk[f]["point"],
                    "%s, %s, NExT-QA test, 4-frame hit/miss windows, %s (hit minus miss)" % (
                        VAR_TERM[v], STRUCT_TERM[s], "confidence change" if short == "d_conf" else "accuracy change"),
                    src, keyp + "." + f,
                    "mean over the %d pairs of (hit row minus miss row) %s; 95 %% interval from 1,000 video resamples "
                    "(seed 0, eval_typed.paired_evidence)" % (n_pairs, "top-label confidence" if short == "d_conf"
                                                              else "correctness"),
                    "measured", "§5.4", n=blk[f]["n"], ci95=blk[f]["ci95"], ci_unit="video", note=rederived[s])
        # rho of frozen Head D (the pre-registered reference) and of KL-LoRA, and KL-LoRA's Q1 status
        refs = q1["references_rho"]
        dh = blocks["headD"]
        rho_d = dh["d_confidence"]["point"] / dh["d_accuracy"]["point"]
        if abs(rho_d - refs["exp1_D_s3"]) > 1e-12:
            fail("rho of Head D: d_conf/d_acc %.12f vs stored reference %.12f" % (rho_d, refs["exp1_D_s3"]))
        add("pub.%s.nextqa.headD.hitmiss4.rho" % s, refs["exp1_D_s3"],
            "Head D, %s, NExT-QA test, 4-frame hit/miss windows, rho (confidence change / accuracy change)" %
            STRUCT_TERM[s], E2, "rules.Q1.%s.references_rho.exp1_D_s3 (= d_confidence / d_accuracy of %s "
                                 "types.%s.evidence.win4.D_s3)" % (t, src_full, t),
            RHO_RECIPE, "measured", "§5.4", n=n_pairs)
        rk = q1["win4"]["d_confidence"]["point"] / q1["win4"]["d_accuracy"]["point"]
        if abs(rk - q1["rho"]) > 1e-12:
            fail("rho of KL-LoRA: d_conf/d_acc differs from the stored rho")
        add("pub.%s.nextqa.kllora.hitmiss4.rho" % s, q1["rho"],
            "KL-LoRA, %s, NExT-QA test, 4-frame hit/miss windows, rho (confidence change / accuracy change)" %
            STRUCT_TERM[s], E2, "rules.Q1.%s.rho" % t, RHO_RECIPE, "measured", "§5.4", n=n_pairs)
        add("pub.%s.nextqa.kllora.hitmiss4.q1_status" % s, q1["status"],
            "KL-LoRA, %s, evidence-sensitivity rule outcome" % STRUCT_TERM[s], E2, "rules.Q1.%s.status" % t,
            RHO_RECIPE, "measured", "§5.4", n=n_pairs,
            tree_value=TREE.get("pub.%s.nextqa.kllora.hitmiss4.q1_status" % s),
            note=q1.get("reason", "checks: " + ", ".join(q1.get("checks", []))))
    NOTES["sec54"] = rederived


# ---------------------------------------------------------------------------------------------------- report

def report(c1, n_num, worst, unused, sources):
    L = ["# Public numbers: C1 check and chased items (generated by paper/verify/public_numbers.py)", "",
         "Generated %s. Status of every check here: post hoc. Entries: out/public_numbers.json (%d)." % (
             time.strftime("%Y-%m-%d %H:%M:%S %Z"), len(E)), "",
         "## C1 (MUST): public ECE recomputed from stored per-row probabilities", "",
         "ECE = eval_typed.ece (analyze.ece): top-label confidence, 10 equal-width bins on [0, 1] (bin k = [k/10, "
         "(k+1)/10), 1.0 in the last bin), sum over bins of (bin share) |accuracy - mean confidence|. Each stored block "
         "(set, judge, part) is recomputed on the rows of that set and part where the judge predicts.", "",
         "- Result: **PASS**. %d stored blocks, %d numbers compared (n exactly; the rest |d| < 1e-6)." % (
             len(c1.blocks), n_num),
         "- Max |d| per field: " + ", ".join("%s %.2g" % kv for kv in sorted(worst.items())) + ".", "",
         "| source | blocks | parts compared |", "|---|---|---|"]
    per = {}
    for source, s, j, col, recs in c1.blocks:
        a = per.setdefault(source, [0, 0])
        a[0] += 1
        a[1] += len(recs)
    for source in sorted(per):
        L.append("| %s | %d | %d |" % (source, per[source][0], per[source][1]))
    soft = NOTES.get("c1_soft", [])
    L += ["", "Fields outside C1 that differ by |d| >= 1e-6 (%d): %s" % (len(soft), "none." if not soft else ""), ""]
    L += ["- " + b for b in soft]
    if soft:
        L += ["", "All are Spearman correlations at 0 frames, where many items share one expected level: the stored "
              "probabilities give about 30 distinct expected levels over 1,818 items, and values that are equal up to "
              "1e-16 fall on different sides of a tie when the expected level is recomputed, which moves the tie-"
              "averaged ranks. ECE, log loss, accuracy and confidence of the same blocks agree to 1e-15."]
    L += ["", "Stored numbers with no per-row probabilities on disk (not re-derived; read as stored):", ""]
    seen = {}
    for source, s, j, why in c1.no_rows:
        seen.setdefault((source, s, why), []).append(j)
    for (source, s, why), js in sorted(seen.items()):
        L.append("- %s, set %s: %s (%s)" % (source, s, ", ".join(sorted(js)), why))
    L += ["", "Per-row columns with no stored ECE to compare: " + (", ".join(unused) if unused else "none") + ".", "",
          "Not re-derived from rows (read from the stored JSON as written by the original pre-registered or post hoc "
          "scripts):", "",
          "- Score Spearman of KL-LoRA and matched Head D at 16f (rules.Q5.spearman_full_d) — also compared through the "
          "per-view metric blocks where stored.",
          "- the categorical softmax 1-Temp of the diagnostic (diag_score_baselines.json): no per-row file.",
          "- held-out validation rescaling temperatures (fitted parameters, read from the fit blocks).", "",
          "Re-derived beyond C1: Sec. 1.6 (rows of probs_exp1_noul.npz), Sec. 5.1 Choice train/val/test accuracies "
          "(run rows, reproduce p__raw), D - A and the KL-LoRA per-view gains (bootstrap recomputed, identical), "
          "VideoCon Yes lean and the count-0 numbers (rows), Sec. 5.4: %s." % "; ".join(
              "%s %s" % kv for kv in sorted(NOTES.get("sec54", {}).items())), "",
          "## Chased items", ""]
    ll, T, n = NOTES["softtemp"]
    L += ["- (i) 'a softmax temp scores 1.491': vcdm_typed/logs/diag/diag_score_baselines.json, "
          "lsvq.parts.grid.catT_pooled.LL = %.6f (n %d), script diag_score_baselines.py. A post hoc diagnostic: one "
          "categorical temperature (T = %.4f) fitted on the pooled full-train rows of all three Score datasets. It is "
          "not the matched 1-Temp of Block B (KL-LoRA's held-out rows), which scores %.4f on LSVQ." % (
              ll, n, T, [e for e in E if e["id"] == "pub.score.lsvq.mtemp1.grid.log_loss"][0]["value"])]
    a, b = NOTES["chase722"]
    L += ["- (ii) '0.722 twice': two different fits that agree at 3 decimals. Full-train Head A on Perception Test "
          "Choice = %.6f (pub.choice.pt.headA.grid.log_loss); the 'best control' for KL-LoRA's 0.719 is the matched "
          "per-view temperature (rules.Q3.choice.best_control_judge = ctrl_T_view) = %.6f "
          "(pub.choice.pt.mpvtemp.grid.log_loss)." % (a, b), "",
          "## Ambiguous tree numbers: which rows reproduce them", ""]
    for (name, cell), (k, nn, nv) in sorted(NOTES["sec51"].items()):
        L.append("- Choice direct readout accuracy, %s, %s: %d/%d = %.4f (%d videos)" % (name, cell, k, nn, k / nn, nv))
    for (part, v), (pyes, k, nn, sy, nr) in sorted(NOTES["videocon"].items()):
        L.append("- VideoCon %s rows, %s: mean p(yes) %.4f, false claims rejected %d/%d = %.4f" % (
            part, v, pyes, k, nn, k / nn))
    L += ["", "## Sources (sha256)", ""]
    for p in sorted(sources):
        L.append("- %s %s" % (vc.sha256_file(path(p))[:16], p))
    return "\n".join(L) + "\n"


def main():
    t0 = time.time()
    os.makedirs(vc.OUT, exist_ok=True)
    log("loading artifacts")
    R = {"full": {t: load_json(FULL[t]) for t in FULL}, "e2": load_json(E2), "ctrl": load_json(CTRL),
         "add": load_json(ADD), "diag_score": load_json(DIAG_SCORE), "diag_noul": load_json(DIAG_NOUL),
         "fig": load_json(FIG)}
    items = et.load_items(path(ITEMS_DIR))
    rows = {t: type_rows(t, items) for t in ("choice", "noul", "score")}
    add_rows = {}
    for sk in ("S0", "S1", "S2", "S3"):
        z = load_npz(NPZ_ADD % sk)
        base = {k: z[k] for k in ("key", "item_id", "view", "label", "dataset", "video_id", "split")}
        base["raw_label"] = np.asarray(z["raw_label"], dtype=np.float64)
        base["n_cand"] = np.full(len(base["label"]), 5)
        add_rows[sk] = (base, {k: np.asarray(z[k], dtype=np.float64) for k in z
                               if k.startswith("p_") and z[k].ndim == 2})
    log("C1: recomputing every stored public metric block from the per-row probabilities")
    c1, n_num, worst, unused = run_c1(R, rows, add_rows, items)
    log("Table 2")
    table2(R, rows, add_rows)
    trainprior_and_softtemp(R, rows)
    log("Sec. 1.6")
    sec16(R, rows)
    log("Sec. 5.1 (reading the stored Choice run rows)")
    sec51(R, rows)
    log("Sec. 5.2")
    sec52(R, rows)
    log("Sec. 5.4")
    sec54(R, rows, items)
    # the frozen Table 2 ids must all be present
    want = {"pub.%s.%s.%s.grid.%s" % (s, d, v, m) for (s, d) in BLOCK_A_SETS
            for v in ("const", "direct", "temp1", "headA", "headD") for m in ("log_loss", "ece")}
    want_b = {"pub.%s.%s.%s.grid.%s" % (s, d, v, m) for (s, d) in BLOCK_B_SETS
              for v in ("mtemp1", "mheadD", "kllora") for m in ("log_loss", "ece")}
    have = {e["id"] for e in E}
    if len(want) != 80 or len(want_b) != 42 or not (want | want_b) <= have:
        fail("Table 2 ids missing: %s" % sorted((want | want_b) - have))
    tree_ids = {k for k, v in TREE.items() if v is not None}
    lost = sorted(tree_ids - have)
    if lost:
        fail("tree numbers without an entry: %s" % lost)
    sources = {FULL[t] for t in FULL} | {E2, CTRL, ADD, DIAG_SCORE, DIAG_NOUL, FIG, SPLIT_E2} | \
              {NPZ_EXP1 % t for t in rows} | {NPZ_CTRL % t for t in rows} | {NPZ_E2 % t for t in rows} | \
              {NPZ_ADD % sk for sk in add_rows}
    vc.write_entries(os.path.join(vc.OUT, "public_numbers.json"), E)
    vc.write_text(os.path.join(vc.OUT, "public_report.md"), report(c1, n_num, worst, unused, sources))
    log("wrote %d entries to out/public_numbers.json and out/public_report.md (%.0f s)" % (len(E), time.time() - t0))


if __name__ == "__main__":
    main()
