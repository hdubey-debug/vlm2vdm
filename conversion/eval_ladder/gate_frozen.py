"""Frozen-parameter gate of film15_eval INTERFACE §7 (CPU only). Run it before any benchmark number exists:

  python3 gate_frozen.py [--types noul,choice,score] [--out results]

For every type it (1) recomputes the PCA-64 state maps that no result file stores, from Experiment 1's stored rows
(vcdm_typed/runs/mass_*), with the code that made them (frozen_heads.state_maps: Experiment 1's train rows; the
control's fit rows); (2) applies the stored parameters through frozen_heads.predict / predict_e2, the functions the
scorer uses; (3) compares the result with the stored per-row probability arrays, matched by row key:
  Experiment 1  vcdm_lora/results/control_same_split/probs_exp1_<type>.npz   raw, T_global, T_view, A, A_s3, D, D_s3
  control       vcdm_lora/results/control_same_split/probs_<type>.npz        raw, D, D_s3 (here ctrl_D, ctrl_D_s3)
  Step 1        exp1_wrapup_20261130/results/addendum_probs_S0.npz (Score)   Lc, Lc_s3 (full-train fit S0)
  Experiment 2  vcdm_lora/results/eval_exp2/eval_train_20261130/probs_<type>.npz   E2_raw, E2_s3, recomputed from the
                stored Experiment 2 eval rows (vcdm_lora/runs/eval_train_20261130) and the stored E2_s3_fit.tau
A check passes when the row sets and shapes agree, the NaN pattern is identical (T_view has none on never-trained views)
and max |p_recomputed - p_stored| <= 1e-6. The recomputed explained variance and fit-row counts of each state map must
also equal the stored ones. Only when every check passes are the state maps and parameters written as the bundle
(<out>/frozen_params.npz + .json); <out>/frozen_gate.json records every number, the bundle's sha256 and the sources'
sha256, with status PASS or FAIL. Exit 0 only on PASS. eval_bench.py refuses to score unless this file says PASS and
the bundle still has the recorded sha256.
"""
import argparse
import json
import os
import socket
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import frozen_heads as fh  # noqa: E402

ht, cm = fh.ht, fh.cm
TOL = 1e-6
EV_TOL = 1e-9
RESULTS = os.path.join(HERE, "results")
GATE_NAME, NPZ_NAME, JSON_NAME = "frozen_gate.json", "frozen_params.npz", "frozen_params.json"
EXP1_CHECK = ("raw", "T_global", "T_view", "A", "A_s3", "D", "D_s3")
CTRL_CHECK = {"raw": "raw", "ctrl_D": "D", "ctrl_D_s3": "D_s3"}          # mine -> stored name in probs_<type>.npz
STEP1_CHECK = ("Lc", "Lc_s3")
E2_CHECK = ("E2_raw", "E2_s3")


def compare(mine, stored, tol=TOL):
    """Per-row probability arrays: shapes, NaN pattern (element-wise) and max |difference| over the finite entries."""
    mine = np.asarray(mine, dtype=np.float64)
    stored = np.asarray(stored, dtype=np.float64)
    out = {"n_rows": int(len(stored)), "shape": list(stored.shape)}
    if mine.shape != stored.shape:
        out.update(shape_recomputed=list(mine.shape), max_abs_diff=None, nan_rows=None, nan_pattern_mismatch=None,
                   status="FAIL")
        return out
    nm, ns = np.isnan(mine), np.isnan(stored)
    both = ~nm & ~ns
    diff = np.abs(mine[both] - stored[both])
    out.update(max_abs_diff=float(diff.max()) if diff.size else 0.0, nan_rows=int(ns.any(axis=1).sum()),
               nan_pattern_mismatch=int((nm != ns).any(axis=1).sum()))
    out["status"] = "PASS" if (out["nan_pattern_mismatch"] == 0 and out["max_abs_diff"] <= tol) else "FAIL"
    return out


def index_by_key(keys, want):
    """Row index of each wanted key (raises when one is missing)."""
    pos = {k: i for i, k in enumerate(np.asarray(keys).tolist())}
    missing = [k for k in np.asarray(want).tolist() if k not in pos]
    if missing:
        raise ValueError("%d stored rows are not among the loaded rows (first %s)" % (len(missing), missing[:3]))
    return np.array([pos[k] for k in np.asarray(want).tolist()], dtype=int)


def map_check(name, sm, n_rows, stored_states, stored_n):
    ev, want = float(sm["explained_variance"]), float(stored_states["pca_explained_variance"])
    ok = abs(ev - want) <= EV_TOL and int(n_rows) == int(stored_n)
    return {"map": name, "n_fit_rows": int(n_rows), "stored_n_fit_rows": int(stored_n), "explained_variance": ev,
            "stored_explained_variance": want, "abs_diff": abs(ev - want), "tolerance": EV_TOL,
            "status": "PASS" if ok else "FAIL"}


def gate_type(type_, params, e2_rows, log):
    """Recompute the maps of one type and run its checks. Returns (maps, block)."""
    t0 = time.time()
    d, h, cov = fh.exp1_rows(type_)
    log("%s: %d stored Experiment 1 rows loaded (complete %s), %.1f s" % (type_, len(d["label"]), cov["complete"],
                                                                         time.time() - t0))
    maps, masks = fh.state_maps(d, h)
    pt = params[type_]
    block = {"maps": {"exp1": map_check("exp1 train rows", maps["exp1"], masks["exp1"].sum(), pt["exp1"]["states"],
                                        pt["exp1"]["n_train_rows"]),
                      "ctrl": map_check("control fit rows", maps["ctrl"], masks["ctrl"].sum(), pt["ctrl"]["states"],
                                        pt["ctrl"]["n_train_rows"])},
             "checks": {}}
    if pt.get("lc") is not None:
        block["maps"]["lc"] = map_check("Step 1 S0 train rows (= Experiment 1 Score map)", maps["exp1"],
                                        masks["exp1"].sum(), pt["lc_states"], pt["lc_n_train_rows"])
    log("%s: state maps recomputed (exp1 on %d rows, EV %.12f vs stored %.12f; ctrl on %d rows, EV %.12f vs stored "
        "%.12f), %.1f s" % (type_, masks["exp1"].sum(), maps["exp1"]["explained_variance"],
                            block["maps"]["exp1"]["stored_explained_variance"], masks["ctrl"].sum(),
                            maps["ctrl"]["explained_variance"], block["maps"]["ctrl"]["stored_explained_variance"],
                            time.time() - t0))
    base = {k: v for k, v in d.items() if k != "h"}

    def run(npz_path, prefix, pairs, keys_name="key"):
        z = np.load(npz_path, allow_pickle=False)
        idx = index_by_key(base["key"], z[keys_name])
        p, _ = fh.predict(type_, {type_: pt}, {type_: maps}, ht.subset(base, idx), h[idx])
        return {mine: dict(compare(p[mine], z[prefix + stored]), source=os.path.basename(npz_path),
                           stored_name=prefix + stored)
                for mine, stored in pairs}

    block["checks"]["exp1"] = run(os.path.join(fh.CONTROL_DIR, "probs_exp1_%s.npz" % type_), "p__",
                                  [(v, v) for v in EXP1_CHECK])
    block["checks"]["control"] = run(os.path.join(fh.CONTROL_DIR, "probs_%s.npz" % type_), "p__",
                                     list(CTRL_CHECK.items()))
    if pt.get("lc") is not None:
        block["checks"]["step1"] = run(os.path.join(fh.STEP1_DIR, "addendum_probs_S0.npz"), "p_",
                                       [(v, v) for v in STEP1_CHECK])
    z = np.load(os.path.join(fh.E2_DIR, "probs_%s.npz" % type_), allow_pickle=False)
    de = fh.typed_rows([r for r in e2_rows if r["type"] == type_])
    sub = ht.subset(de, index_by_key(de["key"], z["key"]))
    mine = {"E2_raw": cm.raw_probs(sub), "E2_s3": fh.predict_e2(type_, params, sub)}
    block["checks"]["e2"] = {v: dict(compare(mine[v], z["p__" + v]), source="eval_train_20261130/probs_%s.npz" % type_,
                                     stored_name="p__" + v) for v in E2_CHECK}
    del d, h, base
    for grp, checks in block["checks"].items():
        log("%s %-8s %s" % (type_, grp, "  ".join("%s %s (max |dp| %s, %d rows%s)" % (
            v, c["status"], "%.3g" % c["max_abs_diff"] if c["max_abs_diff"] is not None else "-", c["n_rows"],
            ", %d NaN rows" % c["nan_rows"] if c.get("nan_rows") else "") for v, c in checks.items())))
    block["runtime_s"] = round(time.time() - t0, 1)
    return maps, block


def summary(blocks):
    """{type: {variant: max |dp|}} over the checks, with the variant names of frozen_heads."""
    out = {}
    for t, b in blocks.items():
        out[t] = {}
        for grp, checks in b["checks"].items():
            for v, c in checks.items():
                name = v if grp != "control" or v.startswith("ctrl_") else "ctrl_" + v
                out[t][name] = c["max_abs_diff"]
    return out


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--types", default=",".join(fh.TYPES))
    ap.add_argument("--out", default=RESULTS)
    args = ap.parse_args(argv)
    types = [t for t in args.types.split(",") if t]
    if sorted(types) != sorted(fh.TYPES):
        print("NOTE: a gate over %s only cannot pass; the scorer needs all three types" % types, flush=True)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()

    def log(msg):
        print("[%7.1f s] %s" % (time.time() - t0, msg), flush=True)

    log("threads: OMP %s OPENBLAS %s MKL %s; host %s; numpy %s" % (
        os.environ.get("OMP_NUM_THREADS"), os.environ.get("OPENBLAS_NUM_THREADS"), os.environ.get("MKL_NUM_THREADS"),
        socket.gethostname(), np.__version__))
    sources = {k: {"path": p, "sha256": fh.sha256_file(p)} for k, p in fh.SOURCES.items()}
    compared = [os.path.join(fh.CONTROL_DIR, "probs_exp1_%s.npz" % t) for t in fh.TYPES] + \
               [os.path.join(fh.CONTROL_DIR, "probs_%s.npz" % t) for t in fh.TYPES] + \
               [os.path.join(fh.STEP1_DIR, "addendum_probs_S0.npz")] + \
               [os.path.join(fh.E2_DIR, "probs_%s.npz" % t) for t in fh.TYPES]
    compared = {os.path.relpath(p, fh.PROJECT): fh.sha256_file(p) for p in compared}
    params = fh.load_params()
    e2_rows, e2_info = fh.read_rows(fh.E2_RUN)
    log("Experiment 2 eval rows: %d from %s (torn lines %d)" % (len(e2_rows), fh.E2_RUN, e2_info["torn_lines"]))
    maps, blocks = {}, {}
    for t in types:
        maps[t], blocks[t] = gate_type(t, params, e2_rows, log)
    statuses = [c["status"] for b in blocks.values() for c in list(b["maps"].values()) +
                [c for checks in b["checks"].values() for c in checks.values()]]
    passed = bool(statuses) and all(s == "PASS" for s in statuses) and sorted(types) == sorted(fh.TYPES)
    gate = {"status": "PASS" if passed else "FAIL", "tolerance": TOL,
            "rule": "max |p_recomputed - p_stored| <= %.0e over every stored row (matched by key), identical NaN "
                    "pattern, identical row sets; recomputed state maps: explained variance within %.0e of the stored "
                    "value and the stored number of fit rows" % (TOL, EV_TOL),
            "max_abs_dp": summary(blocks), "types": blocks, "sources": sources, "compared_files_sha256": compared,
            "lc": {"used": True, "full_train_fit_exists": True,
                   "fit": "addendum_results.json S0.heads_k.Lc (S0 = in-domain: train rows of LSVQ, NExT-QA counts and "
                          "Perception Test counts; %d rows; lambda %s; step 3 T %.6f c %+.6f)" % (
                              params["score"]["lc"]["n_rows"], params["score"]["lc"]["lam"],
                              params["score"]["lc"]["step3"]["T"], params["score"]["lc"]["step3"]["c"]),
                   "criterion": "INTERFACE §7: Lc beats or ties D on the estimable held-out sets of "
                                "STEP1_RESULTS_20261130.md; Step 1's full-train fit is used"},
            "variants": {t: list(fh.VARIANTS[t]) for t in fh.TYPES}, "variant_descriptions": fh.DESCRIPTION,
            "uses_record_or_n_frames": fh.USES_RECORD,
            "not_reconstructed": {"O / option-end PCA": "head O is not a §7 variant; the option-end PCA is not needed"},
            "host": socket.gethostname(), "numpy": np.__version__,
            "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "created_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "runtime_s": None, "bundle": None}
    if passed:
        meta = {"created_by": "gate_frozen.py", "created_local": gate["created_local"], "sources": sources,
                "state_maps": {t: {k: {"n_fit_rows": blocks[t]["maps"][k]["n_fit_rows"],
                                       "explained_variance": blocks[t]["maps"][k]["explained_variance"]}
                                   for k in fh.MAP_KINDS} for t in types},
                "variants": gate["variants"], "uses_record_or_n_frames": fh.USES_RECORD}
        hashes = fh.save_bundle(os.path.join(out, NPZ_NAME), os.path.join(out, JSON_NAME), params, maps, meta)
        gate["bundle"] = {"npz": NPZ_NAME, "json": JSON_NAME, **hashes}
    gate["runtime_s"] = round(time.time() - t0, 1)
    write_json(os.path.join(out, GATE_NAME), gate)
    log("max |dp| per type and variant: %s" % json.dumps(gate["max_abs_dp"]))
    log("GATE %s -> %s%s" % (gate["status"], os.path.join(out, GATE_NAME),
                             "; bundle %s (sha256 %s...)" % (NPZ_NAME, gate["bundle"]["npz_sha256"][:12])
                             if passed else ""))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
