"""film15 benchmark scoring with frozen parameters only (INTERFACE §7). CPU only; nothing is fitted on benchmark rows.

  python3 eval_bench.py --run_a runs/run_a --run_b runs/run_b --out results
         [--items data] [--gate results/frozen_gate.json] [--expected_rows 21300] [--n_boot 1000] [--seed 0]
A relative path names a place in film15_eval (this folder), whatever the current directory, as run_bench.py reads its
own; an absolute path is used as given.

Steps; each failure stops the run loudly (exit code in brackets):
  1. gate [3]: the frozen gate (gate_frozen.py) must say PASS and its bundle must still have the recorded sha256;
     otherwise nothing is read or written. The scorer uses only that bundle (frozen_heads.load_bundle).
  2. completeness [2]: expected rows = every item of <items>/items_<type>_film15_bench.jsonl x the five views (the item
     files must give --expected_rows of them, 21,300). Items [5]: INTERFACE errata E2's local loader (validate_item:
     dataset film15, split bench, a "bench" object; every other vcdm_typed rule on a copy). Each run's rows are counted
     from its jsonl lines alone (frozen_heads.read_rows), so a run with no h store or no shard at all is counted too. A
     run with a missing row -> <out>/INCOMPLETE (JSON: rows, missing per type x view, first missing keys) and no
     tables; a row that is not expected, or appears twice, stops the run [5].
  3. rows [5]: run A with its layer-28 answer states (heads_typed.load_run, which checks every line against its
     planned h row), run B lines only; per type sorted by key; item, view, clip, label and candidates must agree
     between the runs and with the item files.
  4. predictions [4]: frozen_heads.predict on run A (raw, T_global, T_view, A_s3, D_s3, ctrl_D_s3, Score Lc_s3); E2_s3 =
     run B's p_e2, which must equal frozen_heads.predict_e2 (softmax(cand_logp * tau)) within 1e-6.
Metrics, per type x rung and on two pools (all five rungs; the four trained rungs full_d, full_m, full_s, none). A
variant is defined on a cell only if it predicts every row of it (T_view: not at v30, so not on the all-rungs pool).
  decision      the most probable candidate, a tie to the later one (eval_typed.decisions); accuracy = share correct
  confidence    top-label probability; signed bias = mean confidence - accuracy
  adaptive ECE  rows sorted by confidence (stable sort, ties in row order), cut into 10 equal-mass bins of consecutive
                rows (np.array_split sizes: the first N mod 10 bins hold one row more); sum over bins of
                (bin share) |accuracy - mean confidence|
  log loss      -log p(label), p clipped at 1e-12 (eval_typed.row_scores)
  Brier         Noul (p(yes) - y)^2; Choice multiclass sum_i (p_i - 1[i = label])^2 (eval_typed.row_scores)
  AUROC         Noul: p(yes) against the label, ties count half (eval_typed.auroc)
  Score         expected level E = sum_l l p(l) (levels 0-4); MAE = mean |E - label|; Spearman(E, label);
                RPS = eval_typed.rps (sum over k of (F_k - O_k)^2, unnormalised)
  Murphy        10 equal-mass bins of the forecast (sorted as for the ECE). Noul: forecast p(yes), outcome y. Choice:
                top-label confidence, outcome correct (the ECE's own bins). Score: the 4 events "level >= k", k = 1..4,
                forecast P(level >= k), each binned on its own forecast, the four decompositions summed (their Brier
                scores sum to the RPS). UNC = obar (1 - obar); RES = sum_b n_b (obar_b - obar)^2 / N; REL = sum_b n_b
                (fbar_b - obar_b)^2 / N; binning residual = sum_b sum_{i in b} [(f_i - fbar_b)^2 - 2 (f_i - fbar_b)
                (o_i - obar_b)] / N (within-bin variance minus twice the within-bin covariance), so that UNC - RES +
                REL + residual = the Brier score (Noul binary; Choice top-label; Score RPS), with no remainder.
  worst-rung ECE  the largest adaptive ECE over the 5 rungs, and over the 4 trained rungs
Bootstrap: 1,000 resamples of clips (eval_typed.boot_counts over the type's sorted clips, seed 0). Every statistic is
recomputed on each resample's rows (a row repeated as often as its clip was drawn); one resample set per type is
shared by every variant and cell, so differences are paired; 95 % percentile intervals (eval_typed._interval).
Differences: E2_s3 - ctrl_D_s3, D_s3 - A_s3 and every variant - raw, for every metric.
Evidence diagnostic at full_m and full_s: (a) scope, global vs local; (b) local items only, hit vs miss: hit = some
frame time t_rel_s of the row lies in [evidence_first - 1/fps, evidence_last + 1/fps], fps = the clip's source frame
rate (the 'fps' of its 16-frame cache JSON, the item's frames_path with .json), i.e. one source frame of tolerance.
Accuracy, mean confidence, adaptive ECE and signed bias per variant with bootstrap intervals; cell sizes first.
Score by answer level (0-4): n, log loss, mean p(true level) and mean expected level per variant, rung and pool.
v30: heads that use r or n_frames/16 (frozen_heads.USES_RECORD) are flagged at v30 and on the all-rungs pool, and listed
again in their own section.
Outputs in --out: results.json, tables.md, reliability_<type>.png and .pdf (variants as rows, rungs as columns, the
adaptive-ECE bins), preds_<type>.npz (row keys and fields, p__<variant> per row, NaN = no prediction).
"""
import argparse
import json
import os
import socket
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(HERE, ".cache", "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(HERE, ".cache"))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import frozen_heads as fh  # noqa: E402
import build_items as bi  # noqa: E402       vcdm_typed (read only): SPEC §1 item validator
import run_typed  # noqa: E402               vcdm_typed (read only): the Exp 1 runner's item validator

ht, et, cm = fh.ht, fh.et, fh.cm
VIEWS = ("v30", "full_d", "full_m", "full_s", "none")
TRAINED = ("full_d", "full_m", "full_s", "none")
POOLS = (("all_rungs", VIEWS), ("trained_rungs", TRAINED))
CELLS = VIEWS + tuple(name for name, _ in POOLS)
DIAG_VIEWS = ("full_m", "full_s")
N_BINS, N_BOOT, BOOT_SEED = 10, 1000, 0
E2_TOL = 1e-6
EXPECTED_ROWS = 21300
DEFAULT_GATE = os.path.join(HERE, "results", "frozen_gate.json")
DEFAULT_ITEMS = os.path.join(HERE, "data")
EXIT_INCOMPLETE, EXIT_GATE, EXIT_E2, EXIT_ROWS = 2, 3, 4, 5
SHADOW = {"dataset": "nextqa", "split": "test"}   # INTERFACE errata E2: an Exp 1 pair every type accepts
TYPE_METRICS = {"noul": ("accuracy", "auroc", "log_loss", "brier", "ece", "bias", "mean_conf"),
                "choice": ("accuracy", "log_loss", "brier", "ece", "bias", "mean_conf"),
                "score": ("accuracy", "mae", "spearman", "log_loss", "rps", "ece", "bias", "mean_conf")}
MURPHY = ("murphy_unc", "murphy_res", "murphy_rel", "murphy_residual", "murphy_score")
DIAG_METRICS = ("accuracy", "mean_conf", "ece", "bias")
MURPHY_FORECAST = {"noul": "p(yes) against the label; decomposes the binary Brier",
                   "choice": "top-label confidence against correctness; decomposes the top-label Brier "
                             "(conf - correct)^2, not the multiclass Brier",
                   "score": "the 4 events level >= k (k = 1..4), forecast P(level >= k), each on its own 10 equal-mass "
                            "bins, summed; decomposes the RPS"}


class Stop(Exception):
    """A loud stop with an exit code."""
    def __init__(self, code, msg):
        Exception.__init__(self, msg)
        self.code = code


# ---------------------------------------------------------------- metrics

def bin_ids(n, n_bins=N_BINS):
    """Bin of each of n consecutive (sorted) rows: equal-mass bins with np.array_split's sizes."""
    q, r = divmod(int(n), n_bins)
    return np.repeat(np.arange(n_bins), [q + 1] * r + [q] * (n_bins - r))


def adaptive_ece(conf, correct, n_bins=N_BINS):
    """Top-label ECE on equal-mass bins: rows sorted by confidence (stable), n_bins consecutive groups."""
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if not len(conf):
        return None
    order = np.argsort(conf, kind="stable")
    gap = np.bincount(bin_ids(len(conf), n_bins), weights=(correct - conf)[order], minlength=n_bins)
    return float(np.abs(gap).sum() / len(conf))


def murphy_binary(f, o, n_bins=N_BINS):
    """Murphy decomposition of the Brier score of forecasts f for binary outcomes o on equal-mass bins of f (rows
    sorted by f, stable): {unc, res, rel, residual, brier}; residual = within-bin variance - 2 x within-bin covariance,
    computed on its own, so unc - res + rel + residual = brier holds as an identity, not by construction."""
    f = np.asarray(f, dtype=np.float64)
    o = np.asarray(o, dtype=np.float64)
    n = len(f)
    order = np.argsort(f, kind="stable")
    f, o = f[order], o[order]
    b = bin_ids(n, n_bins)
    nb = np.bincount(b, minlength=n_bins).astype(np.float64)
    safe = np.maximum(nb, 1.0)
    fbar = np.bincount(b, weights=f, minlength=n_bins) / safe
    obar_b = np.bincount(b, weights=o, minlength=n_bins) / safe
    obar = float(o.mean())
    df, do = f - fbar[b], o - obar_b[b]
    return {"unc": obar * (1.0 - obar), "res": float(np.sum(nb * (obar_b - obar) ** 2) / n),
            "rel": float(np.sum(nb * (fbar - obar_b) ** 2) / n), "residual": float(np.sum(df * df - 2.0 * df * do) / n),
            "brier": float(np.mean((f - o) ** 2))}


def murphy(type_, p, y, conf=None, correct=None):
    """The type's Murphy decomposition (see the module docstring); Score sums the four cumulative events."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    if type_ == "noul":
        events = [(p[:, 1], y)]
    elif type_ == "choice":
        events = [(conf, correct)]
    else:
        events = [(p[:, k:].sum(axis=1), (y >= k).astype(np.float64)) for k in range(1, p.shape[1])]
    parts = [murphy_binary(f, o) for f, o in events]
    return {k: float(sum(m[k] for m in parts)) for k in parts[0]}


def spearman(a, b):
    """Spearman correlation (scipy, average ranks); None when either side is constant."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return et.spearman(a, b)


def metrics(type_, p, y):
    """Every §7 metric of one set of rows (p [n, K], no NaN; y [n]) as a flat dict of floats (None = undefined)."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    rs = et.row_scores(p, y, type_)
    acc, conf = float(rs["correct"].mean()), float(rs["conf"].mean())
    out = {"accuracy": acc, "mean_conf": conf, "bias": conf - acc, "ece": adaptive_ece(rs["conf"], rs["correct"]),
           "log_loss": float(rs["log_loss"].mean())}
    if type_ in ("noul", "choice"):
        out["brier"] = float(rs["brier"].mean())
    if type_ == "noul":
        out["auroc"] = et.auroc(p[:, 1], y)
    if type_ == "score":
        e = et.expected_level(p)
        out.update(rps=float(et.rps(p, y).mean()), mae=float(np.mean(np.abs(e - y))), spearman=spearman(e, y))
    mu = murphy(type_, p, y, rs["conf"], rs["correct"])
    out.update(murphy_unc=mu["unc"], murphy_res=mu["res"], murphy_rel=mu["rel"], murphy_residual=mu["residual"],
               murphy_score=mu["brier"])
    return out


def diag_metrics(type_, p, y):
    """The evidence diagnostic's four numbers: accuracy, mean confidence, adaptive ECE, signed bias."""
    rs = et.row_scores(np.asarray(p, dtype=np.float64), np.asarray(y, dtype=int), type_)
    acc, conf = float(rs["correct"].mean()), float(rs["conf"].mean())
    return {"accuracy": acc, "mean_conf": conf, "ece": adaptive_ece(rs["conf"], rs["correct"]), "bias": conf - acc}


def hit(t_rel_s, span, fps):
    """True when some frame time lies in [evidence_first - 1/fps, evidence_last + 1/fps] (closed)."""
    lo, hi = float(span[0]) - 1.0 / float(fps), float(span[1]) + 1.0 / float(fps)
    return any(lo <= float(t) <= hi for t in t_rel_s)


# ---------------------------------------------------------------- bootstrap

def _clean(v):
    return None if v is None or not np.isfinite(v) else float(v)


def point_and_draws(type_, p, y, cells, defined, vidx, counts, fn, log=None, label=""):
    """(points {variant: {cell: {metric: value}}}, draws {variant: {cell: {metric: [B]}}}): fn on every cell's rows and
    on every clip resample of them (rows repeated by their clip's draw count; the same resamples for every variant)."""
    points, draws = {}, {}
    for v, pv in p.items():
        points[v] = {c: ({k: _clean(x) for k, x in fn(type_, pv[rows], y[rows]).items()} if defined[v][c] and len(rows)
                         else None) for c, rows in cells.items()}
    n_boot = counts.shape[0]
    t0 = time.time()
    for b in range(n_boot):
        w = counts[b][vidx].astype(np.int64)
        for c, rows in cells.items():
            idx = np.repeat(rows, w[rows])
            if not len(idx):
                continue
            yb = y[idx]
            for v, pv in p.items():
                if not defined[v][c]:
                    continue
                dc = draws.setdefault(v, {}).setdefault(c, {})
                for k, x in fn(type_, pv[idx], yb).items():
                    if k not in dc:
                        dc[k] = np.full(n_boot, np.nan)
                    dc[k][b] = np.nan if x is None else x
        if log is not None and b in (0, 99) and len(cells):
            log("  %s bootstrap: resample %d done, %.1f s (%.0f s projected)" % (
                label, b + 1, time.time() - t0, (time.time() - t0) / (b + 1) * n_boot))
    return points, draws


def interval(draws):
    lo, hi = et._interval(draws)
    return [lo, hi]


def with_ci(points, draws):
    """{variant: {cell: {metric: {point, ci95}} or None}}."""
    out = {}
    for v, byc in points.items():
        out[v] = {}
        for c, m in byc.items():
            if m is None:
                out[v][c] = None
                continue
            dr = draws.get(v, {}).get(c, {})
            out[v][c] = {k: {"point": x, "ci95": interval(dr[k]) if k in dr else [None, None]} for k, x in m.items()}
    return out


def worst_rung(points, draws, variants, rungs):
    """{variant: {point, ci95, rung}}: the largest adaptive ECE over the rungs (None if a rung is undefined)."""
    out = {}
    for v in variants:
        if any(points[v][r] is None or points[v][r]["ece"] is None for r in rungs):
            out[v] = None
            continue
        e = [points[v][r]["ece"] for r in rungs]
        dr = np.max(np.stack([draws[v][r]["ece"] for r in rungs]), axis=0)
        out[v] = {"point": float(max(e)), "ci95": interval(dr), "rung": rungs[int(np.argmax(e))],
                  "_draws": dr}
    return out


def comparisons(variants):
    pairs = [("E2_s3", "ctrl_D_s3"), ("D_s3", "A_s3")] + [(v, "raw") for v in variants if v != "raw"]
    return [(a, b) for a, b in pairs if a in variants and b in variants]


def differences(points, draws, worst, variants):
    """{'<a>_minus_<b>': {cell: {metric: {point, ci95}}, worst_rung_ece: {...}}} on the paired resamples."""
    out = {}
    for a, b in comparisons(variants):
        block = {}
        for c in CELLS:
            pa, pb = points[a][c], points[b][c]
            if pa is None or pb is None:
                block[c] = None
                continue
            block[c] = {}
            for k in pa:
                if pa[k] is None or pb[k] is None:
                    block[c][k] = {"point": None, "ci95": [None, None]}
                    continue
                block[c][k] = {"point": pa[k] - pb[k], "ci95": interval(draws[a][c][k] - draws[b][c][k])}
        for pool in ("all_rungs", "trained_rungs"):
            wa, wb = worst[pool].get(a), worst[pool].get(b)
            block["worst_rung_ece_" + pool] = (None if wa is None or wb is None else
                                               {"point": wa["point"] - wb["point"],
                                                "ci95": interval(wa["_draws"] - wb["_draws"])})
        out["%s_minus_%s" % (a, b)] = block
    return out


# ---------------------------------------------------------------- inputs

def check_gate(gate_path):
    """(params, maps, gate summary) of a PASSED frozen gate whose bundle still has the recorded sha256; Stop(3)
    otherwise."""
    if not os.path.exists(gate_path):
        raise Stop(EXIT_GATE, "refusing to score: no frozen gate at %s (run gate_frozen.py first)" % gate_path)
    with open(gate_path) as f:
        gate = json.load(f)
    if gate.get("status") != "PASS":
        raise Stop(EXIT_GATE, "refusing to score: the frozen gate %s says %r, not PASS" % (gate_path,
                                                                                         gate.get("status")))
    b = gate.get("bundle") or {}
    folder = os.path.dirname(os.path.abspath(gate_path))
    paths = {k: os.path.join(folder, b.get(k) or "") for k in ("npz", "json")}
    for k, path in paths.items():
        if not b.get(k) or not os.path.isfile(path):
            raise Stop(EXIT_GATE, "refusing to score: the gate's bundle file (%s) is missing" % k)
        if fh.sha256_file(path) != b.get(k + "_sha256"):
            raise Stop(EXIT_GATE, "refusing to score: %s differs from the bundle the gate checked (sha256)" % path)
    params, maps, meta = fh.load_bundle(paths["npz"], paths["json"])
    missing = [t for t in fh.TYPES if t not in params or t not in maps]
    if missing:
        raise Stop(EXIT_GATE, "refusing to score: the bundle lacks %s" % missing)
    summary = {"path": os.path.abspath(gate_path), "status": gate["status"], "tolerance": gate.get("tolerance"),
               "max_abs_dp": gate.get("max_abs_dp"), "bundle": b, "created_local": gate.get("created_local")}
    return params, maps, summary


def validate_item(it, where):
    """INTERFACE errata E2: dataset film15, split bench and a "bench" object (scope global or local, evidence_span
    [first, last] in seconds); every other vcdm_typed rule through build_items.validate_item and
    run_typed.validate_item on a copy without "bench" and with dataset nextqa, split test (their allow-lists predate
    film15), as build_bench_items.py checks the rows it writes. Raises ValueError."""
    if not isinstance(it, dict) or it.get("dataset") != "film15" or it.get("split") != "bench":
        raise ValueError("%s: a film15 bench item has dataset film15 and split bench" % where)
    b = it.get("bench")
    span = b.get("evidence_span") if isinstance(b, dict) else None
    if (not isinstance(b, dict) or b.get("scope") not in ("global", "local") or not isinstance(span, list)
            or len(span) != 2 or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in span)
            or not span[0] <= span[1]):
        raise ValueError("%s: 'bench' needs scope global or local and an evidence_span [first, last]" % where)
    shadow = {k: v for k, v in it.items() if k != "bench"}
    shadow.update(SHADOW)
    bi.validate_item(shadow)
    run_typed.validate_item(shadow, where)


def load_items(items_dir):
    """{item_id: item} from items_<type>_film15_bench.jsonl, type = noul, choice, score; every item checked by
    validate_item, item ids unique over the files."""
    items = {}
    for t in fh.TYPES:
        path = os.path.join(items_dir, "items_%s_film15_bench.jsonl" % t)
        if not os.path.exists(path):
            raise Stop(EXIT_ROWS, "item file %s is missing" % path)
        with open(path) as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                where = "%s line %d" % (os.path.basename(path), n)
                it = None
                try:
                    it = json.loads(line)
                    validate_item(it, where)
                except ValueError as e:
                    raise Stop(EXIT_ROWS, "%s (item %s): %s" % (where, it.get("item_id") if isinstance(it, dict)
                                                                 else "?", e))
                if it["type"] != t or it["item_id"] in items:
                    raise Stop(EXIT_ROWS, "%s: item %s has type %s or appears twice" % (path, it["item_id"],
                                                                                       it["type"]))
                items[it["item_id"]] = it
    return items


def expected_keys(items):
    return {"%s|%s" % (i, v) for i in items for v in VIEWS}


def coverage(name, run_dir, expected, items):
    """(report, rows): a run's rows counted from its jsonl lines, against the expected keys."""
    try:
        rows, info = fh.read_rows(run_dir) if os.path.isdir(run_dir) else ([], {"torn_lines": 0, "shards": []})
    except ValueError as e:
        raise Stop(EXIT_ROWS, "%s: %s" % (name, e))
    keys = {r["key"] for r in rows}
    missing, unexpected = sorted(expected - keys), sorted(keys - expected)
    by = {}
    for k in missing:
        iid, view = k.rsplit("|", 1)
        tv = "%s|%s" % (items[iid]["type"], view)
        by[tv] = by.get(tv, 0) + 1
    rep = {"run": name, "dir": os.path.abspath(run_dir), "exists": os.path.isdir(run_dir), "rows": len(keys),
           "expected": len(expected), "missing": len(missing), "unexpected": len(unexpected),
           "missing_by_type_view": dict(sorted(by.items())), "first_missing": missing[:20],
           "first_unexpected": unexpected[:20], "torn_lines": info["torn_lines"], "shards": len(info["shards"])}
    return rep, rows


def by_type(rows, h=None):
    """{type: (rows sorted by key, h rows in the same order or None)}."""
    out = {}
    for t in fh.TYPES:
        idx = sorted((i for i, r in enumerate(rows) if r["type"] == t), key=lambda i: rows[i]["key"])
        out[t] = ([rows[i] for i in idx], None if h is None else np.asarray(h)[idx])
    return out


def check_rows(type_, rows_a, rows_b, items):
    """Item, view, clip, label and candidates agree between the runs and with the item files."""
    if [r["key"] for r in rows_a] != [r["key"] for r in rows_b]:
        raise Stop(EXIT_ROWS, "%s: runs A and B hold different rows" % type_)
    bad = []
    for ra, rb in zip(rows_a, rows_b):
        it = items[ra["item_id"]]
        for f in ("item_id", "view", "video_id", "label", "candidates"):
            if ra[f] != rb[f]:
                bad.append("%s: %s differs between runs" % (ra["key"], f))
        if ra["label"] != it["label"] or ra["video_id"] != it["video_id"] or ra["candidates"] != it["candidates"]:
            bad.append("%s: label, video or candidates differ from the item file" % ra["key"])
    if bad:
        raise Stop(EXIT_ROWS, "%s: %d row disagreements (first %s)" % (type_, len(bad), bad[:3]))


def clip_fps(items):
    """{clip (video_id): source fps} from each item's 16-frame cache JSON (frames_path with .json)."""
    out = {}
    for it in items.values():
        v = it["video_id"]
        if v in out:
            continue
        fp = it["frames_path"]
        meta = fp[:-4] + ".json" if fp.endswith(".npy") else None
        if meta is None or not os.path.exists(meta):
            raise Stop(EXIT_ROWS, "item %s: no frame-cache JSON for %s (needed for the fps of the hit rule)" % (
                it["item_id"], fp))
        with open(meta) as f:
            out[v] = float(json.load(f)["fps"])
    return out


def load_inputs(run_a, run_b, items, params, maps, log=print):
    """Per type: the typed rows of run A (with states), every variant's probabilities, the E2 check, slope info and
    the per-row evidence fields. Runs must be complete."""
    try:
        rows_a, h_a, _, cov_a = ht.load_run(run_a, with_optend=False, allow_partial=False)
    except SystemExit as e:
        raise Stop(EXIT_ROWS, "run A could not be loaded: %s" % e)
    rows_b, info_b = fh.read_rows(run_b)
    log("rows: run A %d lines (%d shards, layer 28 states %s), run B %d lines" % (
        len(rows_a), len(cov_a["shards"]), h_a.shape, len(rows_b)))
    A, B = by_type(rows_a, h_a), by_type(rows_b)
    fps = clip_fps(items)
    out = {}
    for t in fh.TYPES:
        ra, h = A[t]
        rb, _ = B[t]
        check_rows(t, ra, rb, items)
        d = fh.typed_rows(ra)
        db = fh.typed_rows(rb)
        p, info = fh.predict(t, params, maps, d, h)
        e2 = np.array([r["p_e2"] for r in rb], dtype=np.float64)
        e2_re = fh.predict_e2(t, params, db)
        if e2.shape != e2_re.shape:
            raise Stop(EXIT_E2, "%s: p_e2 has shape %s, the recomputed E2_s3 %s" % (t, e2.shape, e2_re.shape))
        e2_diff = float(np.max(np.abs(e2 - e2_re))) if e2.size else 0.0
        if not e2_diff <= E2_TOL:
            raise Stop(EXIT_E2, "%s: run B's p_e2 differs from softmax(cand_logp * tau) by %.3g (> %.0e)" % (
                t, e2_diff, E2_TOL))
        p["E2_s3"] = e2
        views = {}
        for v in VIEWS:
            m = np.asarray(d["view"]) == v
            _, iv = fh.predict(t, params, maps, ht.subset(d, m), h[m])
            views[v] = {k: x for k, x in iv.items()}
        ev = evidence_fields(ra, items, fps)
        out[t] = {"d": d, "p": {v: p[v] for v in fh.VARIANTS[t]}, "e2_check": {"max_abs_diff": e2_diff,
                                                                           "n_rows": int(len(e2)), "tolerance": E2_TOL},
                  "slope_info": {"all_rows": {k: x for k, x in info.items() if k != "T_view_rules"},
                                 "per_view": views, "T_view_rules": info["T_view_rules"]},
                  "evidence": ev}
        log("%s: %d rows, %d clips; E2 p_e2 vs recomputed max |dp| %.3g" % (
            t, len(ra), len(set(d["video_id"].tolist())), e2_diff))
    return out, {"run_a": cov_a, "run_b": info_b}


def evidence_fields(rows, items, fps):
    """Per row: scope, evidence span, the clip's fps, t_rel_s, and hit (1), miss (0) or not classified (-1: global
    items, Score items, rungs other than full_m / full_s)."""
    n = len(rows)
    scope = np.array([items[r["item_id"]]["bench"]["scope"] for r in rows])
    span = np.array([items[r["item_id"]]["bench"]["evidence_span"] for r in rows], dtype=np.float64).reshape(n, 2)
    f = np.array([fps[r["video_id"]] for r in rows], dtype=np.float64)
    hits = np.full(n, -1, dtype=np.int8)
    for i, r in enumerate(rows):
        if scope[i] == "local" and r["view"] in DIAG_VIEWS and items[r["item_id"]]["type"] != "score":
            hits[i] = 1 if hit(r["t_rel_s"], span[i], f[i]) else 0
    last = np.array([max(r["t_rel_s"]) if r["t_rel_s"] else np.nan for r in rows], dtype=np.float64)
    return {"scope": scope, "span": span, "fps": f, "hit": hits, "last_frame_s": last}


# ---------------------------------------------------------------- one type

def cell_rows(view):
    view = np.asarray(view)
    cells = {v: np.where(view == v)[0] for v in VIEWS}
    for name, members in POOLS:
        cells[name] = np.where(np.isin(view, members))[0]
    return cells


def evaluate_type(type_, inp, n_boot, seed, log):
    d, p, ev = inp["d"], inp["p"], inp["evidence"]
    y = np.asarray(d["label"], dtype=int)
    view, clip = np.asarray(d["view"]), np.asarray(d["video_id"])
    variants = list(fh.VARIANTS[type_])
    cells = cell_rows(view)
    defined = {v: {c: bool(len(rows)) and bool(np.isfinite(p[v][rows]).all()) for c, rows in cells.items()}
               for v in variants}
    vidx, counts = et.boot_counts(clip, n_boot, seed)
    t0 = time.time()
    points, draws = point_and_draws(type_, p, y, cells, defined, vidx, counts, metrics, log, type_)
    log("%s: main metrics and %d resamples, %.1f s" % (type_, n_boot, time.time() - t0))
    worst = {"all_rungs": worst_rung(points, draws, variants, VIEWS),
             "trained_rungs": worst_rung(points, draws, variants, TRAINED)}
    diffs = differences(points, draws, worst, variants)
    flagged = list(fh.USES_RECORD[type_])
    res = {"n_rows": int(len(y)), "n_items": int(len(set(d["item_id"].tolist()))), "n_clips": int(len(set(clip))),
           "variants": variants, "flagged_at_v30": flagged,
           "flag_rule": "uses r or n_frames/16 (n_frames/16 = 1.875 at v30, outside training): flagged on the v30 "
                        "and all-rungs cells",
           "cells": {c: {"n_rows": int(len(rows)), "n_clips": int(len(set(clip[rows].tolist())))}
                     for c, rows in cells.items()},
           "metrics": with_ci(points, draws),
           "worst_rung_ece": {pool: {v: (None if w is None else {k: x for k, x in w.items() if k != "_draws"})
                                     for v, w in ws.items()} for pool, ws in worst.items()},
           "differences": diffs, "murphy_forecast": MURPHY_FORECAST[type_], "e2_check": inp["e2_check"],
           "slope_info": inp["slope_info"]}
    res["evidence"] = evidence_block(type_, p, y, view, clip, ev, vidx, counts, variants)
    if type_ == "score":
        res["by_level"] = by_level(p, y, cells, defined, variants)
    log("%s: done, %.1f s" % (type_, time.time() - t0))
    return res


def evidence_block(type_, p, y, view, clip, ev, vidx, counts, variants):
    """(a) scope and (b) hit / miss cells at full_m and full_s, with cell sizes first; full_s coverage."""
    cells, sizes = {}, {}
    for v in DIAG_VIEWS:
        for sc in ("global", "local"):
            cells["scope|%s|%s" % (v, sc)] = np.where((view == v) & (ev["scope"] == sc))[0]
        if type_ != "score":
            for name, code in (("hit", 1), ("miss", 0)):
                cells["hitmiss|%s|%s" % (v, name)] = np.where((view == v) & (ev["hit"] == code))[0]
    for c, rows in cells.items():
        sizes[c] = {"n_rows": int(len(rows)), "n_clips": int(len(set(clip[rows].tolist())))}
    defined = {v: {c: bool(len(rows)) and bool(np.isfinite(p[v][rows]).all()) for c, rows in cells.items()}
               for v in variants}
    points, draws = point_and_draws(type_, p, y, cells, defined, vidx, counts, diag_metrics)
    out = {"cell_sizes": sizes, "metrics": with_ci(points, draws),
           "hit_rule": "hit = some t_rel_s of the row in [evidence_first - 1/fps, evidence_last + 1/fps], fps = the "
                       "clip's source frame rate (16-frame cache JSON); local items only",
           "fps_values": sorted(set(np.round(ev["fps"], 6).tolist()))}
    fs = view == "full_s"
    if fs.any():
        loc = fs & (ev["scope"] == "local")
        late = loc & (ev["span"][:, 0] - 1.0 / ev["fps"] > ev["last_frame_s"])
        out["full_s_coverage"] = {
            "last_frame_s": {"min": float(np.nanmin(ev["last_frame_s"][fs])),
                             "median": float(np.nanmedian(ev["last_frame_s"][fs])),
                             "max": float(np.nanmax(ev["last_frame_s"][fs]))},
            "local_items": int(loc.sum()), "local_items_starting_after_last_frame": int(late.sum()),
            "note": "full_s shows frames 0, 4, 8, 12 of 16, so its last frame is near 12 s: a local item whose "
                    "evidence starts after the clip's last full_s frame (+ 1/fps) always misses there"}
    return out


def by_level(p, y, cells, defined, variants):
    """Score: per variant, cell and answer level: n, log loss, mean p(true level), mean expected level."""
    out = {}
    for v in variants:
        out[v] = {}
        for c, rows in cells.items():
            if not defined[v][c]:
                out[v][c] = None
                continue
            pv, yc = p[v][rows], y[rows]
            e = et.expected_level(pv)
            out[v][c] = {}
            for lvl in range(pv.shape[1]):
                m = yc == lvl
                pt = pv[m, lvl]
                out[v][c][str(lvl)] = {"n": int(m.sum()),
                                       "log_loss": float(-np.log(np.clip(pt, et.EPS, 1.0)).mean()) if m.any() else None,
                                       "mean_p_true": float(pt.mean()) if m.any() else None,
                                       "mean_expected_level": float(e[m].mean()) if m.any() else None}
    return out


# ---------------------------------------------------------------- outputs

def save_preds(path, type_, inp):
    d, ev = inp["d"], inp["evidence"]
    rows = {"key": d["key"], "item_id": d["item_id"], "video_id": d["video_id"], "view": d["view"],
            "label": d["label"], "n_cand": d["n_cand"]}
    extra = {"scope": ev["scope"], "hit": ev["hit"], "evidence_span": ev["span"], "fps": ev["fps"]}
    return cm.save_probs(path, rows, inp["p"], extra)


def reliability_grid(stem, type_, inp):
    """One figure per type: variants as rows, rungs as columns; accuracy against mean confidence on the adaptive
    ECE's 10 equal-mass bins."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d, p = inp["d"], inp["p"]
    y, view = np.asarray(d["label"], dtype=int), np.asarray(d["view"])
    variants = list(fh.VARIANTS[type_])
    fig, axes = plt.subplots(len(variants), len(VIEWS), figsize=(2.1 * len(VIEWS) + 0.6, 2.0 * len(variants) + 0.6),
                             squeeze=False, sharex=True, sharey=True)
    for i, v in enumerate(variants):
        for j, rung in enumerate(VIEWS):
            ax = axes[i, j]
            ax.plot([0, 1], [0, 1], color=et.RULE, lw=1.0, ls="--")
            m = view == rung
            pv = p[v][m]
            if not m.any() or not np.isfinite(pv).all():
                ax.text(0.5, 0.5, "not defined", ha="center", va="center", fontsize=8, color=et.INK2)
            else:
                rs = et.row_scores(pv, y[m], type_)
                order = np.argsort(rs["conf"], kind="stable")
                b = bin_ids(len(order))
                nb = np.maximum(np.bincount(b, minlength=N_BINS), 1)
                xs = np.bincount(b, weights=rs["conf"][order], minlength=N_BINS) / nb
                ys = np.bincount(b, weights=rs["correct"][order], minlength=N_BINS) / nb
                ax.plot(xs, ys, color=et.SERIES, lw=1.6, marker="o", ms=3)
                flag = " +" if (rung == "v30" and v in fh.USES_RECORD[type_]) else ""
                ax.text(0.04, 0.96, "ECE %.3f%s" % (adaptive_ece(rs["conf"], rs["correct"]), flag),
                        transform=ax.transAxes, ha="left", va="top", fontsize=7, color=et.INK2)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.tick_params(labelsize=6, colors=et.INK2)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if i == 0:
                ax.set_title(rung, fontsize=8, color=et.INK)
            if j == 0:
                ax.set_ylabel(v, fontsize=8, color=et.INK)
    fig.suptitle("%s: reliability (accuracy vs confidence, 10 equal-mass bins; + = extrapolated record at v30)" % type_,
                 fontsize=9, color=et.INK)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / fig.get_figheight()))
    paths = [stem + ".png", stem + ".pdf"]
    fig.savefig(paths[0], dpi=110)
    fig.savefig(paths[1])
    plt.close(fig)
    return paths


def fmt(x, ci=None, nd=3):
    if x is None:
        return "NA"
    s = ("%." + str(nd) + "f") % x
    if ci and ci[0] is not None:
        s += (" [%." + str(nd) + "f, %." + str(nd) + "f]") % (ci[0], ci[1])
    return s


def tables_md(res):
    s = res["settings"]
    L = ["# film15 benchmark: frozen scoring (INTERFACE §7)", "",
         "- Gate: %s (tolerance %s; bundle %s...). Rows: run A %d, run B %d (expected %d each)." % (
             s["gate"]["status"], s["gate"]["tolerance"], s["gate"]["bundle"]["npz_sha256"][:12],
             res["rows"]["run_a"]["rows"], res["rows"]["run_b"]["rows"], res["rows"]["expected"]),
         "- Cells: v30 (30 frames), full_d (16), full_m (8), full_s (4), none (0); all = the 5 rungs pooled; "
         "trained = full_d, full_m, full_s, none pooled. Entries: point [95 %% CI], %d clip resamples (seed %d), "
         "paired across variants." % (s["n_boot"], s["seed"]),
         "- ECE = adaptive (top label, 10 equal-mass bins); bias = mean confidence - accuracy. NA = not defined "
         "(T_view has no temperature at v30). † = the head uses r or n_frames/16, which is 1.875 at v30 (outside "
         "training); those cells are also listed in the v30 section at the end.", ""]
    for t, e in res["types"].items():
        L += ["## %s: %d items, %d clips, %d rows" % (t, e["n_items"], e["n_clips"], e["n_rows"]), "",
              "E2_s3 = run B p_e2; recomputed softmax(cand_logp * tau) max |dp| %.2g." % e["e2_check"]["max_abs_diff"],
              ""]
        head = "| variant | " + " | ".join(CELLS) + " |"
        sep = "|---" * (len(CELLS) + 1) + "|"
        for k in TYPE_METRICS[t]:
            L += ["### %s" % k, "", head, sep]
            for v in e["variants"]:
                cells = []
                for c in CELLS:
                    m = e["metrics"][v][c]
                    mark = "†" if (v in e["flagged_at_v30"] and c in ("v30", "all_rungs")) else ""
                    cells.append("NA" if m is None else fmt(m[k]["point"], m[k]["ci95"]) + mark)
                L.append("| %s | %s |" % (v, " | ".join(cells)))
            L.append("")
        L += ["### worst-rung ECE (largest adaptive ECE over the rungs)", "",
              "| variant | over 5 rungs | rung | over 4 trained rungs | rung |", "|---|---|---|---|---|"]
        for v in e["variants"]:
            a, b = e["worst_rung_ece"]["all_rungs"][v], e["worst_rung_ece"]["trained_rungs"][v]
            L.append("| %s | %s | %s | %s | %s |" % (v, "NA" if a is None else fmt(a["point"], a["ci95"]),
                                                     "-" if a is None else a["rung"],
                                                     "NA" if b is None else fmt(b["point"], b["ci95"]),
                                                     "-" if b is None else b["rung"]))
        L += ["", "### Murphy decomposition (%s): UNC - RES + REL + residual = %s" % (
            e["murphy_forecast"], {"noul": "Brier", "choice": "top-label Brier", "score": "RPS"}[t]), "",
              "| variant | cell | UNC | RES | REL | binning residual | sum | score |", "|---|---|---|---|---|---|---|---|"]
        for v in e["variants"]:
            for c in CELLS:
                m = e["metrics"][v][c]
                if m is None:
                    continue
                u, r, l, z = (m[k]["point"] for k in MURPHY[:4])
                L.append("| %s | %s | %.4f | %.4f | %.4f | %+.5f | %.4f | %.4f |" % (
                    v, c, u, r, l, z, u - r + l + z, m["murphy_score"]["point"]))
        L += ["", "### differences (point [95 % CI], paired clip bootstrap)", ""]
        for k in ("log_loss", "ece", "accuracy", {"score": "rps"}.get(t, "brier")):
            L += ["#### %s" % k, "", "| difference | " + " | ".join(CELLS) + " |", sep]
            for name, block in e["differences"].items():
                cells = []
                for c in CELLS:
                    x = block[c]
                    cells.append("NA" if x is None or x[k]["point"] is None else
                                 ("%+.3f [%+.3f, %+.3f]" % (x[k]["point"], x[k]["ci95"][0], x[k]["ci95"][1])))
                L.append("| %s | %s |" % (name.replace("_minus_", " − "), " | ".join(cells)))
            L.append("")
        L += evidence_md(t, e)
        if t == "score":
            L += ["### Score by answer level (log loss / mean p(true level) / mean expected level)", ""]
            levels = sorted(e["by_level"]["raw"]["all_rungs"])
            for c in ("full_d", "all_rungs"):
                L += ["%s:" % c, "", "| variant | " + " | ".join("level %s (n %d)" % (lv, e["by_level"]["raw"][c][lv]
                                                                                     ["n"]) for lv in levels) + " |",
                      "|---" * (len(levels) + 1) + "|"]
                for v in e["variants"]:
                    bl = e["by_level"][v][c]
                    L.append("| %s | %s |" % (v, " | ".join(
                        "NA" if bl is None or bl[lv]["n"] == 0 else "%.3f / %.3f / %.2f" % (
                            bl[lv]["log_loss"], bl[lv]["mean_p_true"], bl[lv]["mean_expected_level"])
                        for lv in levels)))
                L.append("")
    L += ["## v30: heads that use r or n_frames/16 (reported separately)", "",
          "| type | variant | v30 accuracy | v30 log loss | v30 ECE | full_d log loss | trained-pool log loss |",
          "|---|---|---|---|---|---|---|"]
    for t, e in res["types"].items():
        for v in e["flagged_at_v30"]:
            a, f, tr = e["metrics"][v]["v30"], e["metrics"][v]["full_d"], e["metrics"][v]["trained_rungs"]
            L.append("| %s | %s | %s | %s | %s | %s | %s |" % (
                t, v, fmt(a["accuracy"]["point"], a["accuracy"]["ci95"]), fmt(a["log_loss"]["point"],
                                                                             a["log_loss"]["ci95"]),
                fmt(a["ece"]["point"], a["ece"]["ci95"]), fmt(f["log_loss"]["point"], f["log_loss"]["ci95"]),
                fmt(tr["log_loss"]["point"], tr["log_loss"]["ci95"])))
    return "\n".join(L) + "\n"


def evidence_md(t, e):
    ev = e["evidence"]
    L = ["### fixed-fps evidence diagnostic (full_m, full_s)", "", "Cell sizes (rows / clips):", "",
         "| cell | rows | clips |", "|---|---|---|"]
    for c, sz in ev["cell_sizes"].items():
        L.append("| %s | %d | %d |" % (c, sz["n_rows"], sz["n_clips"]))
    L += ["", "Hit rule: %s; fps values: %s." % (ev["hit_rule"], ", ".join("%g" % x for x in ev["fps_values"][:6]) +
                                                  (" ..." if len(ev["fps_values"]) > 6 else "")), ""]
    if "full_s_coverage" in ev:
        cv = ev["full_s_coverage"]
        L += ["full_s coverage: last frame at %.2f-%.2f s (median %.2f); %d of %d local items start after the clip's "
              "last full_s frame and always miss there. %s" % (
                  cv["last_frame_s"]["min"], cv["last_frame_s"]["max"], cv["last_frame_s"]["median"],
                  cv["local_items_starting_after_last_frame"], cv["local_items"], cv["note"]), ""]
    for k in DIAG_METRICS:
        cols = list(ev["cell_sizes"])
        L += ["#### %s" % k, "", "| variant | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for v in e["variants"]:
            L.append("| %s | %s |" % (v, " | ".join(
                "NA" if ev["metrics"][v][c] is None else fmt(ev["metrics"][v][c][k]["point"],
                                                             ev["metrics"][v][c][k]["ci95"]) for c in cols)))
        L.append("")
    return L


def write_incomplete(out, reports):
    os.makedirs(out, exist_ok=True)
    stale = [f for f in ("results.json", "tables.md") if os.path.exists(os.path.join(out, f))]
    obj = {"status": "INCOMPLETE", "expected_rows_per_run": reports[0]["expected"], "runs": reports,
           "stale_outputs_in_folder": stale, "created_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "note": "no benchmark table was produced (INTERFACE §6, §7)"}
    tmp = os.path.join(out, "INCOMPLETE.tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    os.replace(tmp, os.path.join(out, "INCOMPLETE"))


# ---------------------------------------------------------------- driver

def run(args, log):
    params, maps, gate = check_gate(args.gate)
    log("gate: PASS (%s), bundle %s..." % (gate["path"], gate["bundle"]["npz_sha256"][:12]))
    items = load_items(args.items)
    expected = expected_keys(items)
    if len(expected) != args.expected_rows:
        raise Stop(EXIT_ROWS, "the item files give %d (item, view) rows, not the expected %d" % (len(expected),
                                                                                              args.expected_rows))
    reps = []
    for name, rd in (("run_a", args.run_a), ("run_b", args.run_b)):
        rep, _ = coverage(name, rd, expected, items)
        reps.append(rep)
        log("%s: %d of %d rows, %d missing, %d unexpected" % (name, rep["rows"], rep["expected"], rep["missing"],
                                                               rep["unexpected"]))
    if any(r["unexpected"] for r in reps):
        raise Stop(EXIT_ROWS, "rows that are not expected: %s" % "; ".join(
            "%s %d (first %s)" % (r["run"], r["unexpected"], r["first_unexpected"][:3]) for r in reps if r["unexpected"]))
    if any(r["missing"] for r in reps):
        write_incomplete(args.out, reps)
        raise Stop(EXIT_INCOMPLETE, "INCOMPLETE: %s -> %s" % ("; ".join(
            "%s %d missing" % (r["run"], r["missing"]) for r in reps if r["missing"]), os.path.join(args.out,
                                                                                                   "INCOMPLETE")))
    inputs, load_info = load_inputs(args.run_a, args.run_b, items, params, maps, log)
    res = {"settings": {"run_a": os.path.abspath(args.run_a), "run_b": os.path.abspath(args.run_b),
                        "items": os.path.abspath(args.items), "gate": gate, "n_boot": args.n_boot, "seed": args.seed,
                        "views": list(VIEWS), "pools": {n: list(m) for n, m in POOLS}, "n_bins": N_BINS,
                        "variants": {t: list(fh.VARIANTS[t]) for t in fh.TYPES},
                        "variant_descriptions": fh.DESCRIPTION, "uses_record_or_n_frames": fh.USES_RECORD,
                        "definitions": __doc__, "host": socket.gethostname()},
           "rows": {"expected": len(expected), "run_a": reps[0], "run_b": reps[1]}, "types": {}}
    os.makedirs(args.out, exist_ok=True)
    figs, preds = [], []
    for t in fh.TYPES:
        res["types"][t] = evaluate_type(t, inputs[t], args.n_boot, args.seed, log)
        preds.append(save_preds(os.path.join(args.out, "preds_%s.npz" % t), t, inputs[t]))
        figs += reliability_grid(os.path.join(args.out, "reliability_%s" % t), t, inputs[t])
    res["v30_extrapolation"] = {t: {v: {c: res["types"][t]["metrics"][v][c] for c in ("v30", "full_d",
                                                                                      "trained_rungs", "all_rungs")}
                                    for v in fh.USES_RECORD[t]} for t in fh.TYPES}
    res["outputs"] = {"figures": [os.path.basename(x) for x in figs], "preds": [os.path.basename(x) for x in preds]}
    cm.write_json(os.path.join(args.out, "results.json"), res)
    with open(os.path.join(args.out, "tables.md.tmp"), "w") as f:
        f.write(tables_md(res))
    os.replace(os.path.join(args.out, "tables.md.tmp"), os.path.join(args.out, "tables.md"))
    if os.path.exists(os.path.join(args.out, "INCOMPLETE")):
        os.remove(os.path.join(args.out, "INCOMPLETE"))
    return res


def resolve(path):
    """A relative path names a place in film15_eval (this folder), as run_bench.resolve; an absolute one stays."""
    return path if os.path.isabs(path) else os.path.join(HERE, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run_a", required=True)
    ap.add_argument("--run_b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", default=DEFAULT_ITEMS)
    ap.add_argument("--gate", default=DEFAULT_GATE)
    ap.add_argument("--expected_rows", type=int, default=EXPECTED_ROWS)
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=BOOT_SEED)
    args = ap.parse_args(argv)
    for k in ("run_a", "run_b", "out", "items", "gate"):
        setattr(args, k, resolve(getattr(args, k)))
    t0 = time.time()

    def log(msg):
        print("[%7.1f s] %s" % (time.time() - t0, msg), flush=True)

    try:
        run(args, log)
    except Stop as e:
        log("STOP (exit %d): %s" % (e.code, e))
        return e.code
    log("wrote %s (results.json, tables.md, preds_*.npz, reliability_*)" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
