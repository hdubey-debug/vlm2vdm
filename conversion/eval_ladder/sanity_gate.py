"""Sanity gate of the film15 benchmark runs (INTERFACE §5): one GPU job (0.5 h, g node) before the eight shards. It
writes runs/sanity/gate.json after every check, the rows it scored in runs/sanity/<job>/, and exits 0 only if every
check passes (ops/launch_chain.sh starts the shards afterok on it).

  <tarsier python> sanity_gate.py [--out runs/sanity] [--items_files ...] [--check_only]

One model load: the frozen Tarsier2 (readout_typed.TypedReadout) for run A, then Experiment 2's adapter attached to
the same model (run_bench.load_adapter: model_exp2.Exp2Model, lora.load of the checkpoint, LoRA on, dropout off).
Checks, in this order:
  inputs          (CPU) the film15 items (run_bench.load_items; the INTERFACE §1 counts with the default files), both
                  frame caches of every clip (run_bench.check_caches), the checkpoint's sha256, Experiment 2's step 3
                  (run_bench.load_step3), the stored rows below (their item files must have the sha256 the stored run
                  recorded in its index) and the stored rows' frame caches
  option_ends     (tokenizer) every Choice item has an option-end token for each option (run_typed.option_end_problems
                  with readout_typed.TextIds; SPEC_ERRATA E6)
  regression_a    frozen: stored Experiment 1 rows (vcdm_typed/runs/mass_{nu,ch,sc}_20261129), N_PER_CELL per (type,
                  dataset, view) cell: Noul nextqa/videocon, Choice nextqa/perception_test, Score nextqa/perception_test
                  (counts), views full_d/full_m/full_s/none, chosen by sha256("film15|gate|exp1|<key>"): 16 per type.
                  Each through run_bench.readout_row (run A) on the stored row's positions of its own frame cache.
                  Pass: >= 10 rows per type, |cand_logp - stored| <= 0.375 everywhere, |s - stored| <= 0.375 (Noul)
  bench_a         frozen: the benchmark sample (below) through run_bench.process_row (run A); every row finite and
                  consistent (row_problems), Choice option-end states of shape [K, 2, hidden]
  adapter         Experiment 2's adapter attached (checkpoint sha256 checked in inputs)
  lora_off        the first 2 items per type of the sample x 5 views (30 rows) under lora.disabled, run A's call:
                  logits, h and option-end states bitwise equal (np.array_equal) to bench_a's frozen pass
  regression_b    LoRA on: stored Experiment 2 evaluation rows (vcdm_lora/runs/eval_train_20261130; items from
                  data/role_final_exp2.jsonl), the same cells and rule, sha256("film15|gate|exp2|<key>"), through
                  run_bench.readout_row (run B)
  bench_b         LoRA on: the benchmark sample through run_bench.process_row (run B); p_e2 finite, summing to 1
  peak_vram       torch.cuda.max_memory_reserved over the job <= 70 GiB (max allocated reported)
  projection      for each backbone, the largest projected shard wall time <= 0.75 h
  kept_mass       per backbone x type x view: median and minimum of kept_mass; fail only if, on a backbone, some
                  type's median at full_d is below 0.5
  bench_coverage  on each backbone, >= 8 items per type scored at all 5 views without a row problem
  frame_tokens    on each backbone, every sample item's n_visual_tokens are exactly proportional to the frames shown
                  (v30 : full_d : full_m : full_s : none = 30 : 16 : 8 : 4 : 0): the model saw all 30 frames at v30;
                  per-view medians reported
Benchmark sample: clips in order of sha256("film15|gate|clip|<clip_id>") until every type has >= 8 items, plus the
clip with the largest frames (n30 cache, height x width), all their items x the 5 views. The regression passes come
first on each backbone, so the timed sample rows run warm.
Projection (wall clock): load_s + n_items(shard) x sum over the 5 views of row_s(view) + n_clips(shard) x prep_s, for
the four shards of run_bench's partition; row_s(view) = mean seconds of process_row without input preparation on that
backbone; prep_s = mean seconds per sample clip reading its two caches and building its four vision inputs in bench_a
(cold reads; used for both backbones); load_s = the model load (run B: plus the adapter). Rows per second per view and
backbone = 1 / row_s(view).
--check_only (CPU): inputs, option ends, the selection of every gate row and a dry walk of all of them
(run_bench.DryScorer; frames by header only); nothing is written.
"""
import argparse
import collections
import hashlib
import json
import os
import socket
import sys
import time
import traceback

sys.dont_write_bytecode = True          # never write bytecode into ../vcdm_typed, ../vcdm_lora or ../vlm2vcdm
import numpy as np  # noqa: E402

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)
import run_bench as rb  # noqa: E402
import views_bench  # noqa: E402
import readout_typed  # noqa: E402  (vcdm_typed, read-only; on sys.path through run_bench)
import run_typed  # noqa: E402
from vlm2vcdm import frames as m2frames  # noqa: E402

TYPES = rb.TYPES
VIEWS = views_bench.VIEW_NAMES
OUT = os.path.join("runs", "sanity")
TOL = 0.375                      # whole bf16 steps (INTERFACE §5)
PEAK_RESERVED_MAX_GIB = 70.0
SHARD_MAX_H = 0.75
KEPT_MASS_MIN_MEDIAN = 0.5
MIN_ITEMS_PER_TYPE = 8
MIN_STORED_PER_TYPE = 10
MIN_LORA_OFF_ROWS = 10
N_PER_CELL = 2
N_LORA_OFF_ITEMS = 2             # per type
CELLS = {"noul": ("nextqa", "videocon"), "choice": ("nextqa", "perception_test"),
         "score": ("nextqa", "perception_test")}
STORES = {
    "exp1": {"runs": [os.path.join(rb.TYPED_DIR, "runs", r)
                      for r in ("mass_nu_20261129", "mass_ch_20261129", "mass_sc_20261129")],
             "items_root": rb.TYPED_DIR, "role_lines": False, "salt": "film15|gate|exp1"},
    "exp2": {"runs": [os.path.join(rb.LORA_DIR, "runs", "eval_train_20261130")],
             "items_root": rb.LORA_DIR, "role_lines": True, "salt": "film15|gate|exp2"},
}


def h64(text):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def write_jsonl(path, lines):
    with open(path + ".tmp", "w") as f:
        for x in lines:
            f.write(json.dumps(x) + "\n")
    os.replace(path + ".tmp", path)


# ---------------------------------------------------------------- stored rows (regression)

def read_items_file(path, role_lines):
    """{item_id: item} of an item file (role_lines: each line holds its item under "item", as Experiment 2's role files)."""
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                x = json.loads(line)
                it = x["item"] if role_lines else x
                out[it["item_id"]] = it
    return out


def select_stored(store, n_per_cell=None):
    """[{key, type, dataset, view, item, jsonl}]: n_per_cell rows per (type, dataset, view) cell of the store's planned
    rows, by sha256 of "<salt>|<key>"; every items file must have the sha256 the run recorded."""
    n_per_cell = N_PER_CELL if n_per_cell is None else n_per_cell
    cand, files = collections.defaultdict(list), {}
    for run in store["runs"]:
        names = sorted(n for n in os.listdir(run) if n.endswith("_index.json"))
        if not names:
            raise RuntimeError("%s: no shard index" % run)
        for name in names:
            with open(os.path.join(run, name)) as f:
                idx = json.load(f)
            items = {}
            for rel, sha in idx["items_files"]:
                path = os.path.join(store["items_root"], rel)
                if path not in files:
                    got = run_typed.file_sha256(path)
                    if got != sha:
                        raise RuntimeError("%s has sha256 %s; the stored run recorded %s" % (path, got, sha))
                    files[path] = read_items_file(path, store["role_lines"])
                items.update(files[path])
            jsonl = os.path.join(run, name[:-len("_index.json")] + ".jsonl")
            for iid, view in idx["rows"]:
                it = items[iid]
                if view in views_bench.EXP1_VIEWS and it["dataset"] in CELLS[it["type"]]:
                    key = "%s|%s" % (iid, view)
                    cand[(it["type"], it["dataset"], view)].append((h64("%s|%s" % (store["salt"], key)), key, jsonl, it))
    out = []
    for t in TYPES:
        for ds in CELLS[t]:
            for v in views_bench.EXP1_VIEWS:
                for _, key, jsonl, it in sorted(cand[(t, ds, v)], key=lambda x: (x[0], x[1]))[:n_per_cell]:
                    out.append({"key": key, "type": t, "dataset": ds, "view": v, "item": it, "jsonl": jsonl})
    return out


def stored_rows(store):
    """The store's gate rows with their stored lines, in (frames_path, key) order (each frame cache read once)."""
    sel = select_stored(store)
    want = collections.defaultdict(set)
    for s in sel:
        want[s["jsonl"]].add(s["key"])
    found = {}
    for path in sorted(want):
        with open(path) as f:
            for line in f:
                k = line[9:line.index('"', 9)] if line.startswith('{"key": "') else None
                if k in want[path]:
                    if k in found:
                        raise RuntimeError("%s: key %s written twice" % (path, k))
                    found[k] = json.loads(line)
    missing = sorted(s["key"] for s in sel if s["key"] not in found)
    if missing:
        raise RuntimeError("%d stored rows not found, e.g. %s" % (len(missing), missing[:3]))
    rows = []
    for s in sel:
        line = found[s["key"]]
        if line["item_id"] != s["item"]["item_id"] or line["view"] != s["view"] \
                or line["candidates"] != s["item"]["candidates"]:
            raise RuntimeError("%s: the stored line does not match its item" % s["key"])
        rows.append(dict(s, line=line))
    return sorted(rows, key=lambda r: (r["item"]["frames_path"], r["key"]))


def frame_reader(load):
    """frames_of(npy path) -> frame array, keeping the last cache read (the rows come in frames_path order)."""
    cache = {}

    def frames_of(path):
        if path not in cache:
            cache.clear()
            cache[path] = load(path)
        return cache[path]
    return frames_of


def header_frames(path):
    """Check mode: a zero array of the cache's shape (header only, nothing read)."""
    return np.broadcast_to(np.zeros((), dtype=np.uint8), np.load(path, mmap_mode="r").shape)


def check_regression(scorer, run, rows, frames_of):
    """(result, scored rows): every stored row through run_bench.readout_row against its stored cand_logp and s."""
    out = []
    for r in rows:
        item, line = r["item"], r["line"]
        pos = [int(p) for p in line["positions"]]
        vis = scorer.vision(frames_of(item["frames_path"])[pos]) if pos else None
        ro = rb.readout_row(scorer, run, item, vis)[5]
        got = np.asarray(ro["cand_logp"], dtype=np.float64)
        want = np.asarray(line["cand_logp"], dtype=np.float64)
        d = float(np.max(np.abs(got - want))) if got.shape == want.shape else float("inf")
        ds = None if item["type"] != "noul" else abs(float(ro["s"]) - float(line["s"]))
        out.append({"key": r["key"], "type": r["type"], "dataset": r["dataset"], "view": r["view"],
                    "cand_logp": ro["cand_logp"], "stored_cand_logp": line["cand_logp"], "s": ro["s"],
                    "stored_s": line["s"], "kept_mass": ro["kept_mass"], "stored_kept_mass": line["kept_mass"],
                    "max_abs_delta": d, "abs_delta_s": ds, "exactly_equal": bool(np.array_equal(got, want))})
    per_type = {}
    for t in TYPES:
        rs = [x for x in out if x["type"] == t]
        ss = [x["abs_delta_s"] for x in rs if x["abs_delta_s"] is not None]
        per_type[t] = {"n_rows": len(rs), "max_abs_delta": max([x["max_abs_delta"] for x in rs]) if rs else None,
                       "max_abs_delta_s": max(ss) if ss else None,
                       "share_exactly_equal": float(np.mean([x["exactly_equal"] for x in rs])) if rs else None}
    ok = all(per_type[t]["n_rows"] >= MIN_STORED_PER_TYPE for t in TYPES) and all(
        x["max_abs_delta"] <= TOL and (x["abs_delta_s"] is None or x["abs_delta_s"] <= TOL) for x in out)
    return {"pass": bool(ok), "threshold": TOL, "min_rows_per_type": MIN_STORED_PER_TYPE, "n_rows": len(out),
            "per_type": per_type}, out


# ---------------------------------------------------------------- the benchmark sample

def frame_area(video_id):
    shape = np.load(views_bench.cache_paths(video_id)["n30"], mmap_mode="r").shape
    return int(shape[1]) * int(shape[2])


def bench_sample(items):
    """(clips, the largest clip, work): clips by sha256 until every type has MIN_ITEMS_PER_TYPE items, plus the clip
    with the largest frames; all their items (by item_id) x the 5 views in plan order."""
    by_clip = collections.defaultdict(list)
    for it in items:
        by_clip[it["video_id"]].append(it)
    clips, have = [], collections.Counter()
    for c in sorted(by_clip, key=lambda c: (h64("film15|gate|clip|%s" % c), c)):
        if all(have[t] >= MIN_ITEMS_PER_TYPE for t in TYPES):
            break
        clips.append(c)
        have.update(it["type"] for it in by_clip[c])
    big = max(sorted(by_clip), key=frame_area)
    if big not in clips:
        clips.append(big)
    work = [dict(v, item=it) for c in clips for it in sorted(by_clip[c], key=lambda it: it["item_id"])
            for v in views_bench.item_views(it)]
    return clips, big, work


def lora_off_keys(work):
    """Row keys of the first N_LORA_OFF_ITEMS items per type of the sample, at every view."""
    first = collections.defaultdict(list)
    for w in work:
        it = w["item"]
        if it["item_id"] not in first[it["type"]] and len(first[it["type"]]) < N_LORA_OFF_ITEMS:
            first[it["type"]].append(it["item_id"])
    ids = {i for t in first for i in first[t]}
    return {run_typed.row_key(w) for w in work if w["item"]["item_id"] in ids}


def row_problems(line, h, h_opt, row_shape, run):
    """[problem] of one scored benchmark row."""
    key, k, bad = line["key"], len(line["candidates"]), []
    lp = np.asarray(line["cand_logp"], dtype=np.float64)
    if lp.shape != (k,) or not np.all(np.isfinite(lp)):
        bad.append("%s: cand_logp %r" % (key, line["cand_logp"]))
    if not 0.0 < line["kept_mass"] <= 1.0 + 1e-9:
        bad.append("%s: kept_mass %r" % (key, line["kept_mass"]))
    if not (np.isfinite(line["entropy_full"]) and line["entropy_full"] >= 0.0):
        bad.append("%s: entropy_full %r" % (key, line["entropy_full"]))
    n = len(line["positions"])
    if len(line["t_rel_s"]) != n or line["record"]["n_frames"] != n or len(line["r"]) != 4:
        bad.append("%s: positions, t_rel_s, record and r disagree" % key)
    if (line["type"] == "noul") != (line["s"] is not None):
        bad.append("%s: s %r" % (key, line["s"]))
    if h is None or tuple(h.shape) != tuple(row_shape):
        bad.append("%s: answer-position states of shape %s" % (key, None if h is None else tuple(h.shape)))
    if run == "a":
        want = (k,) + tuple(row_shape) if line["type"] == "choice" else None
        got = None if h_opt is None else tuple(h_opt.shape)
        if got != want:
            bad.append("%s: option-end states of shape %s, expected %s" % (key, got, want))
    else:
        p = np.asarray(line.get("p_e2"), dtype=np.float64)
        if p.shape != (k,) or not np.all(np.isfinite(p)) or abs(float(p.sum()) - 1.0) > 1e-9:
            bad.append("%s: p_e2 %r" % (key, line.get("p_e2")))
    return bad


def bench_pass(scorer, run, work, step3=None, keep=()):
    """Every sample row through run_bench.process_row. Returns lines, problems, keys with a problem, row seconds per
    view, preparation seconds per clip, and (logits, h, option-end states) of the rows in keep."""
    state = rb.ClipState()
    lines, bad, bad_keys, kept = [], [], set(), {}
    row_s, prep = collections.defaultdict(list), collections.defaultdict(float)
    for w in work:
        line, logits, h, h_opt, _, timing = rb.process_row(scorer, run, w, state, step3)
        p = row_problems(line, h, h_opt, scorer.row_shape, run)
        if p:
            bad.extend(p)
            bad_keys.add(line["key"])
        row_s[w["view"]].append(timing["row_s"])
        prep[w["item"]["video_id"]] += timing["prep_s"]
        if line["key"] in keep:
            kept[line["key"]] = (logits, h, h_opt)
        lines.append(line)
    return {"lines": lines, "problems": bad, "bad_keys": bad_keys, "row_s": dict(row_s), "prep": dict(prep),
            "kept": kept}


def bench_result(res, n_planned):
    return {"pass": not res["problems"] and len(res["lines"]) == n_planned, "n_rows": len(res["lines"]),
            "n_planned": n_planned, "n_problems": len(res["problems"]), "problems": res["problems"][:20],
            "row_s": {v: float(np.mean(x)) for v, x in sorted(res["row_s"].items())},
            "prep_s_per_clip": float(np.mean(list(res["prep"].values()))) if res["prep"] else None}


def check_lora_off(scorer, lora_off, work, kept):
    """(result, rows): the kept rows again under lora_off(), run A's call, against the frozen outputs, bitwise."""
    out, state = [], rb.ClipState()
    with lora_off():
        for w in work:
            key = run_typed.row_key(w)
            if key not in kept:
                continue
            _, logits, h, h_opt, _, _ = rb.process_row(scorer, "a", w, state, None)
            f_logits, f_h, f_opt = kept[key]
            same_opt = (h_opt is None and f_opt is None) or (
                h_opt is not None and f_opt is not None and bool(np.array_equal(h_opt, f_opt)))
            out.append({"key": key, "type": w["item"]["type"], "view": w["view"],
                        "logits_equal": bool(np.array_equal(logits, f_logits)), "h_equal": bool(np.array_equal(h, f_h)),
                        "option_end_equal": bool(same_opt),
                        "max_abs_logit_delta": float(np.max(np.abs(np.asarray(logits, np.float64) - f_logits)))})
    n_eq = sum(x["logits_equal"] and x["h_equal"] and x["option_end_equal"] for x in out)
    return {"pass": len(out) >= MIN_LORA_OFF_ROWS and n_eq == len(out), "n_rows": len(out), "n_bitwise_equal": n_eq,
            "min_rows": MIN_LORA_OFF_ROWS,
            "max_abs_logit_delta": max([x["max_abs_logit_delta"] for x in out]) if out else None}, out


# ---------------------------------------------------------------- projection, kept mass, coverage (pure)

def shard_layout(items, nshards=None):
    nshards = rb.NSHARDS if nshards is None else nshards
    part = rb.clip_shards(items, nshards)
    out = []
    for s in range(nshards):
        mine = [it for it in items if part[it["video_id"]] == s]
        out.append({"shard": s, "n_items": len(mine), "n_clips": len({it["video_id"] for it in mine})})
    return out


def project(row_s, prep_s_per_clip, load_s, layout):
    """Projected wall time of each shard: load_s + n_items x sum over the 5 views of row_s + n_clips x prep."""
    per_item = sum(float(row_s[v]) for v in VIEWS)
    shards = [dict(x, projected_h=(load_s + x["n_items"] * per_item + x["n_clips"] * prep_s_per_clip) / 3600.0)
              for x in layout]
    return {"row_s": {v: float(row_s[v]) for v in VIEWS},
            "rows_per_s": {v: (1.0 / float(row_s[v]) if row_s[v] > 0 else None) for v in VIEWS},
            "s_per_item": per_item, "prep_s_per_clip": prep_s_per_clip, "load_s": load_s, "shards": shards,
            "max_h": max(x["projected_h"] for x in shards)}


def kept_mass_table(lines):
    out = {}
    for t in TYPES:
        out[t] = {}
        for v in VIEWS:
            km = [x["kept_mass"] for x in lines if x["type"] == t and x["view"] == v]
            out[t][v] = {"n": len(km), "median": float(np.median(km)) if km else None,
                         "min": float(min(km)) if km else None}
    return out


def kept_mass_ok(table):
    return all(table[t]["full_d"]["median"] is not None and table[t]["full_d"]["median"] >= KEPT_MASS_MIN_MEDIAN
               for t in TYPES)


def frame_token_check(lines):
    """The model saw every frame of every view: per item, n_visual_tokens(view) x 16 == n_visual_tokens(full_d) x
    frames(view) exactly (30 : 16 : 8 : 4 : 0; consecutive frames share one temporal patch and every frame of a clip is
    resized alike), with full_d > 0. A processor that subsampled or shrank the 30 frames of v30 would break it."""
    frames = {v: len(p) for v, _, p, _ in views_bench.plan()}
    by_item = collections.defaultdict(dict)
    for x in lines:
        by_item[x["item_id"]][x["view"]] = int(x["n_visual_tokens"])
    bad = []
    for iid, n in sorted(by_item.items()):
        if set(n) != set(VIEWS) or n["full_d"] <= 0 or any(
                n[v] * frames["full_d"] != n["full_d"] * frames[v] for v in VIEWS):
            bad.append("%s: %s" % (iid, json.dumps(n, sort_keys=True)))
    med = {}
    for v in VIEWS:
        vals = [n[v] for n in by_item.values() if v in n]
        med[v] = float(np.median(vals)) if vals else None
    return {"pass": bool(by_item) and not bad, "n_items": len(by_item), "median_visual_tokens": med,
            "frames": frames, "n_bad": len(bad), "bad": bad[:20]}


def coverage(lines, bad_keys):
    """{type: items scored at all 5 views without a row problem}."""
    views, types = collections.defaultdict(set), {}
    for x in lines:
        if x["key"] not in bad_keys:
            views[x["item_id"]].add(x["view"])
            types[x["item_id"]] = x["type"]
    full = collections.Counter(types[i] for i, vs in views.items() if vs == set(VIEWS))
    return {t: full[t] for t in TYPES}


PARTS = (("inputs", "inputs"), ("option_ends", "option_ends"),
         ("regression_a", "regression_a_exp1_le_%g" % TOL), ("bench_a", "bench_a_rows_valid"),
         ("adapter", "adapter_loaded"), ("lora_off", "lora_off_bitwise_equal_frozen"),
         ("regression_b", "regression_b_exp2_le_%g" % TOL), ("bench_b", "bench_b_rows_valid"),
         ("peak_vram", "peak_reserved_le_%g_GiB" % PEAK_RESERVED_MAX_GIB),
         ("projection", "projected_max_shard_le_%g_h" % SHARD_MAX_H),
         ("kept_mass", "kept_mass_full_d_median_ge_%g" % KEPT_MASS_MIN_MEDIAN),
         ("bench_coverage", "bench_%d_items_per_type_x_%d_views" % (MIN_ITEMS_PER_TYPE, len(VIEWS))),
         ("frame_tokens", "visual_tokens_proportional_to_frames"))


def verdict(checks):
    parts = {label: bool(checks.get(name, {}).get("pass")) for name, label in PARTS}
    return parts, all(parts.values())


# ---------------------------------------------------------------- the GPU side

class TorchBackend:
    """The frozen model, Experiment 2's adapter on the same model, the tokenizer and CUDA memory peaks."""

    def text_ids(self):
        return readout_typed.TextIds()

    def frames(self, path):
        return m2frames.load_frames(path)[0]

    def load(self):
        t0 = time.perf_counter()
        scorer = readout_typed.TypedReadout()
        return scorer, time.perf_counter() - t0

    def attach(self, scorer):
        """(lora_off context factory, adapter info, seconds)."""
        import lora
        t0 = time.perf_counter()
        em, info = rb.load_adapter(scorer)
        return (lambda: lora.disabled(em.layers)), info, time.perf_counter() - t0

    def peak_gib(self):
        import torch
        return {"allocated": torch.cuda.max_memory_allocated() / 2.0 ** 30,
                "reserved": torch.cuda.max_memory_reserved() / 2.0 ** 30}


# ---------------------------------------------------------------- command line

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--out", default=OUT, help="gate folder (relative to this folder); gate.json and <job>/ go there")
    ap.add_argument("--items_files", nargs="+", default=None, help="items JSONL files (default: the three film15 files)")
    ap.add_argument("--check_only", action="store_true", help="CPU checks and dry walks only; writes nothing")
    return ap.parse_args(argv)


def main(argv=None, backend=None):
    args = parse_args(argv)
    backend = backend or TorchBackend()
    out_dir = rb.resolve(args.out)
    job = os.environ.get("SLURM_JOB_ID")
    tag = ("job%s" % job) if job else ("pid%d_%s" % (os.getpid(), time.strftime("%Y%m%dT%H%M%S")))
    rows_dir = os.path.join(out_dir, tag)
    t_start = time.time()
    report = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": socket.gethostname(), "slurm_job_id": job,
              "check_only": bool(args.check_only), "rows_dir": None if args.check_only else rb.shown(rows_dir),
              "thresholds": {"regression_max_abs_delta": TOL, "min_stored_rows_per_type": MIN_STORED_PER_TYPE,
                             "min_lora_off_rows": MIN_LORA_OFF_ROWS, "min_items_per_type": MIN_ITEMS_PER_TYPE,
                             "peak_reserved_max_gib": PEAK_RESERVED_MAX_GIB, "shard_max_h": SHARD_MAX_H,
                             "kept_mass_min_median_full_d": KEPT_MASS_MIN_MEDIAN, "source": "INTERFACE.md §5"},
              "checks": {}, "errors": {}}
    if not args.check_only:
        os.makedirs(rows_dir, exist_ok=True)

    def save():
        report["wall_s"] = round(time.time() - t_start, 1)
        if not args.check_only:
            run_typed.write_json(os.path.join(out_dir, "gate.json"), report)

    def run_check(name, fn):
        t0 = time.time()
        try:
            res = fn()
        except (Exception, SystemExit):        # run_bench's input checks stop with SystemExit: a failed check here
            report["errors"][name] = traceback.format_exc()
            print("%s: ERROR\n%s" % (name, report["errors"][name]), file=sys.stderr, flush=True)
            res = {"pass": False}
        res["seconds"] = round(time.time() - t0, 1)
        report["checks"][name] = res
        print("%s %s: %s (%.1f s)" % (time.strftime("%H:%M:%S"), name, "pass" if res["pass"] else "FAIL",
                                      res["seconds"]), file=sys.stderr, flush=True)
        save()
        return res

    def dump(name, lines):
        if not args.check_only:
            write_jsonl(os.path.join(rows_dir, name + ".jsonl"), lines)

    ctx = {}

    def inputs():
        strict = args.items_files is None
        paths = [rb.resolve(p) for p in (rb.ITEMS_FILES if strict else args.items_files)]
        items = rb.load_items(paths)
        counts = rb.type_counts(items)
        bad_counts = strict and counts != rb.EXPECTED_COUNTS
        bad = rb.check_caches(it["video_id"] for it in items)
        ckpt = rb.check_checkpoint()
        step3 = rb.load_step3()
        stored = {name: stored_rows(STORES[name]) for name in ("exp1", "exp2")}
        no_frames = sorted({r["item"]["frames_path"] for rows in stored.values() for r in rows
                            if not (os.path.exists(r["item"]["frames_path"])
                                    and os.path.exists(m2frames.meta_path(r["item"]["frames_path"])))})
        ctx.update(items=items, step3=step3, stored=stored, layout=shard_layout(items))
        res = {"items_files": [[rb.shown(p), run_typed.file_sha256(p)] for p in paths], "item_counts": counts,
               "expected_counts": rb.EXPECTED_COUNTS if strict else None, "n_cache_problems": len(bad),
               "cache_problems": bad[:20], "checkpoint": ckpt,
               "step3": {"results": step3["results"], "sha256": step3["sha256"], "form": step3["form"],
                         "types": step3["types"]},
               "stored": {name: {"n_rows": len(rows), "per_type": dict(collections.Counter(r["type"] for r in rows)),
                                 "runs": [rb.shown(r) for r in STORES[name]["runs"]], "salt": STORES[name]["salt"]}
                          for name, rows in stored.items()},
               "stored_frames_missing": no_frames[:20], "layout": ctx["layout"]}
        if not bad:
            clips, big, work = bench_sample(items)
            ctx.update(work=work, lora_keys=lora_off_keys(work))
            res["sample"] = {"clips": clips, "largest_clip": big, "largest_area": frame_area(big),
                             "items_per_type": rb.type_counts({w["item"]["item_id"]: w["item"]
                                                               for w in work}.values()),
                             "n_rows": len(work), "lora_off_rows": len(ctx["lora_keys"])}
        res["pass"] = bool(not bad_counts and not bad and not no_frames)
        return res

    def option_ends():
        text = backend.text_ids()
        bad = run_typed.option_end_problems(ctx["items"], text.option_ends)
        return {"pass": not bad, "choice_items": sum(it["type"] == "choice" for it in ctx["items"]),
                "n_not_found": len(bad), "not_found": [[i, str(e)] for i, e in bad][:20]}

    run_check("inputs", inputs)
    run_check("option_ends", option_ends)

    if args.check_only:
        def dry():
            scorer, frames_of = rb.DryScorer(), frame_reader(header_frames)
            n = {}
            for name, run in (("exp1", "a"), ("exp2", "b")):
                for r in ctx["stored"][name]:
                    pos = [int(p) for p in r["line"]["positions"]]
                    vis = scorer.vision(frames_of(r["item"]["frames_path"])[pos]) if pos else None
                    rb.readout_row(scorer, run, r["item"], vis)
                n[name] = len(ctx["stored"][name])
            return {"pass": True, "stored_rows": n, "bench_a": rb.dry_walk(ctx["work"], "a"),
                    "bench_b": rb.dry_walk(ctx["work"], "b", ctx["step3"])}
        run_check("dry_walk", dry)
        ok = all(report["checks"][k]["pass"] for k in ("inputs", "option_ends", "dry_walk"))
        print(json.dumps({k: v for k, v in report["checks"].items()}, indent=1, default=str))
        print("CHECK_ONLY %s" % ("OK" if ok else "FAIL"), flush=True)
        return 0 if ok else 1

    try:
        scorer, load_s = backend.load()
        report["load_s"] = round(load_s, 1)
        report["run_info"] = {k: v for k, v in scorer.run_info().items()
                              if k in ("host", "gpu", "cuda_visible_devices", "torch", "transformers")}
    except Exception:
        report["errors"]["load"] = traceback.format_exc()
        print("model load: ERROR\n%s" % report["errors"]["load"], file=sys.stderr, flush=True)
        scorer, load_s = None, None
    if scorer is not None:
        frames_of = frame_reader(backend.frames)

        def regression(name, run):
            def fn():
                res, rows = check_regression(scorer, run, ctx["stored"][name], frames_of)
                dump("regression_" + run, rows)
                return res
            return fn

        def bench(run):
            def fn():
                res = bench_pass(scorer, run, ctx["work"], ctx["step3"] if run == "b" else None,
                                 keep=ctx["lora_keys"] if run == "a" else ())
                ctx[run] = res
                dump("bench_" + run, res["lines"])
                return bench_result(res, len(ctx["work"]))
            return fn

        def adapter():
            lora_off, info, attach_s = backend.attach(scorer)
            ctx.update(lora_off=lora_off, attach_s=attach_s)
            return {"pass": True, "attach_s": round(attach_s, 1), "info": info}

        def lora_off():
            res, rows = check_lora_off(scorer, ctx["lora_off"], ctx["work"], ctx["a"]["kept"])
            dump("lora_off", rows)
            return res

        def peak_vram():
            peak = backend.peak_gib()
            return {"pass": peak["reserved"] <= PEAK_RESERVED_MAX_GIB, "peak_gib": peak,
                    "max_gib": PEAK_RESERVED_MAX_GIB}

        def projection():
            prep = float(np.mean(list(ctx["a"]["prep"].values())))
            out = {}
            for run, load in (("a", load_s), ("b", load_s + ctx["attach_s"])):
                out[run] = project({v: float(np.mean(x)) for v, x in ctx[run]["row_s"].items()}, prep, load,
                                   ctx["layout"])
            return {"pass": all(out[r]["max_h"] <= SHARD_MAX_H for r in out), "max_h": SHARD_MAX_H, "runs": out}

        def kept_mass():
            tables = {run: kept_mass_table(ctx[run]["lines"]) for run in ("a", "b")}
            return {"pass": all(kept_mass_ok(t) for t in tables.values()), "min_median_full_d": KEPT_MASS_MIN_MEDIAN,
                    "runs": tables}

        def bench_coverage():
            cov = {run: coverage(ctx[run]["lines"], ctx[run]["bad_keys"]) for run in ("a", "b")}
            return {"pass": all(cov[r][t] >= MIN_ITEMS_PER_TYPE for r in cov for t in TYPES),
                    "min_items_per_type": MIN_ITEMS_PER_TYPE, "items_at_all_views": cov}

        def frame_tokens():
            res = {run: frame_token_check(ctx[run]["lines"]) for run in ("a", "b")}
            return {"pass": all(r["pass"] for r in res.values()), "runs": res}

        for name, fn in (("regression_a", regression("exp1", "a")), ("bench_a", bench("a")), ("adapter", adapter),
                         ("lora_off", lora_off), ("regression_b", regression("exp2", "b")), ("bench_b", bench("b")),
                         ("peak_vram", peak_vram), ("projection", projection), ("kept_mass", kept_mass),
                         ("bench_coverage", bench_coverage), ("frame_tokens", frame_tokens)):
            run_check(name, fn)
    parts, ok = verdict(report["checks"])
    report["pass_parts"] = parts
    report["pass"] = ok
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    save()
    print("GATE %s: %s" % ("PASS" if ok else "FAIL", json.dumps(parts)), flush=True)
    proj = report["checks"].get("projection", {}).get("runs")
    if proj:
        print("projected max shard: run A %.3f h, run B %.3f h (limit %g h)" % (
            proj["a"]["max_h"], proj["b"]["max_h"], SHARD_MAX_H), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
