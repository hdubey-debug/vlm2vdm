"""Film15 benchmark readout on one GPU shard (INTERFACE §4): run A = frozen Tarsier2-7B with Experiment 1's readout,
run B = the Experiment 2 LoRA with Experiment 2's evaluation readout. Resumable, skip-existing and append-only.

  <tarsier python> run_bench.py --run {a,b} --shard i --n_shards 4 --out runs/run_<a|b> [--flush_every 16]
                                [--stop_after N] [--check_only]

Items: data/items_{noul,choice,score}_film15_bench.jsonl (INTERFACE §1: vcdm_typed SPEC §1 schema, dataset film15,
split bench, video_id = clip_id, extra key "bench"). Each item passes build_items.validate_item and
run_typed.validate_item on a copy with dataset nextqa, split test and no "bench" (erratum E2: both predate film15),
item ids are unique, and with the default files the counts must be the interface's (noul 1,914, choice 1,507,
score 839).
Views: views_bench (v30, full_d, full_m, full_s, none): all five for every item, so 21,300 rows per run.
Shards (PARTITION_RULE): whole clips, so all five views of an item, and every item of a clip, are in one shard (each
cache is read and each vision input built once per clip); clips go greedily to the shard whose per-type item counts stay
the most even, so the four shards have the same type mix. Within a shard: items in (video_id, item_id) order, each
item's views in plan order.

One pass (process_row, which sanity_gate.py also calls): the clip's caches (views_bench.load_cache), the vision input
of the view (TarsierReadout.vision of the frames at its positions, cached per clip), then readout_row:
readout_typed.build_prompt, readout_typed.assistant_prefill (Score: "Answer: ", SPEC_ERRATA E9),
TypedReadout.forward_typed (Experiment 1's model call) and readout_typed.candidate_readout (float64 log-softmax over
the full vocabulary). The readout is imported, never re-implemented.
  run A  readout_typed.TypedReadout(), frozen; Choice spans given, so forward_typed also returns the option-end states
         (SPEC §5, SPEC_ERRATA E6); h and optend stores exactly as run_typed.py. Before any GPU work every Choice item of
         the shard is located with the tokenizer alone (run_typed.precheck; exit 7 if an option has no option-end token).
  run B  Experiment 2's evaluation model, built as eval_rows_exp2.main builds it: torch.load of
         vcdm_lora/checkpoints/train_20261130/ckpt_row17500.pt (sha256 checked first), model_exp2.load() (TypedReadout,
         lora.wrap of the 28 decoder layers, freeze_base, checkpointing), lora.load of its adapter
         (eval_rows_exp2.lora_payload), LoRA on, dropout off. forward_typed with spans None (Exp 2's eval readout).
         No hidden states are stored (h_row and optend_row are null; no _h.npy or _optend.npy).
New fields, computed after the readout from the same logits, so every existing field is unchanged:
  entropy_full  -sum p log p over the full vocabulary at the answer position (Milestone 2's float64 log-softmax), nats
  prompt        the user-turn text of build_prompt (a Score pass's assistant turn starts with "Answer: ", in the run info)
  t_rel_s       seconds from the clip start of the frames shown ([] for none), from the cache JSON
  p_e2          run B only: Experiment 2's step 3 in candidate order, p = softmax(cand_logp * tau_type) with tau = 1/T of
                types.<type>.E2_s3_fit in vcdm_lora/results/eval_exp2/eval_train_20261130/results.json, the form of its
                settings.readings.step3_form (Noul: sigmoid(s/T); Choice and Score: categorical z_i/T); the arithmetic
                of heads_typed.apply_step3 + heads_typed.probs in the choice form (step3_probs; tests: bitwise
                equal to exp2_common.readout_T_probs)
Outputs in <out>/ (relative to this folder), stem typed_shard<i>of<K> (vcdm_typed SPEC §6):
  <stem>.jsonl          one line per (item, view): the SPEC §6 fields, then entropy_full, prompt, t_rel_s (run B: p_e2)
  <stem>_h.npy          run A: float16 [n_rows, 2, 3584], layers 21 and 28 at the answer position; h_row = place in the
                        work list
  <stem>_optend.npy     run A: float16 [n_choice_rows, 5, 2, 3584], zero beyond K; optend_row = rank among Choice rows
  <stem>_index.json     identity (run, items files + sha256, partition rule, view plan, checkpoint, step 3, shard,
                        stores) and the planned rows [[item_id, view]]
  <stem>_runinfo.json   model, prompts, candidate tokens, adapter and step 3 (run B), every launch, timings
Resume (as run_typed.py): the stores are flushed before the lines that point to them; a rerun cuts a torn last line and
does only the rows without a line; other inputs, or a key written twice, stop the run.
--check_only (CPU, no model): items, partition, caches, the option-end check (run A) or the checkpoint and step 3
(run B), then every planned row of the shard through process_row with a stand-in scorer (DryScorer; caches read by
header only). Nothing is written. --stop_after N: hard exit after N new passes without committing (resume test).
"""
import argparse
import json
import os
import sys
import time

sys.dont_write_bytecode = True          # never write bytecode into ../vcdm_typed, ../vcdm_lora or ../vlm2vcdm
import numpy as np  # noqa: E402

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
SEMESTER_DIR = os.path.dirname(PKG_DIR)
TYPED_DIR = os.path.join(SEMESTER_DIR, "vcdm_typed")
LORA_DIR = os.path.join(SEMESTER_DIR, "vcdm_lora")
for _d in (TYPED_DIR, LORA_DIR):
    if _d not in sys.path:
        sys.path.append(_d)
import views_bench  # noqa: E402
import readout_typed  # noqa: E402  (vcdm_typed, read-only)
import run_typed  # noqa: E402
import build_items  # noqa: E402  (vcdm_typed: SPEC §1's item validator)
from vlm2vcdm import readout as m2readout  # noqa: E402

TYPES = ("noul", "choice", "score")
DATASET, SPLIT = "film15", "bench"
SHADOW = {"dataset": "nextqa", "split": "test"}     # an Exp 1 pair both vcdm_typed validators accept for every type
EXPECTED_COUNTS = {"noul": 1914, "choice": 1507, "score": 839}
ITEMS_FILES = [os.path.join(PKG_DIR, "data", "items_%s_film15_bench.jsonl" % t) for t in TYPES]
NSHARDS = 4
CHECKPOINT = os.path.join(LORA_DIR, "checkpoints", "train_20261130", "ckpt_row17500.pt")
# the sha256 that Experiment 2's evaluation run recorded for it (runs/eval_train_20261130/*_index.json); INTERFACE §4
CHECKPOINT_SHA256 = "e922af252d027f3c95a45f26aae99bdd91909cb1aa1f76bca83e28fbb4fcb7b9"
STEP3_RESULTS = os.path.join(LORA_DIR, "results", "eval_exp2", "eval_train_20261130", "results.json")
STEP3_FORM = ("readout_T / E2_s3: p = softmax(cand_logp / T) over the row's candidates, one T per type "
              "(heads_typed.fit_step3, choice form): Choice l_i/T; Noul sigmoid(s/T), no bias; Score categorical "
              "z_i/T, not the cumulative logits")
PARTITION_RULE = ("whole clips (video_id) per shard; clips in order of decreasing item count, then clip id; each to the "
                  "shard whose per-type item counts after adding it have the smallest sum of squares (ties: fewer "
                  "items, then the lower shard)")
IDENTITY = ("run", "items_files", "partition", "views", "checkpoint", "step3", "shard", "nshards", "hidden_layers",
            "row_shape", "optend_shape", "dtype", "rows", "optend_rows", "n_opts")
NEW_FIELDS = {
    "entropy_full": "entropy (nats) of the full-vocabulary next-token distribution at the answer position, from "
                    "vlm2vcdm.readout.log_softmax (float64) of the same logits as the readout",
    "prompt": "readout_typed.build_prompt's user-turn text, exactly as sent (a Score pass's assistant turn then starts "
              "with 'Answer: ', SPEC_ERRATA E9)",
    "t_rel_s": "seconds from the clip start of the frames shown (the cache JSON's t_rel_s at the view's positions); "
               "[] for none",
    "p_e2": "run B only: Experiment 2's step-3 probabilities in candidate order, softmax(cand_logp * tau_type)"}


# ---------------------------------------------------------------- items (INTERFACE §1)

def validate_item(it, where="item"):
    """Every vcdm_typed item rule for a film15 item (INTERFACE erratum E2). Both vcdm_typed validators predate film15:
    they refuse dataset "film15", split "bench" and the extra "bench" key. So: dataset film15 and split bench here,
    then build_items.validate_item and run_typed.validate_item, unchanged, on a copy with dataset nextqa, split test
    and no "bench" (every other rule applies as written, field order included); "bench" an object naming this item
    and its clip; frames_path the clip's n16 cache (.../n16/film15/<video_id>.npy)."""
    if not isinstance(it, dict):
        raise ValueError("%s: not a JSON object" % where)
    if it.get("dataset") != DATASET or it.get("split") != SPLIT:
        raise ValueError("%s: a film15 benchmark item has dataset %r and split %r, got %r and %r" % (
            where, DATASET, SPLIT, it.get("dataset"), it.get("split")))
    shadow = {k: v for k, v in it.items() if k != "bench"}
    shadow.update(SHADOW)
    try:
        build_items.validate_item(shadow)
    except ValueError as e:
        raise ValueError("%s: %s" % (where, e))
    run_typed.validate_item(shadow, where)
    b = it.get("bench")
    if not isinstance(b, dict) or b.get("item_id") != it["item_id"] or b.get("clip_id") != it["video_id"]:
        raise ValueError("%s: 'bench' must be an object with this item_id and clip_id = video_id" % where)
    views_bench.cache_paths(it["video_id"])
    if not it["frames_path"].endswith("/n16/%s/%s.npy" % (DATASET, it["video_id"])):
        raise ValueError("%s: frames_path %r is not the clip's n16 cache" % (where, it["frames_path"]))


def load_items(paths):
    """[items] of the given files in order; every item validated, item ids unique over all files."""
    out, seen = [], {}
    for path in paths:
        n_file = 0
        with open(path) as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                where = "%s line %d" % (os.path.basename(path), n)
                try:
                    it = json.loads(line)
                except ValueError as e:
                    raise ValueError("%s: not valid JSON (%s)" % (where, e))
                validate_item(it, where)
                it["video_id"] = str(it["video_id"])
                if it["item_id"] in seen:
                    raise ValueError("%s: duplicate item_id %r (first in %s)" % (where, it["item_id"], seen[it["item_id"]]))
                seen[it["item_id"]] = where
                out.append(it)
                n_file += 1
        if not n_file:
            raise ValueError("%s: no items" % path)
    return out


def type_counts(items):
    return {t: sum(it["type"] == t for it in items) for t in TYPES}


# ---------------------------------------------------------------- shards and the work list

def clip_shards(items, nshards):
    """{video_id: shard} by PARTITION_RULE (deterministic; no hashing of Python strings)."""
    clips = {}
    for it in items:
        clips.setdefault(it["video_id"], []).append(it["type"])
    load = [[0] * len(TYPES) for _ in range(nshards)]
    out = {}
    for vid in sorted(clips, key=lambda v: (-len(clips[v]), v)):
        c = [clips[vid].count(t) for t in TYPES]

        def cost(s):
            return sum((load[s][j] + c[j]) ** 2 for j in range(len(TYPES))), sum(load[s]), s
        best = min(range(nshards), key=cost)
        for j in range(len(TYPES)):
            load[best][j] += c[j]
        out[vid] = best
    return out


def shard_items(items, shard, nshards):
    if not 0 <= shard < nshards:
        raise ValueError("shard %d of %d" % (shard, nshards))
    part = clip_shards(items, nshards)
    return sorted((it for it in items if part[it["video_id"]] == shard), key=lambda it: (it["video_id"], it["item_id"]))


def work_list(items, shard, nshards):
    """This shard's passes [{view, cache, positions, weight, item}]: its items in order, their five views each."""
    return [dict(v, item=it) for it in shard_items(items, shard, nshards) for v in views_bench.item_views(it)]


# ---------------------------------------------------------------- step 3 of Experiment 2 (run B) and the entropy

def load_step3(path=None):
    """Experiment 2's step-3 temperatures (types.<type>.E2_s3_fit) and the form they are applied in."""
    path = STEP3_RESULTS if path is None else path
    with open(path) as f:
        res = json.load(f)
    form = res["settings"]["readings"]["step3_form"]
    if form != STEP3_FORM:
        raise SystemExit("%s: settings.readings.step3_form is %r; this runner applies %r" % (path, form, STEP3_FORM))
    out = {}
    for t in TYPES:
        fit = res["types"][t]["E2_s3_fit"]
        tau, T = float(fit["tau"]), float(fit["T"])
        if fit.get("clipped") is not False or fit.get("form") != form or not (np.isfinite(tau) and tau > 0.0) \
                or abs(T * tau - 1.0) > 1e-12:
            raise SystemExit("%s: types.%s.E2_s3_fit is not an unclipped temperature of that form: %r" % (
                path, t, {k: fit.get(k) for k in ("T", "tau", "clipped", "form")}))
        out[t] = {"T": T, "tau": tau}
    return {"results": shown(path), "sha256": run_typed.file_sha256(path), "form": form, "types": out}


def step3_probs(cand_logp, tau):
    """p_e2 of one row: heads_typed.apply_step3("choice", z, s3) (z * tau) and heads_typed.probs("choice", .)
    (max-shifted log-softmax, then exp) on the row's candidates, as exp2_common.readout_T_probs applies them."""
    ell = np.asarray([cand_logp], dtype=np.float64) * tau
    m = np.max(ell, axis=1, keepdims=True)
    lp = ell - m - np.log(np.sum(np.exp(ell - m), axis=1, keepdims=True))
    return [float(x) for x in np.exp(lp)[0]]


def full_entropy(logits):
    """-sum p log p (nats) of the full-vocabulary distribution of the logits, from Milestone 2's float64 log-softmax."""
    logp = m2readout.log_softmax(logits)
    p = np.exp(logp)
    return float(-np.sum(np.where(p > 0.0, p * logp, 0.0)))


# ---------------------------------------------------------------- one pass

def readout_row(scorer, run, item, vis):
    """(prompt, logits, h, h_opt, info, readout) of one forward: Experiment 1's prompt, prefill, model call and readout;
    run A gives the Choice option spans (option-end states), run B gives none (Experiment 2's evaluation call)."""
    prompt, spans = readout_typed.build_prompt(item)
    logits, h, h_opt, info = scorer.forward_typed(prompt, vis, spans if run == "a" else None,
                                                  prefill=readout_typed.assistant_prefill(item))
    ro = readout_typed.candidate_readout(logits, scorer.candidate_ids(item["type"], item["candidates"]),
                                         item["type"] == "noul")
    return prompt, logits, h, h_opt, info, ro


class ClipState:
    """The current clip's caches (each read once, on first use) and its vision inputs per (cache, positions).
    mmap=True (check mode) reads the arrays by header only and gives the scorer a zero array of the view's shape."""

    def __init__(self, mmap=False):
        self.mmap = mmap
        self.clip, self.paths, self.caches, self.vis = None, None, {}, {}

    def inputs(self, scorer, w):
        """(vision input or None, meta of the view's cache (none: the n16 cache's), seconds spent here)."""
        t0 = time.perf_counter()
        vid = w["item"]["video_id"]
        if vid != self.clip:
            self.clip, self.paths, self.caches, self.vis = vid, views_bench.cache_paths(vid), {}, {}
        cache = w["cache"] or "n16"
        if cache not in self.caches:
            self.caches[cache] = views_bench.load_cache(self.paths[cache], views_bench.CACHE_N[cache], self.mmap)
        arr, meta = self.caches[cache]
        pos = tuple(w["positions"])
        vis = None
        if pos:
            vis = self.vis.get((cache, pos))
            if vis is None:
                frames = (np.broadcast_to(np.zeros((), np.uint8), (len(pos),) + tuple(arr.shape[1:])) if self.mmap
                          else arr[list(pos)])
                vis = self.vis[(cache, pos)] = scorer.vision(frames)
        return vis, meta, time.perf_counter() - t0


def process_row(scorer, run, w, state, step3=None):
    """One (item, view) pass. Returns (line, logits, h, h_opt, info, timing): the line has the SPEC §6 fields (h_row and
    optend_row null; run_shard sets them for run A), then entropy_full, prompt, t_rel_s, and for run B p_e2.
    timing = {"prep_s": cache reading and vision input (0 when cached), "row_s": the rest of the pass}."""
    it = w["item"]
    vis, meta, prep_s = state.inputs(scorer, w)
    t0 = time.perf_counter()
    prompt, logits, h, h_opt, info, ro = readout_row(scorer, run, it, vis)
    pos = list(w["positions"])
    rec, rvec = views_bench.view_record(w["view"], pos, meta)
    line = {"key": run_typed.row_key(w), "item_id": it["item_id"], "type": it["type"], "dataset": it["dataset"],
            "split": it["split"], "video_id": it["video_id"], "view": w["view"], "positions": pos,
            "record": rec, "r": rvec, "weight": w["weight"], "candidates": it["candidates"],
            "cand_logp": ro["cand_logp"], "cand_mass": ro["cand_mass"], "kept_mass": ro["kept_mass"],
            "s": ro["s"], "label": it["label"], "n_visual_tokens": info["n_visual_tokens"],
            "seq_len": info["seq_len"], "fwd_s": round(info["fwd_s"], 4), "h_row": None, "optend_row": None,
            "entropy_full": full_entropy(logits), "prompt": prompt, "t_rel_s": views_bench.frame_times(pos, meta)}
    if run == "b":
        line["p_e2"] = step3_probs(ro["cand_logp"], step3["types"][it["type"]]["tau"])
    return line, logits, h, h_opt, info, {"prep_s": prep_s, "row_s": time.perf_counter() - t0}


class DryScorer:
    """CPU stand-in for TypedReadout in check mode: every step of a pass but the model (zero logits and states)."""
    row_shape = (len(readout_typed.H_LAYERS), 8)
    optend_shape = (readout_typed.MAX_OPTIONS,) + row_shape

    def vision(self, frames):
        return {"n_vis": 10 * int(frames.shape[0]), "grid": None}

    def candidate_ids(self, item_type, candidates):
        return [[k] for k in range(len(candidates))]

    def forward_typed(self, prompt, vis, spans=None, prefill=None):
        n_vis = 0 if vis is None else vis["n_vis"]
        h_opt = None if spans is None else np.zeros((len(spans),) + self.row_shape, dtype=np.float16)
        return (np.zeros(64, dtype=np.float32), np.zeros(self.row_shape, dtype=np.float16), h_opt,
                {"n_visual_tokens": n_vis, "seq_len": n_vis + len(prompt), "grid": None, "fwd_s": 0.0})


def dry_walk(work, run, step3=None):
    """Every planned row through process_row with DryScorer (check mode); returns rows per view."""
    scorer, state, per_view = DryScorer(), ClipState(mmap=True), {}
    for w in work:
        line = process_row(scorer, run, w, state, step3)[0]
        if len(line["t_rel_s"]) != len(line["positions"]) or line["record"]["n_frames"] != len(line["positions"]):
            raise RuntimeError("%s: positions, record and t_rel_s disagree" % line["key"])
        per_view[w["view"]] = per_view.get(w["view"], 0) + 1
    return per_view


# ---------------------------------------------------------------- outputs and the shard loop

def open_outputs(paths, index, with_states):
    """Create (first start) or reopen (resume) the run's outputs; refuse if the planned work or the inputs changed.
    with_states (run A): the h and optend stores of run_typed.open_stores; run B has none."""
    shapes = {}
    if with_states:
        shapes = {"h": (len(index["rows"]),) + tuple(index["row_shape"]),
                  "optend": (len(index["optend_rows"]),) + tuple(index["optend_shape"])}
    if not os.path.exists(paths["index"]):
        if os.path.exists(paths["jsonl"]) and os.path.getsize(paths["jsonl"]) > 0:
            raise RuntimeError("%s has lines but no index; refusing to start over it" % paths["jsonl"])
        mms = {k: np.lib.format.open_memmap(paths[k], mode="w+", dtype=np.float16, shape=shapes[k]) for k in shapes}
        for mm in mms.values():
            mm.flush()
        run_typed.write_json(paths["index"], index)
        return mms.get("h"), mms.get("optend")
    missing = [k for k in shapes if not os.path.exists(paths[k])]
    if missing:
        raise RuntimeError("%s: the index and its stores must all exist to resume (missing %s)" % (
            paths["index"], ", ".join(missing)))
    with open(paths["index"]) as f:
        old = json.load(f)
    for k in IDENTITY:
        if old.get(k) != index.get(k):
            raise RuntimeError("refusing to resume %s: %s differs from the existing run" % (paths["index"], k))
    mms = {}
    for k, shape in shapes.items():
        mm = np.lib.format.open_memmap(paths[k], mode="r+")
        if mm.shape != shape or mm.dtype != np.float16:
            raise RuntimeError("%s: shape %s dtype %s, expected %s float16" % (paths[k], mm.shape, mm.dtype, shape))
        mms[k] = mm
    return mms.get("h"), mms.get("optend")


def run_shard(scorer, run, work, out_dir, stem, identity, step3=None, flush_every=16, stop_after=0, log=None,
              on_start=None):
    """Score every row of `work` that has no line yet. scorer: TypedReadout (run A), the same with Experiment 2's
    adapter (run B), or a stand-in with row_shape, optend_shape, vision, forward_typed, candidate_ids.
    identity: run, items_files, partition, views, checkpoint, step3, shard, nshards."""
    log = log or (lambda msg: print("%s %s" % (time.strftime("%H:%M:%S"), msg), file=sys.stderr, flush=True))
    os.makedirs(out_dir, exist_ok=True)
    paths = run_typed.output_paths(out_dir, stem)
    with_states = run == "a"
    index = dict(identity, rows=[[w["item"]["item_id"], w["view"]] for w in work])
    choice_rows = []
    if with_states:
        choice_rows = [r for r, w in enumerate(work) if w["item"]["type"] == "choice"]
        index.update(hidden_layers=list(readout_typed.H_LAYERS), row_shape=list(scorer.row_shape),
                     optend_shape=list(scorer.optend_shape), dtype="float16", optend_rows=choice_rows,
                     n_opts=[len(work[r]["item"]["candidates"]) for r in choice_rows])
    optend_row = {r: k for k, r in enumerate(choice_rows)}
    mm_h, mm_o = open_outputs(paths, index, with_states)
    cut = run_typed.truncate_torn_tail(paths["jsonl"])
    if cut:
        log("cut a torn last line (%d bytes) from %s" % (cut, os.path.basename(paths["jsonl"])))
    done = run_typed.done_keys(paths["jsonl"])
    todo = [r for r, w in enumerate(work) if run_typed.row_key(w) not in done]
    stats = {"n_rows": len(work), "n_done_before": len(work) - len(todo), "n_new": 0}
    log("%s run %s: %d rows, %d done, %d to do" % (stem, run, len(work), stats["n_done_before"], len(todo)))
    if on_start:
        on_start(dict(stats))
    pending = []
    fout = open(paths["jsonl"], "a")

    def commit():
        if pending:
            if with_states:
                mm_h.flush()                  # state rows reach the file before the lines that point to them
                mm_o.flush()
            fout.write("".join(pending))
            fout.flush()
            os.fsync(fout.fileno())
            del pending[:]

    t_start, fwd, state = time.time(), {}, ClipState()
    try:
        for n, r in enumerate(todo, 1):
            w = work[r]
            it = w["item"]
            line, _, h, h_opt, info, _ = process_row(scorer, run, w, state, step3)
            if with_states:
                mm_h[r] = h
                line["h_row"] = r
                if it["type"] == "choice":
                    k = len(it["candidates"])
                    if h_opt is None or tuple(h_opt.shape) != (k,) + tuple(scorer.row_shape):
                        raise RuntimeError("%s: option-end states of shape %s for %d options" % (
                            line["key"], None if h_opt is None else tuple(h_opt.shape), k))
                    slot = np.zeros(tuple(scorer.optend_shape), dtype=np.float16)
                    slot[:k] = h_opt
                    mm_o[optend_row[r]] = slot
                    line["optend_row"] = optend_row[r]
            pending.append(json.dumps(line) + "\n")
            stats["n_new"] += 1
            fwd.setdefault(w["view"], []).append(info["fwd_s"])
            if len(pending) >= flush_every:
                commit()
            if n % 100 == 0:
                el = time.time() - t_start
                log("%s: %d/%d new passes, %.2f passes/s wall; mean forward %s" % (
                    stem, n, len(todo), n / el, ", ".join("%s %.3f s" % (v, sum(x) / len(x)) for v, x in sorted(fwd.items()))))
            if stop_after and n >= stop_after:
                log("stop_after %d: hard exit with %d uncommitted lines (resume test)" % (n, len(pending)))
                os._exit(9)
    finally:
        commit()
        fout.close()
    el = time.time() - t_start
    stats.update(wall_s=round(el, 1), passes_per_s=round(stats["n_new"] / el, 3) if el > 0 else None,
                 mean_fwd_s={v: round(sum(x) / len(x), 4) for v, x in sorted(fwd.items())})
    log("%s: done; %s" % (stem, json.dumps(stats)))
    return stats


# ---------------------------------------------------------------- the two backbones (GPU, Tarsier python)

def load_adapter(scorer=None):
    """Experiment 2's evaluation model as eval_rows_exp2.main builds it: torch.load of the checkpoint, then
    model_exp2.load() (scorer None) or model_exp2.Exp2Model(scorer) on an already loaded TypedReadout (the gate's single
    load; the same wrap), lora.load of the checkpoint's adapter, LoRA on, dropout off. Returns (Exp2Model, info)."""
    import torch
    import lora
    import model_exp2
    import eval_rows_exp2
    ck = torch.load(CHECKPOINT, map_location="cpu")
    if scorer is None:
        em, _ = model_exp2.load()
    else:
        em = model_exp2.Exp2Model(scorer, wrap=True)
    meta = lora.load(eval_rows_exp2.lora_payload(ck), em.layers)
    lora.set_enabled(em.layers, True)
    lora.set_dropout(em.layers, False)
    info = {"checkpoint": shown(CHECKPOINT), "checkpoint_sha256": CHECKPOINT_SHA256, "checkpoint_row": ck.get("row"),
            "checkpoint_meta": meta, "lora": lora.describe(em.layers),
            "rule": "eval_rows_exp2.main: torch.load, model_exp2.load (lora.wrap, freeze_base, checkpointing), "
                    "lora.load(lora_payload), set_enabled(True), set_dropout(False); forward = "
                    "TypedReadout.forward_typed with spans None (no states stored)"}
    del ck
    return em, info


def load_backbone(run):
    """(scorer, adapter info or None): run A = readout_typed.TypedReadout(); run B = load_adapter()."""
    if run == "a":
        return readout_typed.TypedReadout(), None
    em, info = load_adapter()
    return em.scorer, info


def check_checkpoint(path=None, want=None):
    path = CHECKPOINT if path is None else path
    want = CHECKPOINT_SHA256 if want is None else want
    if not os.path.exists(path):
        raise SystemExit("checkpoint %s not found" % path)
    got = run_typed.file_sha256(path)
    if got != want:
        raise SystemExit("checkpoint %s has sha256 %s, expected %s" % (path, got, want))
    return {"path": shown(path), "sha256": got}


# ---------------------------------------------------------------- command line

def resolve(path):
    return path if os.path.isabs(path) else os.path.join(PKG_DIR, path)


def shown(path):
    rel = os.path.relpath(path, PKG_DIR)
    return path if rel.startswith("..") else rel


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--run", required=True, choices=("a", "b"))
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--n_shards", type=int, default=NSHARDS)
    ap.add_argument("--out", required=True, help="output folder (relative to this folder), e.g. runs/run_a")
    ap.add_argument("--items_files", nargs="+", default=None, help="items JSONL files (default: the three film15 files)")
    ap.add_argument("--flush_every", type=int, default=16)
    ap.add_argument("--stop_after", type=int, default=0, help="resume test: hard exit after N new passes")
    ap.add_argument("--check_only", action="store_true", help="CPU checks and a dry walk of the shard; writes nothing")
    args = ap.parse_args(argv)
    if not 0 <= args.shard < args.n_shards:
        ap.error("--shard %d of --n_shards %d" % (args.shard, args.n_shards))
    return args


def check_caches(video_ids):
    """[problem] for the clips whose n16 or n30 cache is missing or invalid (arrays read by header only)."""
    bad = []
    for vid in sorted(set(video_ids)):
        for cache, path in sorted(views_bench.cache_paths(vid).items()):
            try:
                views_bench.load_cache(path, views_bench.CACHE_N[cache], mmap=True)
            except (OSError, ValueError) as e:
                bad.append("%s %s: %s" % (vid, cache, e))
    return bad


def prepare(args):
    """(work list, identity, step 3 or None, shard summary) for the parsed arguments; checks items, caches and, for
    run B, the checkpoint and step 3."""
    strict = args.items_files is None
    paths = [resolve(p) for p in (ITEMS_FILES if strict else args.items_files)]
    items = load_items(paths)
    if strict and type_counts(items) != EXPECTED_COUNTS:
        raise SystemExit("item counts %s differ from INTERFACE §1's %s" % (type_counts(items), EXPECTED_COUNTS))
    work = work_list(items, args.shard, args.n_shards)
    if not work:
        raise SystemExit("no rows for shard %d of %d" % (args.shard, args.n_shards))
    bad = check_caches(w["item"]["video_id"] for w in work)
    if bad:
        raise SystemExit("%d frame cache problem(s), e.g. %s" % (len(bad), bad[0]))
    identity = {"run": args.run, "items_files": sorted([shown(p), run_typed.file_sha256(p)] for p in paths),
                "partition": PARTITION_RULE, "views": views_bench.plan(), "checkpoint": None, "step3": None,
                "shard": args.shard, "nshards": args.n_shards}
    step3 = None
    if args.run == "b":
        identity["checkpoint"] = check_checkpoint()
        step3 = load_step3()
        identity["step3"] = {"results": step3["results"], "sha256": step3["sha256"],
                             "tau": {t: step3["types"][t]["tau"] for t in TYPES}}
    mine = {w["item"]["item_id"]: w["item"] for w in work}
    summary = {"n_items": len(mine), "n_clips": len({it["video_id"] for it in mine.values()}),
               "n_rows": len(work), "items_per_type": type_counts(mine.values())}
    return work, identity, step3, summary


def candidate_table(scorer, work):
    """{type: {candidate: [[spelling, token id], ...]}} of the candidate sets in the work (the run info's record)."""
    table = {}
    for it in {w["item"]["item_id"]: w["item"] for w in work}.values():
        for c, g in zip(it["candidates"], scorer.candidate_tokens(it["type"], it["candidates"])):
            table.setdefault(it["type"], {})[c] = [list(x) for x in g]
    return table


def main(argv=None):
    args = parse_args(argv)
    work, identity, step3, summary = prepare(args)
    stem = "typed_shard%dof%d" % (args.shard, args.n_shards)
    n_choice_items = sum(1 for it in {w["item"]["item_id"]: w["item"] for w in work}.values() if it["type"] == "choice")
    if args.run == "a":
        text = readout_typed.TextIds()
        run_typed.precheck(work, text)          # exits 7 if an option has no option-end token (SPEC_ERRATA E6)
        del text
    if args.check_only:
        per_view = dry_walk(work, args.run, step3)
        print("check_only: run %s shard %d of %d: %s; dry walk %s; %s" % (
            args.run, args.shard, args.n_shards, json.dumps(summary), json.dumps(per_view),
            "option ends located for all %d Choice items" % n_choice_items if args.run == "a"
            else "checkpoint sha256 and step 3 read"))
        return 0
    out_dir = resolve(args.out)
    os.makedirs(out_dir, exist_ok=True)
    paths = run_typed.output_paths(out_dir, stem)
    t0 = time.perf_counter()
    scorer, adapter = load_backbone(args.run)
    load_s = time.perf_counter() - t0
    info = scorer.run_info()
    launches = []
    if os.path.exists(paths["runinfo"]):
        with open(paths["runinfo"]) as f:
            launches = json.load(f).get("launches", [])
    info.update(identity={k: v for k, v in identity.items()}, shard_summary=summary,
                candidate_tokens=candidate_table(scorer, work), new_fields=NEW_FIELDS,
                option_end_check={"choice_items": n_choice_items, "not_found": 0, "rule": "SPEC_ERRATA E6"}
                if args.run == "a" else None,
                adapter=adapter, step3=step3,
                readout_rule="readout_typed.build_prompt + assistant_prefill, TypedReadout.forward_typed (run A: Choice "
                             "spans, states stored; run B: spans None, no states), readout_typed.candidate_readout")
    launch = {"host": info["host"], "gpu": info["gpu"], "cuda_visible_devices": info["cuda_visible_devices"],
              "slurm_job_id": info["slurm_job_id"], "load_s": round(load_s, 1),
              "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "started_epoch": time.time()}

    def on_start(stats):
        launch["n_done_at_start"] = stats["n_done_before"]
        info["launches"] = launches + [launch]
        run_typed.write_json(paths["runinfo"], info)

    print("loaded run %s backbone in %.1f s on %s / %s" % (args.run, load_s, info["host"], info["gpu"]),
          file=sys.stderr, flush=True)
    stats = run_shard(scorer, args.run, work, out_dir, stem, identity, step3, flush_every=args.flush_every,
                      stop_after=args.stop_after, on_start=on_start)
    launch.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), stats=stats)
    info.update(launches=launches + [launch], finished=launch["finished"], stats=stats)
    run_typed.write_json(paths["runinfo"], info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
