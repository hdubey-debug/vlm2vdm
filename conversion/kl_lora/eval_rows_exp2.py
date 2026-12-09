"""Final evaluation passes of Experiment 2 (SPEC_EXP2 §5): forward only, the selected checkpoint, LoRA on.

  <tarsier python> eval_rows_exp2.py --run <eval run> --train_run <train run> --shard i --nshards 2
         [--checkpoint <path>] [--flush_every 16] [--check_only]

Rows: data/role_final_exp2.jsonl, i.e. every test and transfer item of vcdm_typed x its 14 views, then the step-3 items
x their 10 grid views (views and positions from views_grid.item_views). Shard i of K holds the items with
int(sha256("exp2|eval_shard|<item_id>").hexdigest()[:16], 16) mod K == i; within a shard, items in (frames_path,
item_id) order, each item's views in plan order.
Checkpoint: runs/<train run>/train_done.json -> selected.checkpoint (a train_exp2 checkpoint; its "lora" entry), or
--checkpoint (a train_exp2 checkpoint or a lora.save file). Its path and sha256 are part of the run's identity.
Forward: readout_typed.TypedReadout.forward_typed, Experiment 1's own model call, on the model with the adapter loaded
and on (dropout off), with spans None (no option-end states); readout_typed.candidate_readout as Experiment 1.
Output in runs/<eval run>/, stem typed_shard<i>of<K> (vcdm_typed SPEC §6 layout without the option-end store):
  <stem>.jsonl          one line per (item, view) with exactly the SPEC §6 fields; optend_row null
  <stem>_h.npy          float16 [n_rows, 2, 3584]: layers 21 and 28 at the answer position; h_row = place in the work list
  <stem>_index.json     identity (role file + sha256, checkpoint + sha256, sharding, shard, layers, shape) and the
                        planned rows [[item_id, view]]
  <stem>_runinfo.json   model, prompts, candidate tokens, the checkpoint, every launch
Resumable and append-only like vcdm_typed/run_typed.py: the h store is flushed before the lines that point to it, a
rerun cuts a torn last line and does only the rows without a line (skip-existing), and a rerun with other inputs, or a
key written twice, stops.
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.dont_write_bytecode = True          # never write bytecode into ../vcdm_typed, ../vlm2vcdm or the Tarsier code
import numpy as np  # noqa: E402

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
SEMESTER_DIR = os.path.dirname(PKG_DIR)
TYPED_DIR = os.path.join(SEMESTER_DIR, "vcdm_typed")
if TYPED_DIR not in sys.path:
    sys.path.append(TYPED_DIR)
import readout_typed  # noqa: E402  (vcdm_typed, read-only)
import run_typed  # noqa: E402
import views_grid  # noqa: E402
from vlm2vcdm import frames as m2frames  # noqa: E402

ROLE_FINAL = os.path.join(PKG_DIR, "data", "role_final_exp2.jsonl")
RUNS_DIR = os.path.join(PKG_DIR, "runs")
IDENTITY = ("items_files", "filters", "shard", "nshards", "hidden_layers", "row_shape", "dtype", "rows")
SHARD_RULE = "int(sha256('exp2|eval_shard|<item_id>').hexdigest()[:16], 16) mod nshards"


def shard_of(item_id, nshards):
    return int(hashlib.sha256(("exp2|eval_shard|%s" % item_id).encode("utf-8")).hexdigest()[:16], 16) % nshards


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def work_list(lines, shard, nshards):
    """This shard's passes: [{view, positions, weight, item}] in (frames_path, item_id) order, views in plan order."""
    if not 0 <= shard < nshards:
        raise ValueError("shard %d of %d" % (shard, nshards))
    mine = [x for x in lines if shard_of(x["item_id"], nshards) == shard]
    out = []
    for x in sorted(mine, key=lambda x: (x["item"]["frames_path"], x["item_id"])):
        views = views_grid.item_views(x["item"])
        if [v["view"] for v in views] != x["views"]:
            raise ValueError("%s: role views %s differ from the item's plan" % (x["item_id"], x["views"]))
        for v in views:
            out.append(dict(v, item=x["item"]))
    return out


def file_sha256(path):
    return run_typed.file_sha256(path)


def open_h_store(paths, index):
    """Create (first start) or reopen (resume) the h store; refuse if the planned work or the inputs changed."""
    shape = (len(index["rows"]),) + tuple(index["row_shape"])
    if not os.path.exists(paths["index"]):
        if os.path.exists(paths["jsonl"]) and os.path.getsize(paths["jsonl"]) > 0:
            raise RuntimeError("%s has lines but no index; refusing to start over it" % paths["jsonl"])
        mm = np.lib.format.open_memmap(paths["h"], mode="w+", dtype=np.float16, shape=shape)
        mm.flush()
        run_typed.write_json(paths["index"], index)
        return mm
    if not os.path.exists(paths["h"]):
        raise RuntimeError("%s: the index and the h store must both exist to resume" % paths["index"])
    with open(paths["index"]) as f:
        old = json.load(f)
    for k in IDENTITY:
        if old.get(k) != index.get(k):
            raise RuntimeError("refusing to resume %s: %s differs from the existing run" % (paths["index"], k))
    mm = np.lib.format.open_memmap(paths["h"], mode="r+")
    if mm.shape != shape or mm.dtype != np.float16:
        raise RuntimeError("%s: shape %s dtype %s, expected %s float16" % (paths["h"], mm.shape, mm.dtype, shape))
    return mm


def run_shard(scorer, work, out_dir, stem, identity, shard, nshards, flush_every=16, stop_after=0, log=None,
              on_start=None):
    """Score every row of `work` that has no line yet. scorer: TypedReadout with the adapter (or a stand-in with
    row_shape, vision, forward_typed(prompt, vis, spans, prefill=..), candidate_ids)."""
    log = log or (lambda msg: print("%s %s" % (time.strftime("%H:%M:%S"), msg), file=sys.stderr, flush=True))
    os.makedirs(out_dir, exist_ok=True)
    paths = run_typed.output_paths(out_dir, stem)
    index = dict(identity, shard=shard, nshards=nshards, hidden_layers=list(readout_typed.H_LAYERS),
                 row_shape=list(scorer.row_shape), dtype="float16",
                 rows=[[w["item"]["item_id"], w["view"]] for w in work])
    mm_h = open_h_store(paths, index)
    cut = run_typed.truncate_torn_tail(paths["jsonl"])
    if cut:
        log("cut a torn last line (%d bytes) from %s" % (cut, os.path.basename(paths["jsonl"])))
    done = run_typed.done_keys(paths["jsonl"])
    todo = [r for r, w in enumerate(work) if run_typed.row_key(w) not in done]
    stats = {"n_rows": len(work), "n_done_before": len(work) - len(todo), "n_new": 0}
    log("%s: %d rows, %d done, %d to do" % (stem, len(work), stats["n_done_before"], len(todo)))
    if on_start:
        on_start(dict(stats))
    pending = []
    fout = open(paths["jsonl"], "a")

    def commit():
        if pending:
            mm_h.flush()                      # state rows reach the file before the lines that point to them
            fout.write("".join(pending))
            fout.flush()
            os.fsync(fout.fileno())
            del pending[:]

    t_start, fwd = time.time(), {}
    cur, arr, meta, cache = None, None, None, {}
    try:
        for n, r in enumerate(todo, 1):
            w = work[r]
            it = w["item"]
            if it["frames_path"] != cur:
                cur, cache = it["frames_path"], {}
                arr, meta = m2frames.load_frames(cur)
            pos = tuple(w["positions"])
            vis = None
            if pos:
                vis = cache.get(pos)
                if vis is None:
                    vis = cache[pos] = scorer.vision(arr[list(pos)])
            prompt, _ = readout_typed.build_prompt(it)
            logits, h, _, info = scorer.forward_typed(prompt, vis, None, prefill=readout_typed.assistant_prefill(it))
            ro = readout_typed.candidate_readout(logits, scorer.candidate_ids(it["type"], it["candidates"]),
                                                 it["type"] == "noul")
            mm_h[r] = h
            rec, rvec = views_grid.view_record(list(pos), meta)
            line = {"key": run_typed.row_key(w), "item_id": it["item_id"], "type": it["type"], "dataset": it["dataset"],
                    "split": it["split"], "video_id": it["video_id"], "view": w["view"], "positions": list(pos),
                    "record": rec, "r": rvec, "weight": w["weight"], "candidates": it["candidates"],
                    "cand_logp": ro["cand_logp"], "cand_mass": ro["cand_mass"], "kept_mass": ro["kept_mass"],
                    "s": ro["s"], "label": it["label"], "n_visual_tokens": info["n_visual_tokens"],
                    "seq_len": info["seq_len"], "fwd_s": round(info["fwd_s"], 4), "h_row": r, "optend_row": None}
            pending.append(json.dumps(line) + "\n")
            stats["n_new"] += 1
            fwd.setdefault(it["type"], []).append(info["fwd_s"])
            if len(pending) >= flush_every:
                commit()
            if n % 200 == 0:
                el = time.time() - t_start
                log("%s: %d/%d new passes, %.2f passes/s wall; mean forward %s" % (
                    stem, n, len(todo), n / el, ", ".join("%s %.3f s" % (t, sum(v) / len(v)) for t, v in sorted(fwd.items()))))
            if stop_after and n >= stop_after:
                log("stop_after %d: hard exit with %d uncommitted lines (resume test)" % (n, len(pending)))
                os._exit(9)
    finally:
        commit()
        fout.close()
    el = time.time() - t_start
    stats.update(wall_s=round(el, 1), passes_per_s=round(stats["n_new"] / el, 3) if el > 0 else None,
                 mean_fwd_s={t: round(sum(v) / len(v), 4) for t, v in sorted(fwd.items())})
    log("%s: done; %s" % (stem, json.dumps(stats)))
    return stats


def selected_checkpoint(train_run):
    path = os.path.join(RUNS_DIR, train_run, "train_done.json")
    if not os.path.exists(path):
        raise SystemExit("%s missing: the training run has not finished" % path)
    with open(path) as f:
        done = json.load(f)
    if not done.get("selected"):
        raise SystemExit("%s selects no checkpoint (stop: %s)" % (path, done.get("stop_reason")))
    return done["selected"]["checkpoint"], done


def lora_payload(ck):
    """The lora.save payload inside a train_exp2 checkpoint, or the payload itself."""
    return ck["lora"] if "lora" in ck and "state" not in ck else ck


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--run", required=True, help="output folder name under runs/")
    ap.add_argument("--train_run", default=None, help="training run whose train_done.json names the checkpoint")
    ap.add_argument("--checkpoint", default=None, help="checkpoint path (instead of --train_run)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=2)
    ap.add_argument("--flush_every", type=int, default=16)
    ap.add_argument("--stop_after", type=int, default=0, help="resume test: hard exit after N new passes")
    ap.add_argument("--check_only", action="store_true", help="inputs and frame caches only (CPU), nothing written")
    args = ap.parse_args(argv)
    if not run_typed.SAFE_NAME.match(args.run):
        ap.error("--run must match %s" % run_typed.SAFE_NAME.pattern)
    if (args.train_run is None) == (args.checkpoint is None):
        ap.error("give exactly one of --train_run and --checkpoint")
    if not 0 <= args.shard < args.nshards:
        ap.error("--shard %d of --nshards %d" % (args.shard, args.nshards))
    return args


def main(argv=None):
    args = parse_args(argv)
    lines = read_jsonl(ROLE_FINAL)
    work = work_list(lines, args.shard, args.nshards)
    missing = sorted({fp for fp in (w["item"]["frames_path"] for w in work)
                      if not (os.path.exists(fp) and os.path.exists(m2frames.meta_path(fp)))})
    if missing:
        raise SystemExit("%d frame cache(s) missing, e.g. %s" % (len(missing), missing[0]))
    if args.checkpoint:
        ckpt, done = os.path.abspath(args.checkpoint), None
    else:
        ckpt, done = selected_checkpoint(args.train_run)
    if not os.path.exists(ckpt):
        raise SystemExit("checkpoint %s not found" % ckpt)
    identity = {"items_files": [[os.path.relpath(ROLE_FINAL, PKG_DIR), file_sha256(ROLE_FINAL)]],
                "filters": {"sharding": SHARD_RULE, "checkpoint": ckpt, "checkpoint_sha256": file_sha256(ckpt),
                            "train_run": args.train_run}}
    stem = "typed_shard%dof%d" % (args.shard, args.nshards)
    print("shard %d of %d: %d items, %d rows; checkpoint %s" % (
        args.shard, args.nshards, len({w["item"]["item_id"] for w in work}), len(work), ckpt), file=sys.stderr,
        flush=True)
    if args.check_only:
        return 0
    import torch
    import lora
    import model_exp2
    ck = torch.load(ckpt, map_location="cpu")
    em, load_s = model_exp2.load()
    meta = lora.load(lora_payload(ck), em.layers)
    lora.set_enabled(em.layers, True)
    lora.set_dropout(em.layers, False)
    scorer = em.scorer
    out_dir = os.path.join(RUNS_DIR, args.run)
    os.makedirs(out_dir, exist_ok=True)
    paths = run_typed.output_paths(out_dir, stem)
    info = scorer.run_info()
    launches = []
    if os.path.exists(paths["runinfo"]):
        with open(paths["runinfo"]) as f:
            launches = json.load(f).get("launches", [])
    info.update(items_files=identity["items_files"], filters=identity["filters"], shard=args.shard,
                nshards=args.nshards, n_rows=len(work), checkpoint_row=ck.get("row"), checkpoint_meta=meta,
                train_done=done, lora=lora.describe(em.layers),
                adapter_rule="SPEC_EXP2 §5: selected checkpoint, LoRA on (dropout off); forward = TypedReadout."
                             "forward_typed with spans None (no option-end states, optend_row null)",
                view_plan={"grid": [[v, list(p), wt] for v, p, wt in views_grid.GRID_VIEWS],
                           "test_only": list(views_grid.TEST_VIEWS), "test_splits": list(views_grid.TEST_SPLITS)})
    launch = {"host": info["host"], "gpu": info["gpu"], "slurm_job_id": info["slurm_job_id"],
              "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"), "load_s": round(load_s, 1),
              "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}

    def on_start(stats):
        launch["n_done_at_start"] = stats["n_done_before"]
        info["launches"] = launches + [launch]
        run_typed.write_json(paths["runinfo"], info)

    stats = run_shard(scorer, work, out_dir, stem, identity, args.shard, args.nshards, flush_every=args.flush_every,
                      stop_after=args.stop_after, on_start=on_start)
    launch.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), stats=stats)
    info.update(launches=launches + [launch], finished=launch["finished"], stats=stats)
    run_typed.write_json(paths["runinfo"], info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
