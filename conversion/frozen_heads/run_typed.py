"""Typed Route 1 extraction over items x views on one GPU shard; resumable (SPEC §3-§6).

  python run_typed.py --run <run> --shard i --nshards K --items_files data/items_a.jsonl [data/items_b.jsonl ...]
         [--types noul,choice,score] [--views full_d,none,...] [--items N | --items ids.txt]
         [--stop_after N] [--flush_every 16] [--check_only]

Items: SPEC §1 JSONL files (a relative path starts at this folder). Every item is validated; a duplicate item_id,
within a file or across files, is refused. Filters, for gates and smoke runs:
  --types   keep these decision types;
  --items N keep, per items file, the N items with the smallest SHA-256 of "vcdm1|subset|<item_id>";
  --items F keep the item ids listed in file F (one per line; every id must exist);
  --views   plan only these views (so a filtered run has no 'none' row unless 'none' is listed).
The items files' sha256 and the filters are the run's identity: a rerun with other inputs refuses to resume.
Work list (deterministic): videos = distinct frames_path values, sorted; shard i takes every K-th video from i; its
items in (frames_path, item_id) order; per item its views in plan order (views_grid.item_views).
Outputs in runs/<run>/, stem typed_shard<i>of<K> (SPEC §6):
  <stem>.jsonl          one line per (item, view) with exactly the SPEC §6 fields
  <stem>_h.npy          float16 [n_rows, 2, 3584]: layers 21 and 28 at the answer position; h_row = the row's place in
                        the work list
  <stem>_optend.npy     float16 [n_choice_rows, 5, 2, 3584]: layers 21 and 28 at the last token of each option's text,
                        zero beyond K; optend_row = the row's rank among the shard's Choice rows
  <stem>_index.json     identity (items files + sha256, filters, shard, layers, shapes) and the planned rows:
                        rows [[item_id, view]], optend_rows (h_row of each Choice row) and n_opts (its K)
  <stem>_runinfo.json   model, prompts, candidate tokens; host, GPU, start and row count of every launch; timings
Assistant turn: a Score pass starts it with "Answer: " and is read at that space (SPEC_ERRATA E9,
readout_typed.assistant_prefill); Noul and Choice passes keep Milestone 2's empty assistant turn.
Both stores are flushed before the lines that point to them are written, so every line has its states. A rerun cuts
a torn last line (a kill mid-write) and redoes only the rows without a line; a key written twice (two writers on one
shard) stops the run.
Option ends: before the model is loaded, every Choice item of the shard is located with the tokenizer alone
(readout_typed.TextIds; SPEC_ERRATA E6). An item with an option that has no option-end token
(readout_typed.OptionEndNotFound, e.g. a lone '.' option) stops the run with exit code 7 and the list, before any GPU
work. --check_only runs the checks (Tarsier python, CPU, no model, nothing written) and exits 0.
--stop_after N: hard exit after N new passes without committing the pending lines (resume test, as run_views.py).
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

import readout_typed
import views_grid
from vlm2vcdm import frames     # importable once views_grid / readout_typed put the project folder on sys.path

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
TYPES = ("noul", "choice", "score")
DATASETS = ("nextqa", "perception_test", "lsvq", "videocon")
SPLITS = ("train", "val", "test", "transfer")
PROMPT_KINDS = {"noul": ("qa", "claim"), "choice": ("choice",), "score": ("score",)}
REQUIRED = ("item_id", "type", "dataset", "split", "video_id", "group", "frames_path", "prompt_kind", "question",
            "proposed", "claim", "options", "rubric", "scale", "candidates", "label", "source")
IDENTITY = ("items_files", "filters", "shard", "nshards", "hidden_layers", "row_shape", "optend_shape", "dtype",
            "rows", "optend_rows", "n_opts")
EXIT_OPTION_END = 7
SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


# ---------------------------------------------------------------- items (SPEC §1)

def _text(v):
    return isinstance(v, str) and bool(v.strip())


def validate_item(it, where="item"):
    if not isinstance(it, dict):
        raise ValueError("%s: not a JSON object" % where)
    missing = [k for k in REQUIRED if k not in it]
    if missing:
        raise ValueError("%s: missing field(s) %s" % (where, ", ".join(missing)))
    iid = it["item_id"]
    if not _text(iid) or "|" in iid or "\n" in iid:
        raise ValueError("%s: item_id must be a non-empty string without '|' or a newline, got %r" % (where, iid))
    for k, allowed in (("type", TYPES), ("dataset", DATASETS), ("split", SPLITS)):
        if it[k] not in allowed:
            raise ValueError("%s: %s must be one of %s, got %r" % (where, k, allowed, it[k]))
    vid = it["video_id"]
    if isinstance(vid, bool) or not isinstance(vid, (str, int)) or not str(vid).strip():
        raise ValueError("%s: video_id must be a non-empty string" % where)
    fp = it["frames_path"]
    if not _text(fp) or not os.path.isabs(fp) or not fp.endswith(".npy"):
        raise ValueError("%s: frames_path must be an absolute .npy path, got %r" % (where, fp))
    typ, kind = it["type"], it["prompt_kind"]
    if kind not in PROMPT_KINDS[typ]:
        raise ValueError("%s: a %s item takes prompt_kind %s, got %r" % (where, typ, PROMPT_KINDS[typ], kind))
    need = {"qa": ("question", "proposed"), "claim": ("claim",), "choice": ("question",), "score": ("rubric",)}[kind]
    for k in need:
        if not _text(it[k]):
            raise ValueError("%s: prompt_kind %s needs a non-empty %s" % (where, kind, k))
    cands = it["candidates"]
    if not isinstance(cands, list) or not all(isinstance(c, str) for c in cands):
        raise ValueError("%s: candidates must be a list of strings" % where)
    if typ == "noul":
        want = readout_typed.NOUL_CANDIDATES
    elif typ == "choice":
        opts = it["options"]
        if not isinstance(opts, list) or not 2 <= len(opts) <= readout_typed.MAX_OPTIONS \
                or not all(_text(o) for o in opts):
            raise ValueError("%s: options must be 2 to %d non-empty strings" % (where, readout_typed.MAX_OPTIONS))
        want = list(readout_typed.LETTERS[:len(opts)])
    else:
        scale = it["scale"]
        if not isinstance(scale, list) or len(scale) < 2 or not all(_text(s) for s in scale) \
                or len(set(scale)) != len(scale):
            raise ValueError("%s: scale must be at least 2 distinct non-empty strings" % where)
        want = list(scale)
    if cands != want:
        raise ValueError("%s: a %s item's candidates must be %r, got %r" % (where, typ, want, cands))
    lab = it["label"]
    if type(lab) is not int or not 0 <= lab < len(cands):
        raise ValueError("%s: label must be an integer index into candidates, got %r" % (where, lab))
    src = it["source"]
    if not isinstance(src, dict):
        raise ValueError("%s: source must be an object" % where)
    if src.get("claim_id") is not None and not _text(src["claim_id"]):
        raise ValueError("%s: source.claim_id must be a non-empty string" % where)


def load_items(paths):
    """[(path, [items])] in the given order; every item validated, item ids unique over all files."""
    out, seen = [], {}
    for path in paths:
        items = []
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
                items.append(it)
        if not items:
            raise ValueError("%s: no items" % path)
        out.append((path, items))
    return out


def select_items(per_file, types=None, items_spec=None):
    """The items to run: --types, then --items (N per file by hash, or the ids listed in a file)."""
    per_file = [(p, [it for it in items if not types or it["type"] in types]) for p, items in per_file]
    if items_spec is None:
        return [it for _, items in per_file for it in items]
    spec = str(items_spec)
    if spec.isdigit():
        n = int(spec)
        rank = lambda it: hashlib.sha256(("vcdm1|subset|%s" % it["item_id"]).encode("utf-8")).hexdigest()
        return [it for _, items in per_file for it in sorted(items, key=rank)[:n]]
    with open(spec) as f:
        wanted = [line.strip() for line in f if line.strip()]
    by_id = {it["item_id"]: it for _, items in per_file for it in items}
    unknown = [i for i in wanted if i not in by_id]
    if unknown:
        raise ValueError("%s: %d listed item id(s) not among the items (after --types), e.g. %r" % (
            spec, len(unknown), unknown[0]))
    return [by_id[i] for i in sorted(set(wanted))]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- work list and outputs

def row_key(w):
    return "%s|%s" % (w["item"]["item_id"], w["view"])


def work_list(items, shard, nshards, views=None):
    """This shard's passes: its videos (round robin over sorted frames_path), items sorted, views in plan order."""
    if not 0 <= shard < nshards:
        raise ValueError("shard %d of %d" % (shard, nshards))
    mine = set(sorted({it["frames_path"] for it in items})[shard::nshards])
    out = []
    for it in sorted((it for it in items if it["frames_path"] in mine), key=lambda it: (it["frames_path"], it["item_id"])):
        for v in views_grid.item_views(it):
            if views is None or v["view"] in views:
                out.append(dict(v, item=it))
    return out


def output_paths(out_dir, stem):
    base = os.path.join(out_dir, stem)
    return {"jsonl": base + ".jsonl", "h": base + "_h.npy", "optend": base + "_optend.npy",
            "index": base + "_index.json", "runinfo": base + "_runinfo.json"}


def write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def open_stores(paths, index):
    """Create (first start) or reopen (resume) the h and optend arrays; refuse if the planned work changed.

    A first start creates both arrays and then writes the index, so an index always has its arrays; an index-less
    folder with lines in its JSONL is refused."""
    shapes = {"h": (len(index["rows"]),) + tuple(index["row_shape"]),
              "optend": (len(index["optend_rows"]),) + tuple(index["optend_shape"])}
    if not os.path.exists(paths["index"]):
        if os.path.exists(paths["jsonl"]) and os.path.getsize(paths["jsonl"]) > 0:
            raise RuntimeError("%s has lines but no index; refusing to start over it" % paths["jsonl"])
        mms = {k: np.lib.format.open_memmap(paths[k], mode="w+", dtype=np.float16, shape=shapes[k]) for k in shapes}
        for mm in mms.values():
            mm.flush()
        write_json(paths["index"], index)
        return mms["h"], mms["optend"]
    missing = [k for k in shapes if not os.path.exists(paths[k])]
    if missing:
        raise RuntimeError("%s: the index, h and optend files must all exist to resume (missing %s)" % (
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
    return mms["h"], mms["optend"]


def truncate_torn_tail(path):
    """Cut a partial last line left by a kill mid-write; returns the number of bytes cut."""
    if not os.path.exists(path):
        return 0
    with open(path, "rb") as f:
        data = f.read()
    if not data or data.endswith(b"\n"):
        return 0
    keep = data.rfind(b"\n") + 1
    with open(path, "rb+") as f:
        f.truncate(keep)
    return len(data) - keep


def done_keys(path):
    keys = set()
    if os.path.exists(path):
        with open(path) as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                k = json.loads(line)["key"]
                if k in keys:
                    raise RuntimeError("%s line %d: key %r written twice (two writers on one shard?); not resuming"
                                       % (path, n, k))
                keys.add(k)
    return keys


# ---------------------------------------------------------------- option-end pre-check

def option_end_problems(items, ends):
    """[(item_id, OptionEndNotFound)] for the Choice items with an option that has no option-end token;
    ends(prompt, spans) is readout_typed.TextIds.option_ends (or a stand-in)."""
    out = []
    for it in items:
        if it["type"] != "choice":
            continue
        prompt, spans = readout_typed.build_prompt(it)
        try:
            ends(prompt, spans)
        except readout_typed.OptionEndNotFound as e:
            out.append((it["item_id"], e))
    return out


# ---------------------------------------------------------------- the shard loop

def run_shard(scorer, items, shard, nshards, out_dir, stem, identity, views=None, flush_every=16, stop_after=0,
              log=None, on_start=None):
    """Score every (item, view) of the shard that has no line yet. scorer: readout_typed.TypedReadout (or a
    stand-in with row_shape, optend_shape, vision, forward_typed(prompt, vis, spans, prefill=..), candidate_ids).
    identity: items_files, filters.
    on_start(stats) runs once the rows already done are known, before the first pass."""
    log = log or (lambda msg: print("%s %s" % (time.strftime("%H:%M:%S"), msg), file=sys.stderr, flush=True))
    os.makedirs(out_dir, exist_ok=True)
    paths = output_paths(out_dir, stem)
    work = work_list(items, shard, nshards, views)
    choice_rows = [r for r, w in enumerate(work) if w["item"]["type"] == "choice"]
    optend_row = {r: k for k, r in enumerate(choice_rows)}
    index = dict(identity, shard=shard, nshards=nshards, hidden_layers=list(readout_typed.H_LAYERS),
                 row_shape=list(scorer.row_shape), optend_shape=list(scorer.optend_shape), dtype="float16",
                 rows=[[w["item"]["item_id"], w["view"]] for w in work], optend_rows=choice_rows,
                 n_opts=[len(work[r]["item"]["candidates"]) for r in choice_rows])
    mm_h, mm_o = open_stores(paths, index)
    cut = truncate_torn_tail(paths["jsonl"])
    if cut:
        log("cut a torn last line (%d bytes) from %s" % (cut, os.path.basename(paths["jsonl"])))
    done = done_keys(paths["jsonl"])
    todo = [r for r, w in enumerate(work) if row_key(w) not in done]
    stats = {"n_rows": len(work), "n_choice_rows": len(choice_rows), "n_done_before": len(work) - len(todo),
             "n_new": 0}
    log("%s: %d rows (%d Choice), %d done, %d to do" % (stem, len(work), len(choice_rows), stats["n_done_before"],
                                                        len(todo)))
    if on_start:
        on_start(dict(stats))
    pending = []
    fout = open(paths["jsonl"], "a")

    def commit():
        if pending:
            mm_h.flush()                      # state rows reach the file before the lines that point to them
            mm_o.flush()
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
                arr, meta = frames.load_frames(cur)
            pos = tuple(w["positions"])
            vis = None
            if pos:
                vis = cache.get(pos)
                if vis is None:
                    vis = cache[pos] = scorer.vision(arr[list(pos)])
            prompt, spans = readout_typed.build_prompt(it)
            logits, h, h_opt, info = scorer.forward_typed(prompt, vis, spans,
                                                          prefill=readout_typed.assistant_prefill(it))
            ro = readout_typed.candidate_readout(logits, scorer.candidate_ids(it["type"], it["candidates"]),
                                                 it["type"] == "noul")
            mm_h[r] = h
            orow = None
            if it["type"] == "choice":
                k = len(it["candidates"])
                if h_opt is None or tuple(h_opt.shape) != (k,) + tuple(scorer.row_shape):
                    raise RuntimeError("%s: option-end states of shape %s for %d options" % (
                        row_key(w), None if h_opt is None else tuple(h_opt.shape), k))
                slot = np.zeros(tuple(scorer.optend_shape), dtype=np.float16)
                slot[:k] = h_opt
                orow = optend_row[r]
                mm_o[orow] = slot
            rec, rvec = views_grid.view_record(list(pos), meta)
            line = {"key": row_key(w), "item_id": it["item_id"], "type": it["type"], "dataset": it["dataset"],
                    "split": it["split"], "video_id": it["video_id"], "view": w["view"], "positions": list(pos),
                    "record": rec, "r": rvec, "weight": w["weight"], "candidates": it["candidates"],
                    "cand_logp": ro["cand_logp"], "cand_mass": ro["cand_mass"], "kept_mass": ro["kept_mass"],
                    "s": ro["s"], "label": it["label"], "n_visual_tokens": info["n_visual_tokens"],
                    "seq_len": info["seq_len"], "fwd_s": round(info["fwd_s"], 4), "h_row": r, "optend_row": orow}
            pending.append(json.dumps(line) + "\n")
            stats["n_new"] += 1
            fwd.setdefault(it["type"], []).append(info["fwd_s"])
            if len(pending) >= flush_every:
                commit()
            if n % 100 == 0:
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


# ---------------------------------------------------------------- command line

def _list(value, allowed, what, order):
    if value is None:
        return None
    got = [x for x in value.split(",") if x]
    bad = [x for x in got if x not in allowed]
    if bad or not got:
        raise argparse.ArgumentTypeError("unknown %s %s (allowed: %s)" % (what, bad, ", ".join(allowed)))
    return sorted(set(got), key=order)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--run", required=True, help="run folder name under runs/")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--items_files", nargs="+", required=True, help="SPEC §1 items JSONL files")
    ap.add_argument("--types", default=None, help="comma list of decision types to keep")
    ap.add_argument("--views", default=None, help="comma list of views to plan")
    ap.add_argument("--items", default=None, help="N (per items file, by hash) or a file of item ids")
    ap.add_argument("--stop_after", type=int, default=0, help="resume test: hard exit after N new passes")
    ap.add_argument("--flush_every", type=int, default=16)
    ap.add_argument("--check_only", action="store_true", help="run the input and option-end checks only (CPU)")
    args = ap.parse_args(argv)
    if not SAFE_NAME.match(args.run):
        ap.error("--run must match %s" % SAFE_NAME.pattern)
    if not 0 <= args.shard < args.nshards:
        ap.error("--shard %d of --nshards %d" % (args.shard, args.nshards))
    try:
        args.types = _list(args.types, TYPES, "type", lambda x: x)
        args.views = _list(args.views, views_grid.ALL_VIEWS, "view", views_grid.ALL_VIEWS.index)
    except argparse.ArgumentTypeError as e:
        ap.error(str(e))
    return args


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(PKG_DIR, path)


def shown(path):
    rel = os.path.relpath(path, PKG_DIR)
    return path if rel.startswith("..") else rel


def prepare(args):
    """(items, work list, identity) for the parsed arguments; checks that every frame cache exists."""
    paths = [resolve(p) for p in args.items_files]
    by_hash = args.items is None or str(args.items).isdigit()
    items_spec = args.items if by_hash else resolve(args.items)     # a list file, like the items files, from PKG_DIR
    items = select_items(load_items(paths), args.types, items_spec)
    work = work_list(items, args.shard, args.nshards, args.views)
    if not work:
        raise SystemExit("no rows for shard %d of %d with these filters" % (args.shard, args.nshards))
    missing = sorted({fp for fp in (w["item"]["frames_path"] for w in work)
                      if not (os.path.exists(fp) and os.path.exists(frames.meta_path(fp)))})
    if missing:
        raise SystemExit("%d frame cache(s) missing (.npy or .json), e.g. %s" % (len(missing), missing[0]))
    if by_hash:
        items_filter = None if args.items is None else int(args.items)
    else:
        items_filter = {"file": shown(items_spec), "sha256": file_sha256(items_spec)}
    identity = {"items_files": sorted([shown(p), file_sha256(p)] for p in paths),
                "filters": {"types": args.types, "views": args.views, "items": items_filter}}
    return items, work, identity


def precheck(work, text):
    """Candidate tokens of every candidate set and the option ends of every Choice item in the work, with the
    tokenizer alone. Returns the candidate token table; exits with EXIT_OPTION_END if an option has no option-end
    token (SPEC_ERRATA E6)."""
    shard_items = list({w["item"]["item_id"]: w["item"] for w in work}.values())
    table = {}
    for it in shard_items:
        groups = text.candidate_tokens(it["type"], it["candidates"])
        for c, g in zip(it["candidates"], groups):
            table.setdefault(it["type"], {})[c] = [list(x) for x in g]
    bad = option_end_problems(shard_items, text.option_ends)
    if bad:
        for iid, e in bad:
            print("OPTION END NOT FOUND %s: %s" % (iid, e), file=sys.stderr)
        print("%d of %d Choice item(s) of this shard have an option without an option-end token (SPEC_ERRATA E6); "
              "nothing was run" % (len(bad), sum(it["type"] == "choice" for it in shard_items)), file=sys.stderr,
              flush=True)
        sys.exit(EXIT_OPTION_END)
    return table


def main(argv=None):
    args = parse_args(argv)
    items, work, identity = prepare(args)
    stem = "typed_shard%dof%d" % (args.shard, args.nshards)
    text = readout_typed.TextIds()
    table = precheck(work, text)
    n_choice_items = len({w["item"]["item_id"] for w in work if w["item"]["type"] == "choice"})
    if args.check_only:
        print("check_only: %d items, %d rows, %d Choice items with every option end located; candidate tokens %s" % (
            len({w["item"]["item_id"] for w in work}), len(work), n_choice_items, json.dumps(table)))
        return 0
    del text
    out_dir = os.path.join(PKG_DIR, "runs", args.run)
    os.makedirs(out_dir, exist_ok=True)
    paths = output_paths(out_dir, stem)
    scorer = readout_typed.TypedReadout()
    info = scorer.run_info()
    launches = []
    if os.path.exists(paths["runinfo"]):
        with open(paths["runinfo"]) as f:
            launches = json.load(f).get("launches", [])
    info.update(items_files=identity["items_files"], filters=identity["filters"], shard=args.shard,
                nshards=args.nshards, n_rows=len(work),
                n_choice_rows=sum(w["item"]["type"] == "choice" for w in work),
                view_plan={"grid": [[v, list(p), wt] for v, p, wt in views_grid.GRID_VIEWS],
                           "test_only": list(views_grid.TEST_VIEWS), "test_splits": list(views_grid.TEST_SPLITS)},
                candidate_tokens=table, option_end_check={"choice_items": n_choice_items, "not_found": 0, "rule": "SPEC_ERRATA E6"})
    launch = {"host": info["host"], "gpu": info["gpu"], "cuda_visible_devices": info["cuda_visible_devices"],
              "slurm_job_id": info["slurm_job_id"], "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
              "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "started_epoch": time.time()}

    def on_start(stats):
        launch["n_done_at_start"] = stats["n_done_before"]
        info["launches"] = launches + [launch]
        write_json(paths["runinfo"], info)

    print("loaded Tarsier2 in %.1f s on %s / %s" % (scorer.load_s, info["host"], info["gpu"]), file=sys.stderr,
          flush=True)
    stats = run_shard(scorer, items, args.shard, args.nshards, out_dir, stem, identity, views=args.views,
                      flush_every=args.flush_every, stop_after=args.stop_after, on_start=on_start)
    launch.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), stats=stats)
    info.update(launches=launches + [launch], finished=launch["finished"], stats=stats)
    write_json(paths["runinfo"], info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
