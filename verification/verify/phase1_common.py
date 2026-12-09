"""Shared pieces of the Phase 1 figure-number scripts of paper/verify (task 8, 2026-12-08; spec
paper/history/2026-12-08_task8_figures/SPEC_PHASE1_VERIFY.md): figure_numbers.py, lora_numbers.py,
addendum_numbers.py, dataset_audit.py and diversity_audit.py.

  - verbatim promotion of grid cells (out/bench_tables_grid.json, out/bench_checks_grid.json) from an explicit id
    list, skipping ids another out/*_numbers.json input already holds (checked against those files, never against the
    merged VERIFIED_NUMBERS.json, so a rerun is idempotent);
  - a guard that keeps the embedding model's name (and its model family's) out of every new entry and figdata file;
  - the write-last rule: a script collects entries and figdata in memory, asserts every anchor (AnchorError), and only
    then writes its figdata files and its numbers file.
Python 3.9, standard library only (numpy values are converted by vn_common.entry).
"""
import copy
import glob
import json
import os
import re
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import vn_common as vc  # noqa: E402

FIGDATA = os.path.join(vc.OUT, "figdata")
GRID_FILES = ("bench_tables_grid.json", "bench_checks_grid.json")
# SPEC §0: never the embedding model's name or its model family's in an id, paper term or figdata label. Checked in
# every string field of a new entry and every string of a figdata object (stricter than the spec asks).
MODEL_NAME_RE = re.compile(r"qwen", re.I)


class AnchorError(Exception):
    """An anchor did not reproduce: the script must exit non-zero and write nothing."""


def require(ok, msg):
    if not ok:
        raise AnchorError(msg)


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def load_grids(out_dir=None):
    """{id: entry} over the two grid files; an id in both is refused."""
    out_dir = out_dir or vc.OUT
    grid = {}
    for name in GRID_FILES:
        for e in read_json(os.path.join(out_dir, name)):
            if e["id"] in grid:
                raise AnchorError("grid id %s appears twice" % e["id"])
            grid[e["id"]] = e
    return grid


def other_numbers(own_files, out_dir=None):
    """{id: (file name, entry)} over every out/*_numbers.json except own_files (the ownership check of SPEC §1)."""
    out_dir = out_dir or vc.OUT
    own = set(own_files)
    held = {}
    for path in sorted(glob.glob(os.path.join(out_dir, "*_numbers.json"))):
        name = os.path.basename(path)
        if name in own:
            continue
        for e in read_json(path):
            if e["id"] in held:
                raise AnchorError("id %s is in %s and %s" % (e["id"], held[e["id"]][0], name))
            held[e["id"]] = (name, e)
    return held


def promote(ids, grid, held, undefined=()):
    """Verbatim copies of grid cells for an explicit, ordered id list -> (entries, log lines).
    held: {id: (file, entry)} of the other inputs (skipped: that file owns the id). undefined: ids declared undefined
    (skipped with that reason; refused if one turns out to exist). Any other id missing from the grids raises."""
    if len(set(ids)) != len(ids):
        raise AnchorError("the promotion list repeats ids")
    undefined = set(undefined)
    out, lines, missing = [], [], []
    for i in ids:
        if i in held:
            if i in undefined:
                raise AnchorError("%s is declared undefined but %s holds it" % (i, held[i][0]))
            lines.append("skip %s (held by %s)" % (i, held[i][0]))
        elif i in grid:
            if i in undefined:
                raise AnchorError("%s is declared undefined but a grid holds it" % i)
            out.append(copy.deepcopy(grid[i]))
            lines.append("promote %s" % i)
        elif i in undefined:
            lines.append("skip %s (undefined: not computed by the benchmark scripts)" % i)
        else:
            missing.append(i)
    if missing:
        raise AnchorError("%d needed cells are in no grid and no numbers file (first %s)" % (len(missing),
                                                                                             missing[:5]))
    return out, lines


def model_name_hits(obj, where=""):
    """[(path, string)] of every string in obj (nested lists/dicts, keys included) naming the embedding model."""
    hits = []
    if isinstance(obj, str):
        if MODEL_NAME_RE.search(obj):
            hits.append((where, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            hits += model_name_hits(str(k), "%s/<key>" % where)
            hits += model_name_hits(v, "%s/%s" % (where, k))
    elif isinstance(obj, (list, tuple)):
        for n, v in enumerate(obj):
            hits += model_name_hits(v, "%s[%d]" % (where, n))
    return hits


def assert_clean(entries, figdata=()):
    """Every entry passes vn_common.check_entry; no entry field and no figdata string names the embedding model."""
    for e in entries:
        vc.check_entry(e)
        h = model_name_hits(e, e["id"])
        if h:
            raise AnchorError("entry names the embedding model: %s" % h[:3])
    for name, obj in figdata:
        h = model_name_hits(obj, name)
        if h:
            raise AnchorError("figdata %s names the embedding model: %s" % (name, h[:3]))


def write_all(numbers_name, entries, figdata=(), other_files=()):
    """Write the figdata json objects, then any other prepared files (name, writer(path)), then the numbers file.
    Call only after every anchor of the script has held. -> list of written paths."""
    assert_clean(entries, figdata)
    if not numbers_name.endswith("_numbers.json"):
        raise AnchorError("a numbers file must be named *_numbers.json")
    for name in [n for n, _ in figdata] + [n for n, _ in other_files]:
        if name.endswith("_numbers.json"):
            raise AnchorError("figdata file %s would be read by the merger" % name)
    # serialize everything once before the first write: a value json cannot write (a numpy integer, a NaN) stops the
    # script with nothing written, as vn_common.write_json would write it (sorted keys, allow_nan=False)
    for _, obj in figdata:
        json.dumps(obj, sort_keys=True, allow_nan=False)
    json.dumps(entries, sort_keys=True, allow_nan=False)
    written = []
    os.makedirs(FIGDATA, exist_ok=True)
    for name, obj in figdata:
        path = os.path.join(FIGDATA, name)
        vc.write_json(path, obj)
        written.append(path)
    for name, writer in other_files:
        path = os.path.join(FIGDATA, name)
        writer(path)
        written.append(path)
    path = os.path.join(vc.OUT, numbers_name)
    vc.write_entries(path, entries)
    written.append(path)
    return written


def run_main(main):
    """Exit 1 (nothing written) when an anchor fails; the traceback of any other error also exits non-zero."""
    try:
        main()
    except AnchorError as exc:
        print("ANCHOR FAILED (nothing written): %s" % exc, flush=True)
        raise SystemExit(1)
