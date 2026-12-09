"""Frame views of a film15 benchmark item (INTERFACE §3), their view records, and the two frame caches they read.

    view    cache  positions        rung                        Exp 1 status      weight
    v30     n30    0-29             30 frames, about 2 fps      never trained     None
    full_d  n16    0-15             16 frames, about 1 fps      = Exp 1 full_d    1.0
    full_m  n16    0,2,...,14       8 frames, about 0.5 fps     = Exp 1 full_m    1.0
    full_s  n16    0,4,8,12         4 frames, about 0.25 fps    = Exp 1 full_s    1.0
    none    -      -                0 frames                    = Exp 1 none      1.0
Plan order per item: the table order. The four Exp 1 views take their positions and SPEC §3 loss weight from
vcdm_typed/views_grid.GRID_VIEWS (checked at import). v30 was never trained, so it has no SPEC §3 weight: None, as the
never-trained test-only views of Exp 1 (SPEC_ERRATA E7). No benchmark row is ever fitted on.

View record: the n16 views and none use vlm2vcdm.views.view_record(positions, meta) on the n16 cache and
vlm2vcdm.route2.record_vector (views_grid.view_record, unchanged). view_record refuses a cache whose size is not 16, so
v30 uses view_record_n, a copy of its formula for an n-frame cache (n_frames, positions, covered_share, start_share,
mean_gap_seconds, order_known); tests check that the copy equals view_record on 16-frame inputs. At v30 the head input
r has n_frames/16 = 1.875, outside the training range (INTERFACE §3).
Frame times: t_rel_s of the frames shown, from the cache JSON's per-frame t_rel_s (seconds from the clip start);
[] for none.

Caches (INTERFACE §2): <frames>/n16/film15/<clip_id>.npy|.json and <frames>/n30/film15/<clip_id>.npy|.json, with
clip_id = the item's video_id. Both paths are derived from video_id (cache_paths), not from frames_path.
load_cache is vlm2vcdm.frames.load_frames's check for an n-frame cache (uint8 [n, H, W, 3]; JSON with frame_indices
(n of them), fps, total_frames), plus t_rel_s (n of them); mmap=True reads only the array header (CPU check mode).
"""
import json
import os
import sys

sys.dont_write_bytecode = True          # never write bytecode into ../vcdm_typed or ../vlm2vcdm
import numpy as np  # noqa: E402

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
SEMESTER_DIR = os.path.dirname(PKG_DIR)
TYPED_DIR = os.path.join(SEMESTER_DIR, "vcdm_typed")
if TYPED_DIR not in sys.path:
    sys.path.append(TYPED_DIR)
import views_grid  # noqa: E402  (vcdm_typed, read-only; puts the semester folder on sys.path for vlm2vcdm)
from vlm2vcdm import frames as m2frames  # noqa: E402
from vlm2vcdm import route2  # noqa: E402

FRAMES_DIR = os.path.join(PKG_DIR, "frames")
DATASET = "film15"
CACHE_N = {"n16": 16, "n30": 30}
_EXP1 = {v: (tuple(p), w) for v, p, w in views_grid.GRID_VIEWS}
VIEWS = (("v30", "n30", tuple(range(30)), None),
         ("full_d", "n16") + _EXP1["full_d"],
         ("full_m", "n16") + _EXP1["full_m"],
         ("full_s", "n16") + _EXP1["full_s"],
         ("none", None) + _EXP1["none"])
VIEW_NAMES = tuple(v for v, _, _, _ in VIEWS)
EXP1_VIEWS = ("full_d", "full_m", "full_s", "none")
if (_EXP1["full_d"][0] != tuple(range(16)) or _EXP1["full_m"][0] != tuple(range(0, 16, 2))
        or _EXP1["full_s"][0] != (0, 4, 8, 12) or _EXP1["none"][0] != ()):
    raise RuntimeError("views_grid.GRID_VIEWS no longer matches INTERFACE §3")


def plan():
    """The view plan as JSON-ready lists [view, cache, positions, weight] (recorded in every run's identity)."""
    return [[v, c, list(p), w] for v, c, p, w in VIEWS]


def item_views(item):
    """[{"view", "cache", "positions", "weight"}] of an item, in plan order (the same five for every item)."""
    return [{"view": v, "cache": c, "positions": list(p), "weight": w} for v, c, p, w in VIEWS]


# ---------------------------------------------------------------- caches (INTERFACE §2)

def cache_paths(video_id, frames_dir=None):
    """{"n16": .npy path, "n30": .npy path} of a clip."""
    root = FRAMES_DIR if frames_dir is None else frames_dir
    vid = str(video_id)
    if not vid or os.sep in vid or vid in (".", ".."):
        raise ValueError("bad clip id %r" % (video_id,))
    return {c: os.path.join(root, c, DATASET, vid + ".npy") for c in CACHE_N}


def load_cache(npy_path, n, mmap=False):
    """(uint8 array [n, H, W, 3] in time order, meta) of an n-frame cache, with load_frames's checks plus t_rel_s."""
    arr = np.load(npy_path, mmap_mode="r" if mmap else None)
    meta_file = m2frames.meta_path(npy_path)
    with open(meta_file) as f:
        meta = json.load(f)
    if arr.ndim != 4 or arr.shape[0] != n or arr.shape[3] != 3 or arr.dtype != np.uint8:
        raise ValueError("%s: expected uint8 [%d, H, W, 3], got %s %s" % (npy_path, n, arr.dtype, arr.shape))
    for k in ("frame_indices", "fps", "total_frames", "t_rel_s"):
        if k not in meta:
            raise ValueError("%s: meta lacks %r" % (meta_file, k))
    for k in ("frame_indices", "t_rel_s"):
        if len(meta[k]) != n:
            raise ValueError("%s: %d %s, expected %d" % (meta_file, len(meta[k]), k, n))
    return arr, meta


# ---------------------------------------------------------------- view record (INTERFACE §3)

def view_record_n(positions, meta, grid):
    """vlm2vcdm.views.view_record's formula for a cache of `grid` frames (copied, not imported: that function
    accepts only 16-frame caches)."""
    positions = [int(p) for p in positions]
    idx = meta.get("frame_indices")
    if idx is None or len(idx) != grid:
        raise ValueError("frame cache meta must list %d frame indices" % grid)
    if positions != sorted(set(positions)) or any(p < 0 or p >= grid for p in positions):
        raise ValueError("positions must be sorted, distinct and within 0..%d: %r" % (grid - 1, positions))
    n = len(positions)
    if n % 2:
        raise ValueError("odd frame count %d" % n)
    rec = {"n_frames": n, "positions": positions, "covered_share": 0.0, "start_share": None,
           "mean_gap_seconds": None, "order_known": 1}
    if n:
        span = float(meta["total_frames"] - 1)
        first, last = idx[positions[0]], idx[positions[-1]]
        rec["covered_share"] = round((last - first) / span, 6)
        rec["start_share"] = round(first / span, 6)
        rec["mean_gap_seconds"] = round((last - first) / float(meta["fps"]) / (n - 1), 6)
    return rec


def view_record(view, positions, meta):
    """(view record, r as 4 floats) of a row; meta is the JSON of the view's cache (none: the n16 cache's)."""
    if view == "v30":
        rec = view_record_n(positions, meta, CACHE_N["n30"])
        return rec, [float(x) for x in route2.record_vector(rec)]
    if view not in EXP1_VIEWS:
        raise ValueError("unknown view %r" % (view,))
    return views_grid.view_record(positions, meta)


def frame_times(positions, meta):
    """t_rel_s of the frames shown (seconds from the clip start); [] for none."""
    t = meta["t_rel_s"]
    return [float(t[int(p)]) for p in positions]
