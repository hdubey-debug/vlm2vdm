"""16-frame caches for vcdm_typed (SPEC §2, errata E3): decode every video the items reference.

  /usr/bin/python3 build_items.py plan            writes data/decode_list.jsonl (one line per video to decode)
  bash ops/launch_decode.sh [N]                    Slurm CPU array; task i runs
      <tarsier python> decode_frames.py run --task i --ntasks N --workers <cpus>
  /usr/bin/python3 decode_frames.py status         cached / short / failed / to do per dataset, cache size
  /usr/bin/python3 build_items.py final            keeps items with a cache, drops (and logs) the rest

Sampler: Tarsier's v1 sampler exactly as ../vlm2vcdm/frames.py uses it (frames.SAMPLER, sample_video, 16 frames,
uniform, first and last frame included). Cache: <frames root>/<dataset>/<video_id>.npy = uint8 [16, H, W, 3] at the
decoded size, and <video_id>.json with the meta fields of the existing NExT-QA cache (video, n_frames,
frame_indices, fps, total_frames, duration_s, height, width, decode_s, sampler). NExT-QA test videos keep the
Milestone 2 cache in 06-datasets/nextqa/frames16, which this script refuses to write into.
Perception Test cut videos (cut map value > 0; -1 = no cut): only frames [0, cut) are sampled (sample_video's
end_frame = cut - 1 is inclusive); the meta has total_frames = cut and duration_s = cut / fps, the clip actually
posed, plus video_total_frames (the file's real length) and cut_frame (errata E3).
A video whose sampler returns fewer than 16 frame indices gets no cache (status "short"). Tarsier pads an odd image
count with black frames, so the indices are counted, not the images.
Writes are atomic: .npy first, then .json, each through a temporary file and a rename. A cache counts as present
only when both files exist, so a killed or timed-out task resumes cleanly (skip-existing).
Array task i of N owns the videos with SHA-256("vcdm1|decode_slice|<dataset>/<video_id>") mod N == i. Each task
appends to its own event log logs/decode/decode_<job>_task<i>of<N>.jsonl (status ok, cached, short or failed);
build_items.py final merges the logs. "run" needs the Tarsier code on PYTHONPATH (its sampler, and decord).
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import socket
import sys
import time

import numpy as np

sys.dont_write_bytecode = True          # never write bytecode into ../vlm2vcdm or the Tarsier code folder
PKG_DIR = os.path.dirname(os.path.abspath(__file__))
SEMESTER_DIR = os.path.dirname(PKG_DIR)
if SEMESTER_DIR not in sys.path:
    sys.path.insert(0, SEMESTER_DIR)
from vlm2vcdm import frames as m2_frames  # noqa: E402

GRID = m2_frames.GRID
SAMPLER = m2_frames.SAMPLER
SAMPLER_NOTE = m2_frames.SAMPLER_NOTE
SCRATCH = os.environ.get("VLM2VDM_ROOT", ".")  # archived: was the cluster scratch root
DATA_ROOT = SCRATCH + "/06-datasets"
FRAMES_ROOT = DATA_ROOT + "/vlm2vcdm_train/frames16"
NEXTQA_TEST_FRAMES = DATA_ROOT + "/nextqa/frames16"
TARSIER_CODE = SCRATCH + "/01-video-language-models/tarsier2/code/tarsier"
TARSIER_PYTHON = SCRATCH + "/01-video-language-models/tarsier2/venv/tarsier2_venv/bin/python"
DECODE_LIST = os.path.join(PKG_DIR, "data", "decode_list.jsonl")
LOG_DIR = os.path.join(PKG_DIR, "logs", "decode")
DATASETS = ("nextqa", "perception_test", "lsvq", "videocon")
META_KEYS = ("video", "n_frames", "frame_indices", "fps", "total_frames", "duration_s", "height", "width",
             "decode_s", "sampler")
ENTRY_KEYS = ("key", "dataset", "video_id", "src", "cut", "npy")
FAILED = ("short", "failed")


def sha_int(*parts):
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest(), 16)


def task_of(key, n_tasks):
    return sha_int("vcdm1", "decode_slice", key) % n_tasks


def cache_path(dataset, video_id, frames_root=FRAMES_ROOT):
    if dataset not in DATASETS:
        raise ValueError("unknown dataset %r" % (dataset,))
    vid = str(video_id)
    if not vid or vid in (".", "..") or "/" in vid:
        raise ValueError("video id %r cannot name a cache file" % (video_id,))
    return os.path.join(frames_root, dataset, vid + ".npy")


def meta_path(npy):
    return m2_frames.meta_path(npy)


def normalize_cut(value):
    """Cut map value -> None (no cut) or the cut frame (an int > 0). -1 means no cut."""
    if value is None or (type(value) is int and value == -1):
        return None
    if type(value) is not int or value <= 0:
        raise ValueError("a cut frame is -1 (no cut) or a positive integer, got %r" % (value,))
    return value


def check_output_path(npy, frames_root):
    real = os.path.realpath(npy)
    if real.startswith(os.path.realpath(NEXTQA_TEST_FRAMES) + os.sep):
        raise ValueError("%s: the Milestone 2 NExT-QA test cache is reused as is and never written" % npy)
    if not real.startswith(os.path.realpath(frames_root) + os.sep) or not npy.endswith(".npy"):
        raise ValueError("%s: not a .npy file under the frames root %s" % (npy, frames_root))


def check_entry(e, frames_root):
    if not isinstance(e, dict) or set(e) != set(ENTRY_KEYS):
        raise ValueError("a decode list entry has exactly the keys %s: %r" % (ENTRY_KEYS, e))
    if e["key"] != "%s/%s" % (e["dataset"], e["video_id"]):
        raise ValueError("%r: key must be <dataset>/<video_id>" % (e["key"],))
    if e["npy"] != cache_path(e["dataset"], e["video_id"], frames_root):
        raise ValueError("%s: npy %s is not the cache path under %s" % (e["key"], e["npy"], frames_root))
    if e["cut"] is not None and (type(e["cut"]) is not int or e["cut"] <= 0):
        raise ValueError("%s: cut must be null or a positive integer, got %r" % (e["key"], e["cut"]))
    check_output_path(e["npy"], frames_root)


def build_meta(video_id, frame_indices, fps, total, height, width, decode_s, cut):
    """Cache meta; with a cut, total_frames and duration_s describe the posed clip [0, cut) (errata E3)."""
    posed = total if cut is None else cut
    meta = {"video": str(video_id), "n_frames": GRID, "frame_indices": [int(i) for i in frame_indices],
            "fps": float(fps), "total_frames": int(posed), "duration_s": posed / fps if fps else None,
            "height": int(height), "width": int(width), "decode_s": float(decode_s), "sampler": SAMPLER_NOTE}
    if cut is not None:
        meta["video_total_frames"] = int(total)
        meta["cut_frame"] = int(cut)
    return meta


def cache_complete(npy):
    return os.path.exists(npy) and os.path.exists(meta_path(npy))


def check_cache(npy):
    """Cheap check of a finished cache (array header and meta only): None if fine, else the problem."""
    try:
        arr = np.load(npy, mmap_mode="r")
        shape, dtype = arr.shape, arr.dtype
        del arr
        with open(meta_path(npy)) as f:
            meta = json.load(f)
    except Exception as exc:  # noqa: BLE001 - any unreadable file is reported, not raised
        return "unreadable: %s: %s" % (type(exc).__name__, exc)
    if len(shape) != 4 or shape[0] != GRID or shape[3] != 3 or dtype != np.uint8:
        return "array %s %s, expected uint8 [16, H, W, 3]" % (dtype, shape)
    missing = [k for k in META_KEYS if k not in meta]
    if missing:
        return "meta lacks %s" % missing
    idx = meta["frame_indices"]
    if len(idx) != GRID or idx[0] < 0 or idx[-1] >= meta["total_frames"] or any(b <= a for a, b in zip(idx, idx[1:])):
        return "frame indices %r do not fit %r frames" % (idx, meta["total_frames"])
    if [meta["height"], meta["width"]] != [shape[1], shape[2]]:
        return "meta size %sx%s differs from the array %s" % (meta["width"], meta["height"], shape)
    if "cut_frame" in meta and meta["total_frames"] != meta["cut_frame"]:
        return "cut video whose total_frames is not the cut"
    return None


def write_npy_atomic(path, arr):
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


_SAMPLE_VIDEO = []


def _sample_video():
    if not _SAMPLE_VIDEO:
        from dataset.custom_data_parsers.utils import sample_video
        _SAMPLE_VIDEO.append(sample_video)
    return _SAMPLE_VIDEO[0]


def _decode(e, t0):
    import decord
    sample_video = _sample_video()
    src, cut, npy = e["src"], e["cut"], e["npy"]
    if not os.path.isfile(src):
        return {"status": "failed", "error": "source video missing: %s" % src}
    vr = decord.VideoReader(src, num_threads=1)          # fps and frame count as frames.decode_clip reads them
    fps, total = float(vr.get_avg_fps()), len(vr)
    del vr
    window = {}
    if cut is not None:
        if cut > total:
            return {"status": "failed", "error": "cut frame %d beyond the video's %d frames" % (cut, total)}
        window = {"start_frame": 0, "end_frame": cut - 1}  # inclusive end: frames [0, cut)
    imgs, idx = sample_video(src, n_frames=GRID, is_training=False, video_sampling_strategy=SAMPLER,
                             return_frame_ids=True, **window)
    if len(idx) != GRID:
        return {"status": "short", "n_frames_sampled": len(idx),
                "error": "%d decodable frames in [0, %d)" % (len(idx), total if cut is None else cut)}
    arr = np.stack([np.asarray(f.convert("RGB")) for f in imgs]).astype(np.uint8)
    if arr.shape[0] != GRID:
        return {"status": "failed", "error": "sampler gave %d images for %d indices" % (arr.shape[0], GRID)}
    meta = build_meta(e["video_id"], idx, fps, total, arr.shape[1], arr.shape[2], time.perf_counter() - t0, cut)
    os.makedirs(os.path.dirname(npy), exist_ok=True)
    write_npy_atomic(npy, arr)
    write_json_atomic(meta_path(npy), meta)
    return {"status": "ok", "n_frames_sampled": GRID, "height": meta["height"], "width": meta["width"]}


def decode_entry(e):
    """Decode one video into its cache unless it is already there. Returns an event; never raises."""
    t0 = time.perf_counter()
    ev = {"key": e["key"], "dataset": e["dataset"], "video_id": e["video_id"], "src": e["src"], "cut": e["cut"],
          "status": None, "n_frames_sampled": None, "error": None, "host": socket.gethostname(), "pid": os.getpid()}
    try:
        if cache_complete(e["npy"]):
            ev["status"] = "cached"
        else:
            ev.update(_decode(e, t0))
    except Exception as exc:  # noqa: BLE001 - one broken video must not stop the task
        ev["status"], ev["error"] = "failed", "%s: %s" % (type(exc).__name__, exc)
    ev["seconds"] = round(time.perf_counter() - t0, 3)
    ev["time"] = time.time()
    return ev


def load_list(path, frames_root):
    entries, seen = [], set()
    with open(path) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            e = json.loads(line)
            try:
                check_entry(e, frames_root)
            except ValueError as exc:
                raise ValueError("%s line %d: %s" % (path, n, exc))
            if e["key"] in seen:
                raise ValueError("%s line %d: duplicate key %s" % (path, n, e["key"]))
            seen.add(e["key"])
            entries.append(e)
    return entries


def load_events(log_dir):
    """The last event of every video key over all task logs (a torn last line of a killed task is ignored)."""
    last = {}
    for p in sorted(glob.glob(os.path.join(log_dir, "*.jsonl"))):
        with open(p) as f:
            for line in f:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                k = ev.get("key") if isinstance(ev, dict) else None
                if k is not None and (k not in last or ev.get("time", 0) >= last[k].get("time", 0)):
                    last[k] = ev
    return last


def _record(log, ev, counts, i, n, t0):
    log.write(json.dumps(ev) + "\n")
    log.flush()
    counts[ev["status"]] += 1
    if ev["status"] in FAILED:
        print("%s %s: %s" % (ev["status"], ev["key"], ev["error"]), flush=True)
    if i % 25 == 0 or i == n:
        print("%d/%d %s %.0f s" % (i, n, dict(counts), time.time() - t0), flush=True)


def run(list_path, task, n_tasks, workers, log_dir, frames_root):
    if not 0 <= task < n_tasks:
        raise SystemExit("task %d outside 0..%d" % (task, n_tasks - 1))
    entries = [e for e in load_list(list_path, frames_root) if task_of(e["key"], n_tasks) == task]
    os.makedirs(log_dir, exist_ok=True)
    tag = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID") or "local%d" % os.getpid()
    log_path = os.path.join(log_dir, "decode_%s_task%dof%d.jsonl" % (tag, task, n_tasks))
    counts, t0 = collections.Counter(), time.time()
    print("task %d of %d: %d videos, %d workers, host %s, log %s" % (
        task, n_tasks, len(entries), workers, socket.gethostname(), log_path), flush=True)
    with open(log_path, "a") as log:
        if workers > 1 and len(entries) > 1:
            import multiprocessing
            with multiprocessing.Pool(workers, maxtasksperchild=50) as pool:
                for i, ev in enumerate(pool.imap_unordered(decode_entry, entries, chunksize=1), 1):
                    _record(log, ev, counts, i, len(entries), t0)
        else:
            for i, e in enumerate(entries, 1):
                _record(log, decode_entry(e), counts, i, len(entries), t0)
    summary = dict(counts, task=task, n_tasks=n_tasks, videos=len(entries), seconds=round(time.time() - t0, 1))
    print("summary " + json.dumps(summary, sort_keys=True), flush=True)
    return summary


def status(list_path, log_dir, frames_root):
    entries = load_list(list_path, frames_root)
    events = load_events(log_dir)
    by_ds, size = collections.defaultdict(collections.Counter), 0
    for e in entries:
        if cache_complete(e["npy"]):
            st = "cached"
            size += os.path.getsize(e["npy"]) + os.path.getsize(meta_path(e["npy"]))
        elif events.get(e["key"], {}).get("status") in FAILED:
            st = events[e["key"]]["status"]
        else:
            st = "to_do"
        by_ds[e["dataset"]][st] += 1
    total = collections.Counter()
    for ds in sorted(by_ds):
        total.update(by_ds[ds])
        print("%-16s %s" % (ds, dict(sorted(by_ds[ds].items()))))
    print("%-16s %s; cache size of the listed videos %.1f GB" % ("all", dict(sorted(total.items())), size / 1e9))
    return dict(total), size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="decode one array task's slice of the list")
    r.add_argument("--task", type=int, required=True)
    r.add_argument("--ntasks", type=int, required=True)
    r.add_argument("--workers", type=int, default=1)
    s = sub.add_parser("status", help="count cached / short / failed / to-do videos")
    for p in (r, s):
        p.add_argument("--list", default=DECODE_LIST)
        p.add_argument("--log_dir", default=LOG_DIR)
        p.add_argument("--frames_root", default=FRAMES_ROOT)
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.list, args.task, args.ntasks, max(1, args.workers), args.log_dir, args.frames_root)
    else:
        status(args.list, args.log_dir, args.frames_root)


if __name__ == "__main__":
    main()
