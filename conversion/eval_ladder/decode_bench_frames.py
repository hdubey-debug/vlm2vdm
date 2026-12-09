"""Frame caches of the film15 clip windows (INTERFACE.md §2 with erratum E1): frames/n16/film15/<clip_id>.{npy,json},
frames/n30/film15/<clip_id>.{npy,json}, frames/source_hashes.json and frames/decode_report.json.

  cd film15_eval
  srun --partition=compute --exclude='compute[005-007]' --cpus-per-task=32 --mem=96G --time=0:30:00 \
      env PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD/tmp XDG_CACHE_HOME=$PWD/.cache \
      <Tarsier venv python> decode_bench_frames.py run --workers 32 [--clips c001,c002]
  /usr/bin/python3 decode_bench_frames.py status

Interpreter (E1): "run" refuses any interpreter but the Tarsier venv (TARSIER_VENV, checked by sys.prefix). Under it,
PyAV + to_rgb gave frames bitwise equal to Exp 1's decord path (Tarsier sample_video).

Source: <VIDEO_DIR>/<youtube_id>.mp4, VIDEO_DIR from benchmark/tools/decode_frames.py. Its own sha256 is recorded as
source_mp4_sha256 in both cache JSONs and in frames/source_hashes.json (E1; local_videos.json holds embedding-file
hashes, not mp4 hashes).

Frame-range rule, one rule for n16 and n30. The source is decoded from its first packet with PyAV (no seek), as the
benchmark tool decodes it. Decoded frame k (0-based, decoder output order, presentation times strictly increasing)
has presentation time t_k = (pts_k - stream.start_time) * time_base, an exact rational number. The clip window
("the video") is the frames with start_s <= t_k < start_s + 15, i.e. frames a .. a + W - 1 with a =
window_start_frame and W = total_frames (359 or 360 at 23.976 fps). Guards (a failed guard = no cache): the first
window frame starts less than one frame period after start_s; the last starts less than two frame periods before
start_s + 15 (the 120 s source files end about 5 ms before 120 s); no two consecutive window frames are more than 1.5
periods apart.

Sampler: Tarsier's own _sample_frame_indices_v1, loaded from its file (the function that sample_video runs for
vlm2vcdm/frames.py's SAMPLER, v1). It is applied to the window as sample_video applies it to [start_frame,
end_frame]: window-relative indices j_i = round(i (W - 1) / (n - 1)), i = 0..n-1, first and last window frame
included, for n = 16 and n = 30. Both are even, so force_frames_n_divisible = 2 adds no padding.

Pixels: native size, uint8 RGB. Each chosen frame is converted by benchmark/tools/decode_frames.to_rgb (the frame's
own matrix and range -> full-range RGB, as the ffmpeg CLI does and as the benchmark's 2 fps frames were made). The
source is decoded twice: pass 1 for the times, pass 2 for the chosen frames, whose times must equal pass 1's.

Content anchor (E1). The benchmark's own 2 fps frames, benchmark/frames/<clip_id>/ (what the annotators saw), each
show one source frame: by the benchmark tool's index rule (its pick_indices: the frame with the largest presentation
time <= start_s + t + 1e-6, t = 0.0, 0.5, ..., 14.5). Every one of those 30 source frames must have the time its
frames.json records (t_actual_abs, within 1e-6 s), so both sides name the same frames. The frames compared are the
source frames both share: the benchmark frames whose source frame lies in the window (29 or 30; the t = 0 frame
usually starts just before start_s). Each is converted here (to_rgb) and compared with the benchmark JPEG; the clip's
MAD = mean |difference| over all their pixels and channels. MAD > 3.0 levels (or a time mismatch) is an error: no
cache for that clip. MADs and their distribution go to frames/decode_report.json.

Cache (SPEC §2 format; the window is described as the whole video): <clip_id>.npy = uint8 [n, H, W, 3] and
<clip_id>.json with the keys of Exp 1's caches: video (= clip_id), n_frames, frame_indices (window-relative), fps
(stream average rate), total_frames (= W), duration_s (= W / fps), height, width, decode_s, sampler
(vlm2vcdm frames.SAMPLER_NOTE). Extra keys: source_frame_indices (absolute, = window_start_frame + frame_indices),
window_start_frame, t_rel_s (t_k - start_s of each frame, in seconds), youtube_id, start_s, source_mp4_sha256,
anchor_mad, anchor_n_frames, anchor_max_time_err_s and window_rule.
Writes are atomic: the .npy first, then the .json, each to a temporary name and then renamed. A cache counts only when
both files exist, so a rerun skips finished caches (their hash and anchor are read back from their JSON). Events go
to logs/decode_bench_<job>.jsonl. source_hashes.json and decode_report.json cover all 500 clips after every run. The
exit code is 1 if any clip of the run failed.
"""
import argparse
import collections
import fractions
import importlib.util
import json
import os
import resource
import socket
import sys
import time

sys.dont_write_bytecode = True          # never write bytecode into vlm2vcdm, benchmark or the Tarsier code
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import av  # noqa: E402
import numpy as np  # noqa: E402
import PIL  # noqa: E402
from PIL import Image  # noqa: E402

_SEMESTER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SEMESTER not in sys.path:
    sys.path.append(_SEMESTER)
from vlm2vcdm import frames as m2_frames  # noqa: E402
from vlm2vcdm import readout as m2_readout  # noqa: E402       (numpy only; TARSIER_DIR)


def _load(name, path):
    """Import a file under a private module name (never via sys.path: benchmark/tools/decode_frames.py would collide
    with vcdm_typed's decode_frames, and the Tarsier code folder holds generic package names)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BENCH_TOOL = os.path.join(_SEMESTER, "benchmark", "tools", "decode_frames.py")
_BENCH = _load("film15_eval_bench_decode_frames", BENCH_TOOL)
TARSIER_UTILS = os.path.join(m2_readout.TARSIER_DIR, "dataset", "custom_data_parsers", "utils.py")
TARSIER_V1 = _load("film15_eval_tarsier_parser_utils", TARSIER_UTILS)._sample_frame_indices_v1
# The Tarsier python of vcdm_typed/SPEC.md (torch, transformers, decord; PyAV 15.1.0); its bin/python links to
# /usr/bin/python3.9, so the venv is recognised by sys.prefix, not by the executable's real path.
TARSIER_VENV = os.environ.get("VLM2VDM_ROOT", ".") + "/01-video-language-models/tarsier2/venv/tarsier2_venv"
TARSIER_PYTHON = TARSIER_VENV + "/bin/python"

PKG_DIR = _BENCH.canon(os.path.dirname(os.path.abspath(__file__)))
SEMESTER_DIR = os.path.dirname(PKG_DIR)
VIDEO_DIR = _BENCH.VIDEO_DIR
FRAMES_DIR = os.path.join(PKG_DIR, "frames")
SOURCE_HASHES = os.path.join(FRAMES_DIR, "source_hashes.json")
DECODE_REPORT = os.path.join(FRAMES_DIR, "decode_report.json")
LOG_DIR = os.path.join(PKG_DIR, "logs")
CLIPS = os.path.join(SEMESTER_DIR, "benchmark", "release", "film15", "data", "clips.jsonl")
BENCH_FRAMES_DIR = os.path.join(SEMESTER_DIR, "benchmark", "frames")
CLIP_SECONDS = 15
NS = (16, 30)
ANCHOR_MAX_MAD = 3.0                    # INTERFACE E1: per-clip mean absolute difference, levels
ANCHOR_TIME_TOL_S = 1e-6
WINDOW_RULE = ("PyAV decode from the first packet, no seek; frame k has t_k = (pts_k - stream.start_time) * time_base "
               "(exact); window = frames with start_s <= t_k < start_s + 15; frame_indices count from the first window "
               "frame (window_start_frame); total_frames = window frames; indices = Tarsier "
               "_sample_frame_indices_v1(total_frames, n); t_rel_s = t_k - start_s")
ANCHOR_RULE = ("benchmark/frames/<clip_id>/frames.json frame t shows source frame pick_indices(times, start_s + t) of "
               "benchmark/tools/decode_frames.py (largest presentation time <= start_s + t + 1e-6), whose time must equal "
               "its t_actual_abs within 1e-6 s; compared: the frames whose source frame lies in the window, converted by "
               "to_rgb, against the benchmark JPEG; MAD = mean |difference| over all their pixels and channels; a clip "
               "passes if MAD <= 3.0 (INTERFACE E1)")


class WindowError(ValueError):
    """The source does not give a complete clip window."""


class AnchorError(ValueError):
    """The decoded frames cannot be matched to, or do not match, the benchmark's own frames (INTERFACE E1)."""


def cache_paths(n, clip_id):
    npy = os.path.join(FRAMES_DIR, "n%d" % n, "film15", clip_id + ".npy")
    return npy, m2_frames.meta_path(npy)


def cache_complete(n, clip_id):
    return all(os.path.exists(p) for p in cache_paths(n, clip_id))


def window_bounds(times, start_s, seconds=CLIP_SECONDS):
    """(a, W): first index and number of the frames with start_s <= t < start_s + seconds (times increasing)."""
    lo = fractions.Fraction(start_s)
    hi = lo + seconds
    inside = [k for k, t in enumerate(times) if lo <= t < hi]
    if not inside:
        raise WindowError("no frame in [%s, %s)" % (lo, hi))
    if inside[-1] - inside[0] + 1 != len(inside):
        raise WindowError("the window frames are not contiguous")
    return inside[0], len(inside)


def check_window(times, a, w, start_s, fps, seconds=CLIP_SECONDS):
    """Raise WindowError unless frames a .. a+w-1 cover [start_s, start_s + seconds): the first starts < 1 period after
    start_s, the last < 2 periods before the end, and no two consecutive frames are > 1.5 periods apart."""
    period = 1 / fractions.Fraction(fps)
    lo = fractions.Fraction(start_s)
    hi = lo + seconds
    win = times[a:a + w]
    if win[0] - lo >= period:
        raise WindowError("the first window frame starts %.4f s after start_s" % float(win[0] - lo))
    if hi - win[-1] >= 2 * period:
        raise WindowError("the last window frame starts %.4f s before the window end" % float(hi - win[-1]))
    if w > 1 and max(b - x for x, b in zip(win, win[1:])) > fractions.Fraction(3, 2) * period:
        raise WindowError("a gap of %.4f s inside the window" % float(max(b - x for x, b in zip(win, win[1:]))))


def v1_positions(w, n):
    """Window-relative indices of Tarsier's v1 sampler for a window of w frames, called as sample_video calls it."""
    out = [int(j) for j in TARSIER_V1(w, n, False, m2_frames.SAMPLER)]
    if len(out) != n or out != sorted(set(out)) or out[0] != 0 or out[-1] != w - 1:
        raise WindowError("v1 gave %r for a window of %d frames and n = %d" % (out, w, n))
    return out


def _stream(ct):
    st = ct.streams.video[0]
    st.codec_context.thread_count = 1          # one thread per worker process, as the benchmark tool
    return st, st.start_time or 0, st.time_base


def frame_times(src, stop):
    """Pass 1: exact presentation times of the decoded frames in order, up to and including the first at or after
    `stop`; and the stream's average rate, height and width."""
    times = []
    with av.open(src) as ct:
        st, t0, tb = _stream(ct)
        info = {"fps": st.average_rate, "height": int(st.codec_context.height), "width": int(st.codec_context.width)}
        for fr in ct.decode(st):
            if fr.pts is None:
                raise WindowError("a decoded frame has no pts")
            t = fractions.Fraction(fr.pts - t0) * tb
            if times and t <= times[-1]:
                raise WindowError("non-increasing frame times %.6f -> %.6f" % (float(times[-1]), float(t)))
            times.append(t)
            if t >= stop:
                break
    return times, info


def grab(src, wanted, times):
    """Pass 2: {k: RGB uint8 [H, W, 3]} of the decoded frames k in `wanted`; their times must equal pass 1's."""
    out, last = {}, max(wanted)
    with av.open(src) as ct:
        st, t0, tb = _stream(ct)
        for k, fr in enumerate(ct.decode(st)):
            if k in wanted:
                if fractions.Fraction(fr.pts - t0) * tb != times[k]:
                    raise WindowError("frame %d: pass 2 time differs from pass 1" % k)
                out[k] = _BENCH.to_rgb(fr)
            if k >= last:
                break
    if len(out) != len(wanted):
        raise WindowError("pass 2 gave %d of %d frames" % (len(out), len(wanted)))
    return out


def benchmark_frames(clip, times, a, w):
    """The benchmark's 2 fps frames of a clip as source frames (benchmark tool's index rule), checked against the
    times its frames.json records: ([(source index, JPEG path)] of the frames inside the window, max time error s)."""
    d = os.path.join(BENCH_FRAMES_DIR, clip["clip_id"])
    with open(os.path.join(d, "frames.json")) as f:
        fj = json.load(f)
    if (fj["clip_id"], fj["video_id"], fj["start_s"]) != (clip["clip_id"], clip["youtube_id"], clip["start_s"]):
        raise AnchorError("frames.json names %s/%s/%s" % (fj["clip_id"], fj["video_id"], fj["start_s"]))
    start = float(clip["start_s"])
    idx = [int(k) for k in _BENCH.pick_indices([float(t) for t in times], [start + fr["t"] for fr in fj["frames"]])]
    err = max(abs(float(times[k]) - fr["t_actual_abs"]) for k, fr in zip(idx, fj["frames"]))
    if err > ANCHOR_TIME_TOL_S:
        raise AnchorError("benchmark frame times differ from this decode by up to %.6f s" % err)
    shared = [(k, os.path.join(d, fr["file"])) for k, fr in zip(idx, fj["frames"]) if a <= k < a + w]
    if not shared:
        raise AnchorError("no benchmark frame lies in the window")
    return shared, err


def anchor_mad(rgb, shared):
    """Mean absolute difference (levels) between the decoded frames and the benchmark JPEGs over all pixels."""
    total, count = 0, 0
    for k, path in shared:
        with Image.open(path) as im:
            jpg = np.asarray(im.convert("RGB"))
        if jpg.shape != rgb[k].shape:
            raise AnchorError("benchmark JPEG %s is %s, the decoded frame %s" % (path, jpg.shape, rgb[k].shape))
        total += int(np.abs(rgb[k].astype(np.int16) - jpg.astype(np.int16)).sum())
        count += jpg.size
    return total / count


def build_meta(clip, n, rel, a, w, times, fps, shape, decode_s, mp4_sha, anchor):
    start = fractions.Fraction(clip["start_s"])
    return {"video": clip["clip_id"], "n_frames": n, "frame_indices": list(rel), "fps": fps, "total_frames": w,
            "duration_s": w / fps, "height": int(shape[1]), "width": int(shape[2]), "decode_s": decode_s,
            "sampler": m2_frames.SAMPLER_NOTE, "source_frame_indices": [a + j for j in rel], "window_start_frame": a,
            "t_rel_s": [float(times[a + j] - start) for j in rel], "youtube_id": clip["youtube_id"],
            "start_s": clip["start_s"], "source_mp4_sha256": mp4_sha, "anchor_mad": anchor["mad"],
            "anchor_n_frames": anchor["n_frames"], "anchor_max_time_err_s": anchor["max_time_err_s"],
            "window_rule": WINDOW_RULE}


def write_cache(n, clip_id, arr, meta):
    npy, js = cache_paths(n, clip_id)
    os.makedirs(os.path.dirname(npy), exist_ok=True)
    tmp = npy + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, npy)
    with open(js + ".tmp", "w") as f:
        json.dump(meta, f)
    os.replace(js + ".tmp", js)


def _decode(clip, todo, t_start):
    src = os.path.join(VIDEO_DIR, clip["youtube_id"] + ".mp4")
    mp4_sha = _BENCH.sha256_file(src)
    start = clip["start_s"]
    if clip["end_s"] - start != CLIP_SECONDS:
        return {"status": "failed", "mp4_sha256": mp4_sha, "error": "the clip is not %d s long" % CLIP_SECONDS}
    times, info = frame_times(src, fractions.Fraction(start) + CLIP_SECONDS)
    a, w = window_bounds(times, start)
    check_window(times, a, w, start, info["fps"])
    shared, t_err = benchmark_frames(clip, times, a, w)
    picks = {n: v1_positions(w, n) for n in todo}
    rgb = grab(src, {a + j for js in picks.values() for j in js} | {k for k, _ in shared}, times)
    anchor = {"mad": anchor_mad(rgb, shared), "n_frames": len(shared), "max_time_err_s": t_err}
    fps = float(info["fps"])
    out = {"mp4_sha256": mp4_sha, "anchor": anchor, "window_start_frame": a, "total_frames": w,
           "height": info["height"], "width": info["width"], "fps": fps}
    if anchor["mad"] > ANCHOR_MAX_MAD:
        return dict(out, status="failed", error="content anchor: MAD %.4f > %.1f (INTERFACE E1)" % (
            anchor["mad"], ANCHOR_MAX_MAD))
    for n in todo:
        arr = np.stack([rgb[a + j] for j in picks[n]])
        if arr.dtype != np.uint8 or arr.shape != (n, info["height"], info["width"], 3):
            raise WindowError("array %s %s; the source is %dx%d" % (arr.dtype, arr.shape, info["width"], info["height"]))
        meta = build_meta(clip, n, picks[n], a, w, times, fps, arr.shape, time.perf_counter() - t_start, mp4_sha, anchor)
        write_cache(n, clip["clip_id"], arr, meta)
    return dict(out, status="ok", written=list(todo))


def cached_values(clip_id):
    """Hash, anchor and window of a clip whose caches both exist, from their JSON (they must agree)."""
    metas = []
    for n in NS:
        with open(cache_paths(n, clip_id)[1]) as f:
            metas.append(json.load(f))
    keys = ("source_mp4_sha256", "anchor_mad", "anchor_n_frames", "anchor_max_time_err_s", "window_start_frame",
            "total_frames", "height", "width", "fps")
    if any(m.get(k) != metas[0].get(k) for m in metas[1:] for k in keys):
        raise ValueError("%s: the n16 and n30 cache JSONs disagree" % clip_id)
    m = metas[0]
    return {"mp4_sha256": m["source_mp4_sha256"], "window_start_frame": m["window_start_frame"],
            "total_frames": m["total_frames"], "height": m["height"], "width": m["width"], "fps": m["fps"],
            "anchor": {"mad": m["anchor_mad"], "n_frames": m["anchor_n_frames"],
                       "max_time_err_s": m["anchor_max_time_err_s"]}}


def decode_clip(clip):
    """Decode one clip's missing caches. Returns an event; never raises."""
    t_start = time.perf_counter()
    ev = {"clip_id": clip["clip_id"], "youtube_id": clip["youtube_id"], "status": None, "error": None,
          "host": socket.gethostname(), "pid": os.getpid()}
    try:
        todo = [n for n in NS if not cache_complete(n, clip["clip_id"])]
        if todo:
            ev.update(_decode(clip, todo, t_start))
        else:
            ev.update(cached_values(clip["clip_id"]), status="cached")
    except Exception as exc:  # noqa: BLE001 - one broken clip must not stop the others
        ev["status"], ev["error"] = "failed", "%s: %s" % (type(exc).__name__, exc)
    ev["seconds"] = round(time.perf_counter() - t_start, 3)
    ev["rss_peak_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    ev["time"] = time.time()
    return ev


def read_clips(only=None):
    with open(CLIPS) as f:
        clips = [json.loads(line) for line in f if line.strip()]
    if only:
        known = {c["clip_id"] for c in clips}
        unknown = sorted(set(only) - known)
        if unknown:
            raise SystemExit("unknown clip ids: %s" % unknown)
        clips = [c for c in clips if c["clip_id"] in set(only)]
    return clips


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    os.replace(path + ".tmp", path)


def distribution(values):
    v = np.sort(np.asarray(values, dtype=np.float64))
    if not len(v):
        return {"n": 0}
    q = {"p%02d" % p: float(np.percentile(v, p)) for p in (1, 5, 25, 50, 75, 95, 99)}
    edges = [0.25 * i for i in range(13)]                     # 0, 0.25, ..., 3.0 levels
    hist = collections.Counter(min(int(x // 0.25), 12) for x in v)
    return dict(n=int(len(v)), min=float(v[0]), mean=float(v.mean()), max=float(v[-1]), **q,
                hist_bins=["[%.2f, %.2f)" % (lo, lo + 0.25) for lo in edges[:-1]] + [">= 3.00"],
                hist=[hist.get(i, 0) for i in range(13)])


def decoder_info():
    return {"python": sys.executable, "prefix": sys.prefix, "tarsier_venv": TARSIER_VENV,
            "av": av.__version__, "libav": {k: ".".join(map(str, v)) for k, v in av.library_versions.items()},
            "numpy": np.__version__, "pillow": PIL.__version__}


def write_reports(clips, events, run_info):
    """frames/source_hashes.json and frames/decode_report.json over every clip: this run's event, else the clip's
    existing caches, else 'missing'."""
    per_clip, hashes = {}, {}
    for c in clips:
        cid = c["clip_id"]
        ev = events.get(cid)
        if ev is None:
            if all(cache_complete(n, cid) for n in NS):
                ev = dict(cached_values(cid), status="cached")
            else:
                ev = {"status": "missing"}
        rec = {k: ev.get(k) for k in ("status", "error", "mp4_sha256", "window_start_frame", "total_frames", "height",
                                      "width", "fps", "seconds", "rss_peak_mb")}
        anchor = ev.get("anchor") or {}
        rec.update(anchor_mad=anchor.get("mad"), anchor_n_frames=anchor.get("n_frames"),
                   anchor_max_time_err_s=anchor.get("max_time_err_s"),
                   anchor_pass=None if anchor.get("mad") is None else anchor["mad"] <= ANCHOR_MAX_MAD,
                   caches={"n%d" % n: cache_complete(n, cid) for n in NS})
        per_clip[cid] = rec
        if ev.get("mp4_sha256"):
            hashes[cid] = {"youtube_id": c["youtube_id"], "sha256": ev["mp4_sha256"],
                           "bytes": os.path.getsize(os.path.join(VIDEO_DIR, c["youtube_id"] + ".mp4"))}
    write_json(SOURCE_HASHES, {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                               "rule": "sha256 of the source mp4 <video_dir>/<youtube_id>.mp4 (INTERFACE E1)",
                               "video_dir": VIDEO_DIR, "n_clips": len(hashes), "clips": hashes})
    ok = [r for r in per_clip.values() if r["caches"]["n16"] and r["caches"]["n30"]]
    pids = {}
    for ev in events.values():
        if ev.get("rss_peak_mb") is not None:
            pids[ev["pid"]] = max(pids.get(ev["pid"], 0.0), ev["rss_peak_mb"])
    report = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "decoder": decoder_info(), "run": run_info,
        "status": dict(collections.Counter(r["status"] for r in per_clip.values())),
        "caches": {"n%d" % n: sum(r["caches"]["n%d" % n] for r in per_clip.values()) for n in NS},
        "clips": len(per_clip),
        "failed": {cid: r["error"] for cid, r in per_clip.items() if r["status"] == "failed"},
        "missing": sorted(cid for cid, r in per_clip.items() if r["status"] == "missing"),
        "resolution": dict(collections.Counter("%dx%d" % (r["width"], r["height"]) for r in ok)),
        "fps": dict(collections.Counter(repr(r["fps"]) for r in ok)),
        "total_frames": dict(collections.Counter(str(r["total_frames"]) for r in ok)),
        "anchor": {"rule": ANCHOR_RULE, "max_mad": ANCHOR_MAX_MAD, "time_tolerance_s": ANCHOR_TIME_TOL_S,
                   "mad_distribution": distribution([r["anchor_mad"] for r in per_clip.values()
                                                     if r["anchor_mad"] is not None]),
                   "n_frames": dict(collections.Counter(str(r["anchor_n_frames"]) for r in per_clip.values()
                                                        if r["anchor_n_frames"] is not None)),
                   "max_time_err_s": max([r["anchor_max_time_err_s"] for r in per_clip.values()
                                          if r["anchor_max_time_err_s"] is not None] or [None])},
        "memory_this_run": {"workers": len(pids), "worker_peak_rss_mb_max": max(pids.values()) if pids else None,
                            "worker_peak_rss_mb_sum": round(sum(pids.values()), 1) if pids else None,
                            "note": "ru_maxrss of each worker process; the sum over workers is an upper bound on "
                                    "their concurrent total (pages shared after fork count once per worker)"},
        "window_rule": WINDOW_RULE, "sampler": m2_frames.SAMPLER_NOTE,
        "per_clip": per_clip,
    }
    write_json(DECODE_REPORT, report)
    return report


def check_interpreter():
    if os.path.realpath(sys.prefix) != os.path.realpath(TARSIER_VENV):
        raise SystemExit("INTERFACE E1: run the production decode under the Tarsier venv interpreter %s (sys.prefix "
                         "is %s)" % (TARSIER_PYTHON, sys.prefix))


def run(workers, only=None, log_dir=LOG_DIR):
    check_interpreter()
    all_clips = read_clips()
    clips = read_clips(only)
    os.makedirs(log_dir, exist_ok=True)
    tag = os.environ.get("SLURM_JOB_ID") or "local%d" % os.getpid()
    log_path = os.path.join(log_dir, "decode_bench_%s.jsonl" % tag)
    counts, events, t0 = collections.Counter(), {}, time.time()
    print("%d clips, %d workers, host %s, python %s, log %s" % (len(clips), workers, socket.gethostname(),
                                                                 sys.executable, log_path), flush=True)
    with open(log_path, "a") as log:
        def record(i, ev):
            log.write(json.dumps(ev) + "\n")
            log.flush()
            events[ev["clip_id"]] = ev
            counts[ev["status"]] += 1
            if ev["status"] == "failed":
                print("FAILED %s: %s" % (ev["clip_id"], ev["error"]), flush=True)
            if i % 25 == 0 or i == len(clips):
                print("%d/%d %s %.0f s" % (i, len(clips), dict(counts), time.time() - t0), flush=True)

        if workers > 1 and len(clips) > 1:
            import multiprocessing
            with multiprocessing.get_context("fork").Pool(min(workers, len(clips))) as pool:
                for i, ev in enumerate(pool.imap_unordered(decode_clip, clips, chunksize=1), 1):
                    record(i, ev)
        else:
            for i, clip in enumerate(clips, 1):
                record(i, decode_clip(clip))
    run_info = {"clips_in_run": len(clips), "workers": workers, "host": socket.gethostname(), "log": log_path,
                "seconds": round(time.time() - t0, 1), "counts": dict(counts),
                "slurm": {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURMD_NODENAME", "SLURM_CPUS_PER_TASK",
                                                         "SLURM_MEM_PER_NODE")}}
    report = write_reports(all_clips, events, run_info)
    summary = dict(counts, clips=len(clips), seconds=run_info["seconds"], caches=report["caches"],
                   mad=report["anchor"]["mad_distribution"].get("max"), log=log_path)
    print("summary " + json.dumps(summary, sort_keys=True), flush=True)
    return 1 if counts["failed"] else 0


def status():
    clips = read_clips()
    for n in NS:
        done = [c["clip_id"] for c in clips if cache_complete(n, c["clip_id"])]
        size = sum(os.path.getsize(p) for cid in done for p in cache_paths(n, cid))
        print("n%d: %d of %d clips cached (%.1f GB)%s" % (n, len(done), len(clips), size / 1e9, "" if len(done) == len(
            clips) else "; missing e.g. %s" % [c["clip_id"] for c in clips if c["clip_id"] not in set(done)][:5]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="decode every clip's missing caches (Tarsier venv interpreter only)")
    r.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    r.add_argument("--clips", default=None, help="comma list of clip ids (default: all 500)")
    sub.add_parser("status", help="count the finished caches")
    args = ap.parse_args()
    if args.cmd == "run":
        only = [c for c in args.clips.split(",") if c] if args.clips else None
        sys.exit(run(max(1, args.workers), only))
    status()


if __name__ == "__main__":
    main()
