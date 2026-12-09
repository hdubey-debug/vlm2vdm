"""Download the clips from YouTube, cut them, and optionally take their 30 frames at 2 fps.

This is the only part of the package that uses outside programs: yt-dlp and ffmpeg (and ffprobe, which comes with
ffmpeg, for --frames). Videos are not part of the benchmark; they stay on YouTube and may disappear.

Layout of the output folder:
    clips/<clip_id>.mp4                  [start_s, start_s + 15) of the video, re-encoded (H.264)
    frames/<clip_id>/frame_00.0s.jpg     ... frame_14.5s.jpg (with --frames)
    fetch_report.json                    what happened in the last run (unavailable videos, failures)
    videos/<youtube_id>.<ext>            full downloads, deleted once all clips of the video are complete

Frame rule: frame_<t>s.jpg is the frame displayed at start_s + t, i.e. the last frame whose presentation time is
<= start_s + t (+ 1e-6 s), on the video stream's own timeline (time = (pts - stream start) x time base). Each video
is downloaded once; complete clips are skipped, so an interrupted run can simply be started again.
"""
import bisect
import concurrent.futures
import json
import os
import shutil
import subprocess
import threading
import time
from fractions import Fraction

from . import NAME
from .data import CLIP_SECONDS, FRAME_NAMES, FRAME_TIMES

REPORT_FILE = "fetch_report.json"
YTDLP_FORMAT = "bv*[height<=720]+ba/b[height<=720]/bv*+ba/b"
VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov")
TIME_EPS = 1e-6
INSTALL_HINT = """fetch needs these programs on PATH, which were not found: {missing}
  yt-dlp:          python -m pip install -U yt-dlp   (https://github.com/yt-dlp/yt-dlp)
  ffmpeg, ffprobe: your system's package manager (apt, brew, conda, ...) or https://ffmpeg.org/download.html
Nothing was downloaded."""

# Indirections so that tests can replace the outside programs.
_run = subprocess.run
_which = shutil.which


class FetchError(Exception):
    pass


def required_tools(frames):
    return ("yt-dlp", "ffmpeg") + (("ffprobe",) if frames else ())


def _tail(text, n=3):
    lines = [x for x in (text or "").strip().splitlines() if x.strip()]
    return " | ".join(lines[-n:]) or "no message"


def _call(cmd):
    r = _run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if r.returncode != 0:
        raise FetchError("%s exited with %d: %s" % (os.path.basename(cmd[0]), r.returncode, _tail(r.stderr)))
    return r.stdout


def pick_frames(times, targets, eps=TIME_EPS):
    """For each target time, the index of the frame displayed then: the last frame with time <= target + eps.
    `times` are presentation times in seconds, strictly increasing. A target before the first frame, or more than
    one frame period after the last frame, is an error."""
    if any(b <= a for a, b in zip(times, times[1:])):
        raise FetchError("frame times are not strictly increasing")
    out = []
    for target in targets:
        i = bisect.bisect_right(times, target + eps) - 1
        if i < 0:
            raise FetchError("time %.3f s comes before the first frame (%.3f s)" % (target, times[0] if times else 0))
        if i == len(times) - 1 and (len(times) < 2 or target >= times[-1] + (times[-1] - times[-2])):
            raise FetchError("time %.3f s is past the end of the video (last frame %.3f s)" % (target, times[-1]))
        out.append(i)
    return out


def frame_times(ffprobe, src, until_s):
    """Presentation times (s) of the video frames from the start of `src` up to about `until_s`, in order."""
    out = _call([ffprobe, "-v", "error", "-select_streams", "v:0", "-read_intervals", "%%+%g" % until_s,
                 "-show_entries", "stream=time_base,start_pts:frame=pts,best_effort_timestamp", "-of", "json", src])
    try:
        data = json.loads(out)
        stream = data["streams"][0]
        num, den = stream["time_base"].split("/")
        tb = Fraction(int(num), int(den))
        start = int(stream.get("start_pts", 0))
        times = []
        for fr in data.get("frames", []):
            pts = fr.get("pts", fr.get("best_effort_timestamp"))
            if pts is None:
                raise FetchError("a video frame has no timestamp")
            times.append(float((int(pts) - start) * tb))
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise FetchError("could not read frame times from ffprobe (%s)" % e)
    if not times:
        raise FetchError("ffprobe listed no video frames")
    return times


def extract_frames(ffmpeg, ffprobe, src, start_s, dest):
    """Write the 30 frames of the clip starting at start_s into the new folder `dest` (atomic: a temporary folder
    is renamed when all 30 files are there)."""
    times = frame_times(ffprobe, src, start_s + CLIP_SECONDS + 1)
    chosen = pick_frames(times, [start_s + t for t in FRAME_TIMES])
    unique = sorted(set(chosen))
    tmp = dest + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    try:
        select = "select='%s',setpts=N/TB" % "+".join("eq(n\\,%d)" % i for i in unique)
        # setpts=N/TB puts the selected frames one second apart and -r 1 writes one file per second, so no frame
        # is duplicated or dropped whatever the default frame-rate handling of the installed ffmpeg is.
        _call([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", src, "-map", "0:v:0",
               "-vf", select, "-r", "1", "-frames:v", str(len(unique)), "-q:v", "2", "-start_number", "0",
               os.path.join(tmp, "%03d.jpg")])
        for name, idx in zip(FRAME_NAMES, chosen):
            numbered = os.path.join(tmp, "%03d.jpg" % unique.index(idx))
            if not os.path.isfile(numbered):
                raise FetchError("ffmpeg wrote fewer frames than asked (%d)" % len(unique))
            shutil.copyfile(numbered, os.path.join(tmp, name))
        for k in range(len(unique)):
            os.remove(os.path.join(tmp, "%03d.jpg" % k))
        shutil.rmtree(dest, ignore_errors=True)
        os.rename(tmp, dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def cut_clip(ffmpeg, src, start_s, dest):
    """[start_s, start_s + 15) of `src` as an H.264 mp4 (audio kept when present), written atomically."""
    tmp = dest + ".tmp"
    try:
        _call([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-ss", "%g" % start_s, "-i", src,
               "-t", "%g" % CLIP_SECONDS, "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "veryfast",
               "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", "-f", "mp4", tmp])
        os.replace(tmp, dest)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _downloaded(videos_dir, youtube_id):
    for ext in VIDEO_EXTS:
        path = os.path.join(videos_dir, youtube_id + ext)
        if os.path.isfile(path):
            return path
    return None


def download(ytdlp, youtube_id, videos_dir):
    """The full video, downloaded once (a file left by an earlier run is reused)."""
    path = _downloaded(videos_dir, youtube_id)
    if path:
        return path
    template = os.path.join(videos_dir.replace("%", "%%"), youtube_id + ".%(ext)s")
    _call([ytdlp, "--no-playlist", "--no-progress", "-f", YTDLP_FORMAT, "--merge-output-format", "mp4",
           "-o", template, "https://www.youtube.com/watch?v=" + youtube_id])
    path = _downloaded(videos_dir, youtube_id)
    if not path:
        raise FetchError("yt-dlp finished but no video file was found")
    return path


class Fetcher:
    def __init__(self, out_dir, frames, log):
        self.out = os.path.abspath(out_dir)
        self.frames = frames
        self.log = log
        self.tools = {t: _which(t) for t in required_tools(frames)}
        self.lock = threading.Lock()
        self.done = 0

    def clip_path(self, clip_id):
        return os.path.join(self.out, "clips", clip_id + ".mp4")

    def frames_dir(self, clip_id):
        return os.path.join(self.out, "frames", clip_id)

    def complete(self, clip_id):
        if not os.path.isfile(self.clip_path(clip_id)):
            return False
        return not self.frames or all(os.path.isfile(os.path.join(self.frames_dir(clip_id), n)) for n in FRAME_NAMES)

    def video(self, youtube_id, clips, total):
        """Fetch every clip of one video. Returns (results per clip, unavailable-video entry or None)."""
        results, unavailable = [], None
        try:
            src = download(self.tools["yt-dlp"], youtube_id, os.path.join(self.out, "videos"))
        except FetchError as e:
            unavailable = {"youtube_id": youtube_id, "clip_ids": [c["clip_id"] for c in clips], "error": str(e)}
            results = [{"clip_id": c["clip_id"], "youtube_id": youtube_id, "status": "unavailable", "error": str(e)}
                       for c in clips]
        else:
            for c in clips:
                stage = "cut"
                try:
                    if not os.path.isfile(self.clip_path(c["clip_id"])):
                        cut_clip(self.tools["ffmpeg"], src, c["start_s"], self.clip_path(c["clip_id"]))
                    if self.frames and not self.complete(c["clip_id"]):
                        stage = "frames"
                        extract_frames(self.tools["ffmpeg"], self.tools["ffprobe"], src, c["start_s"],
                                       self.frames_dir(c["clip_id"]))
                    results.append({"clip_id": c["clip_id"], "youtube_id": youtube_id, "status": "fetched"})
                except (FetchError, OSError) as e:
                    results.append({"clip_id": c["clip_id"], "youtube_id": youtube_id, "status": "failed",
                                    "stage": stage, "error": str(e)})
            if all(r["status"] == "fetched" for r in results):
                try:
                    os.remove(src)
                except OSError:
                    pass
        with self.lock:
            for r in results:
                self.done += 1
                self.log("[%d/%d] %s %s%s" % (self.done, total, r["clip_id"], r["status"],
                                              ": " + r["error"] if "error" in r else ""))
        return results, unavailable


def fetch(clips, out_dir, frames=False, jobs=2, log=print):
    """Fetch `clips` (dicts with clip_id, youtube_id, start_s) into out_dir. Returns (exit code, report):
    0 when every clip is complete, 1 when some are not (see the report), 2 when a program is missing."""
    missing = [t for t in required_tools(frames) if _which(t) is None]
    if missing:
        log(INSTALL_HINT.format(missing=", ".join(missing)))
        return 2, None
    f = Fetcher(out_dir, frames, log)
    for sub in ("clips", "videos") + (("frames",) if frames else ()):
        os.makedirs(os.path.join(f.out, sub), exist_ok=True)
    todo, skipped = {}, []
    for c in clips:
        if f.complete(c["clip_id"]):
            skipped.append(c["clip_id"])
        else:
            todo.setdefault(c["youtube_id"], []).append(c)
    total = sum(len(v) for v in todo.values())
    log("%d clips: %d already complete, %d to fetch from %d videos" % (len(clips), len(skipped), total, len(todo)))
    results, unavailable = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        for res, unav in pool.map(lambda kv: f.video(kv[0], kv[1], total), list(todo.items())):
            results.extend(res)
            if unav:
                unavailable.append(unav)
    complete = [c["clip_id"] for c in clips if f.complete(c["clip_id"])]
    report = {"name": NAME, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "frames": frames,
              "clips_requested": len(clips), "clips_complete": len(complete), "already_complete": len(skipped),
              "fetched_now": sum(1 for r in results if r["status"] == "fetched"),
              "unavailable_videos": unavailable,
              "failed_clips": [r for r in results if r["status"] == "failed"]}
    tmp = os.path.join(f.out, "." + REPORT_FILE + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
        fh.write("\n")
    os.replace(tmp, os.path.join(f.out, REPORT_FILE))
    log("complete: %d of %d clips | unavailable videos: %d | failed clips: %d | report: %s"
        % (len(complete), len(clips), len(unavailable), len(report["failed_clips"]),
           os.path.join(f.out, REPORT_FILE)))
    return (0 if len(complete) == len(clips) else 1), report
