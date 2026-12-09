"""`fetch` without the network: yt-dlp, ffmpeg and ffprobe are replaced by a stand-in that records each call and
writes the files the real program would.

Why: the frames are the benchmark's input, and frame_<t>s.jpg must be the frame on screen at start_s + t (the
frame the items were written from), not the first frame after it, which an ordinary seek gives. Fetching must also
survive the normal failures of a public video source: missing programs (clear hint, exit code 2, nothing done),
videos that disappeared (recorded, the rest goes on) and interrupted runs (complete clips are not fetched again).
"""
import json
import os
import subprocess

import pytest

from film15 import cli, fetch
from film15.data import FRAME_NAMES

from helpers import FIXTURE_DATA, make_clip


class FakeTools:
    """yt-dlp, ffmpeg and ffprobe. Video frames are at 24 fps on a 1/12288 time base whose stream starts at
    pts `start_pts` (so frame k is shown at k/24 s, plus `offset_s`)."""

    def __init__(self, unavailable=(), missing=(), start_pts=1024, offset_s=0.0):
        self.calls = []
        self.unavailable = set(unavailable)
        self.missing = set(missing)
        self.failing_cuts = set()          # clip ids whose cut fails in ffmpeg
        self.start_pts = start_pts
        self.offset_s = offset_s

    def which(self, name):
        return None if name in self.missing else "/fake/bin/" + name

    @staticmethod
    def _write(path, text):
        with open(path, "w") as f:
            f.write(text)

    def run(self, cmd, **kw):
        tool = os.path.basename(cmd[0])
        self.calls.append((tool, list(cmd)))
        if tool == "yt-dlp":
            youtube_id = cmd[-1].split("watch?v=", 1)[1]
            if youtube_id in self.unavailable:
                return subprocess.CompletedProcess(cmd, 1, "", "ERROR: [youtube] %s: Video unavailable" % youtube_id)
            self._write(cmd[cmd.index("-o") + 1].replace("%(ext)s", "mp4"), "video " + youtube_id)
        elif tool == "ffprobe":
            until = float(cmd[cmd.index("-read_intervals") + 1].lstrip("%+"))
            n = int((until - self.offset_s) * 24) + 1
            frames = [{"pts": self.start_pts + int(round(self.offset_s * 12288)) + 512 * k} for k in range(n)]
            out = {"streams": [{"time_base": "1/12288", "start_pts": self.start_pts}], "frames": frames}
            return subprocess.CompletedProcess(cmd, 0, json.dumps(out), "")
        elif tool == "ffmpeg" and "-frames:v" in cmd:
            pattern, first = cmd[-1], int(cmd[cmd.index("-start_number") + 1])
            for k in range(int(cmd[cmd.index("-frames:v") + 1])):
                self._write(pattern % (first + k), "jpeg %d" % k)
        elif tool == "ffmpeg":
            if os.path.basename(cmd[-1]).split(".")[0] in self.failing_cuts:
                return subprocess.CompletedProcess(cmd, 1, "", "Error while encoding: broken input")
            self._write(cmd[-1], "clip from " + cmd[cmd.index("-i") + 1])
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def tools_called(self):
        return [t for t, _ in self.calls]


@pytest.fixture
def tools(monkeypatch):
    t = FakeTools()
    monkeypatch.setattr(fetch, "_run", t.run)
    monkeypatch.setattr(fetch, "_which", t.which)
    return t


CLIPS = [make_clip("c1", "yt_a", 30), make_clip("c2", "yt_a", 60), make_clip("c3", "-yt_b", 15)]


def quiet(*a):
    pass


# ---------------------------------------------------------------- the frame rule

TIMES = [0.03125 + 0.0625 * k for k in range(200)]       # 16 fps, first frame at 1/32 s (exact binary fractions)


def test_frame_shown_at_a_time_is_the_last_one_at_or_before_it():
    # 1.0 s lies between frame 15 (0.96875 s) and frame 16 (1.03125 s): frame 15 is on screen
    assert fetch.pick_frames(TIMES, [1.0]) == [15]
    assert fetch.pick_frames(TIMES, [1.28125]) == [20]                 # exactly on frame 20
    assert fetch.pick_frames(TIMES, [1.28125 - 5e-7]) == [20]          # within the 1e-6 s tolerance
    assert fetch.pick_frames(TIMES, [1.28125 - 2e-6]) == [19]
    assert fetch.pick_frames(TIMES, [TIMES[-1] + 0.05]) == [199]       # the last frame stays on for one period


@pytest.mark.parametrize("times, target, fragment", [
    (TIMES, 0.01, "before the first frame"),
    (TIMES, TIMES[-1] + 0.0625, "past the end"),
    ([0.0, 0.5, 0.5, 1.0], 0.7, "not strictly increasing"),
])
def test_frame_rule_errors(times, target, fragment):
    with pytest.raises(fetch.FetchError) as e:
        fetch.pick_frames(times, [target])
    assert fragment in str(e.value)


def test_frame_times_count_from_the_stream_start(tools):
    times = fetch.frame_times("/fake/bin/ffprobe", "/v.mp4", 2.0)
    assert times[:3] == [0.0, 1 / 24.0, 2 / 24.0]       # pts 1024, 1536, 2048 with start_pts 1024
    assert times[24] == 1.0


def test_frames_written_are_the_frames_displayed(tools, tmp_path):
    # frame k shown at k/24 - 1/48 s: at 30.0 s the frame on screen is k = 720 (29.979 s), not 721 (30.021 s)
    tools.offset_s = -1 / 48.0
    dest = str(tmp_path / "frames" / "c1")
    os.makedirs(str(tmp_path / "frames"))
    fetch.extract_frames("/fake/bin/ffmpeg", "/fake/bin/ffprobe", "/v.mp4", 30, dest)
    cmd = [c for t, c in tools.calls if t == "ffmpeg"][0]
    expected = [720 + 12 * j for j in range(30)]          # (30 + 0.5 j) * 24 rounded down to the shown frame
    select = cmd[cmd.index("-vf") + 1]
    assert select == "select='%s',setpts=N/TB" % "+".join("eq(n\\,%d)" % k for k in expected)
    assert sorted(os.listdir(dest)) == sorted(FRAME_NAMES)
    with open(os.path.join(dest, "frame_14.5s.jpg")) as f:
        assert f.read() == "jpeg 29"
    assert not os.path.exists(dest + ".tmp")


# ---------------------------------------------------------------- fetch runs

def test_missing_program_gives_install_hint_and_exit_2(monkeypatch, tmp_path):
    t = FakeTools(missing={"yt-dlp", "ffprobe"})
    monkeypatch.setattr(fetch, "_run", t.run)
    monkeypatch.setattr(fetch, "_which", t.which)
    lines = []
    code, report = fetch.fetch(CLIPS, str(tmp_path), frames=True, log=lines.append)
    assert (code, report) == (2, None)
    assert "yt-dlp, ffprobe" in lines[0] and "pip install -U yt-dlp" in lines[0]
    assert t.calls == [] and os.listdir(str(tmp_path)) == []
    lines = []
    code, _ = fetch.fetch(CLIPS, str(tmp_path / "x"), frames=False, log=lines.append)   # ffprobe only for frames
    assert code == 2 and "found: yt-dlp\n" in lines[0]


def test_cli_fetch_missing_program_exit_2(monkeypatch, tmp_path, capsys):
    t = FakeTools(missing={"ffmpeg"})
    monkeypatch.setattr(fetch, "_run", t.run)
    monkeypatch.setattr(fetch, "_which", t.which)
    assert cli.main(["fetch", "--out", str(tmp_path / "media"), "--data-dir", FIXTURE_DATA]) == 2
    assert "ffmpeg" in capsys.readouterr().out
    assert cli.main(["fetch", "--out", str(tmp_path / "media"), "--data-dir", FIXTURE_DATA, "--clips", "p01,zz"]) == 2


def test_each_video_downloaded_once_then_clips_and_frames(tools, tmp_path):
    out = str(tmp_path / "media")
    code, report = fetch.fetch(CLIPS, out, frames=True, jobs=2, log=quiet)
    assert code == 0
    downloads = [c for t, c in tools.calls if t == "yt-dlp"]
    assert sorted(c[-1] for c in downloads) == ["https://www.youtube.com/watch?v=-yt_b",
                                                "https://www.youtube.com/watch?v=yt_a"]
    assert all(os.path.isabs(c[c.index("-o") + 1]) for c in downloads)
    for cid in ("c1", "c2", "c3"):
        assert os.path.isfile(os.path.join(out, "clips", cid + ".mp4"))
        assert sorted(os.listdir(os.path.join(out, "frames", cid))) == sorted(FRAME_NAMES)
    cuts = {c[-1]: c for t, c in tools.calls if t == "ffmpeg" and "-frames:v" not in c}
    c2 = cuts[os.path.join(out, "clips", "c2.mp4.tmp")]
    assert c2[c2.index("-ss") + 1] == "60" and c2[c2.index("-t") + 1] == "15"
    assert os.listdir(os.path.join(out, "videos")) == []                # full downloads removed when done
    with open(os.path.join(out, "fetch_report.json")) as f:
        saved = json.load(f)
    assert saved == report
    assert (report["clips_complete"], report["fetched_now"], report["already_complete"]) == (3, 3, 0)
    assert report["unavailable_videos"] == [] and report["failed_clips"] == []


def test_a_second_run_fetches_nothing(tools, tmp_path):
    out = str(tmp_path / "media")
    fetch.fetch(CLIPS, out, frames=True, log=quiet)
    n_calls = len(tools.calls)
    code, report = fetch.fetch(CLIPS, out, frames=True, log=quiet)
    assert code == 0 and len(tools.calls) == n_calls
    assert (report["already_complete"], report["fetched_now"]) == (3, 0)
    # asking for frames later fetches only the frames, from a fresh download
    out2 = str(tmp_path / "media2")
    fetch.fetch(CLIPS[:1], out2, frames=False, log=quiet)
    tools.calls[:] = []
    fetch.fetch(CLIPS[:1], out2, frames=True, log=quiet)
    assert tools.tools_called() == ["yt-dlp", "ffprobe", "ffmpeg"]


def test_unavailable_video_is_reported_and_the_rest_goes_on(tools, tmp_path):
    tools.unavailable = {"yt_a"}
    out = str(tmp_path / "media")
    lines = []
    code, report = fetch.fetch(CLIPS, out, frames=False, jobs=1, log=lines.append)
    assert code == 1
    assert report["unavailable_videos"] == [{"youtube_id": "yt_a", "clip_ids": ["c1", "c2"],
                                             "error": "yt-dlp exited with 1: ERROR: [youtube] yt_a: Video unavailable"}]
    assert report["clips_complete"] == 1 and os.path.isfile(os.path.join(out, "clips", "c3.mp4"))
    assert any("c1 unavailable" in x for x in lines)
    with open(os.path.join(out, "fetch_report.json")) as f:
        assert json.load(f)["unavailable_videos"][0]["youtube_id"] == "yt_a"
    tools.unavailable = set()                                          # the video is back: only it is fetched
    tools.calls[:] = []
    code, report = fetch.fetch(CLIPS, out, frames=False, log=quiet)
    assert code == 0 and [c[-1] for t, c in tools.calls if t == "yt-dlp"] == ["https://www.youtube.com/watch?v=yt_a"]


def test_a_failed_cut_is_reported_and_the_download_kept_for_the_retry(tools, tmp_path):
    tools.failing_cuts = {"c2"}
    out = str(tmp_path / "media")
    code, report = fetch.fetch(CLIPS, out, frames=False, log=quiet)
    assert code == 1 and report["clips_complete"] == 2
    assert report["failed_clips"] == [{"clip_id": "c2", "youtube_id": "yt_a", "status": "failed", "stage": "cut",
                                       "error": "ffmpeg exited with 1: Error while encoding: broken input"}]
    assert os.listdir(os.path.join(out, "videos")) == ["yt_a.mp4"]       # kept: c2 still needs it
    assert not os.path.exists(os.path.join(out, "clips", "c2.mp4.tmp"))
    tools.failing_cuts = set()
    tools.calls[:] = []
    code, report = fetch.fetch(CLIPS, out, frames=False, log=quiet)
    assert code == 0 and tools.tools_called() == ["ffmpeg"]              # no second download
    assert os.listdir(os.path.join(out, "videos")) == []


def test_cli_fetch_only_the_given_clips(tools, tmp_path, capsys):
    out = str(tmp_path / "media")
    assert cli.main(["fetch", "--out", out, "--data-dir", FIXTURE_DATA, "--clips", "p01,p03", "p05"]) == 0
    assert sorted(os.listdir(os.path.join(out, "clips"))) == ["p01.mp4", "p03.mp4", "p05.mp4"]
    assert len([t for t in tools.tools_called() if t == "yt-dlp"]) == 3
    assert "complete: 3 of 3 clips" in capsys.readouterr().out
