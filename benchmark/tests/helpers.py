"""Small datasets and a command runner shared by the tests."""
import json
import os
import subprocess
import sys

import film15
from film15.data import youtube_url

TESTS = os.path.dirname(os.path.abspath(__file__))
RELEASE_ROOT = os.path.dirname(TESTS)
# The 5 pilot clips of the annotation project, in the public format (they are not part of the benchmark).
FIXTURE_DATA = os.path.join(TESTS, "fixtures", "data")


def make_clip(clip_id="k1", youtube_id="yt_k1", start_s=30):
    return {"clip_id": clip_id, "youtube_id": youtube_id, "start_s": start_s, "end_s": start_s + 15,
            "film_title": "A Film", "video_title": "A Film (2000) - A Scene", "url": youtube_url(youtube_id, start_s)}


def make_item(item_id, primitive, scope, operator, answer, clip, pair_id=None):
    options = None
    if primitive == "choice":
        options = {"A": "first option", "B": "second option", "C": "third option", "D": "fourth option"}
    elif primitive == "score":
        options = {"0": "never", "1": "once", "2": "twice", "3": "three times", "4": "four or more times"}
    return {"item_id": item_id, "clip_id": clip["clip_id"], "youtube_id": clip["youtube_id"],
            "start_s": clip["start_s"], "end_s": clip["end_s"], "primitive": primitive, "scope": scope,
            "operator": operator, "prompt_text": "text of %s" % item_id, "options": options, "answer": answer,
            "evidence_span": [2.0, 4.5] if scope == "local" else [0.0, 15.0], "key_times": [], "pair_id": pair_id,
            "falsification": None, "annotator_comments": None, "annotator": {"model": "m", "effort": "high"},
            "brief_version": "v4", "schema_version": "1.0"}


def tiny():
    """One clip, 8 items: two noul pairs (P1 local order, P2 global causal), two choice, two score."""
    c = make_clip()
    items = [make_item("k1-N01", "noul", "local", "order", "yes", c, "k1-P1"),
             make_item("k1-N02", "noul", "local", "order", "no", c, "k1-P1"),
             make_item("k1-N03", "noul", "global", "causal", "no", c, "k1-P2"),
             make_item("k1-N04", "noul", "global", "causal", "yes", c, "k1-P2"),
             make_item("k1-C01", "choice", "local", "role", "B", c),
             make_item("k1-C02", "choice", "global", "transition", "D", c),
             make_item("k1-S01", "score", "global", "count", 2, c),
             make_item("k1-S02", "score", "global", "count", 0, c)]
    return [c], items


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write((r if isinstance(r, str) else json.dumps(r)) + "\n")
    return path


def write_data(folder, clips, items):
    os.makedirs(folder, exist_ok=True)
    write_jsonl(os.path.join(folder, "clips.jsonl"), clips)
    write_jsonl(os.path.join(folder, "items.jsonl"), items)
    with open(os.path.join(folder, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump({"name": "test", "version": "0-test", "validated": False, "build_utc": "2026-01-01T00:00:00Z",
                   "files": {}}, f)
    return folder


def run_cli(*args):
    """`python -m <package> args` on the uninstalled checkout -> (exit code, stdout, stderr)."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join([RELEASE_ROOT] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    p = subprocess.run([sys.executable, "-m", film15.__name__] + [str(a) for a in args], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, universal_newlines=True, env=env, cwd=TESTS)
    return p.returncode, p.stdout, p.stderr
