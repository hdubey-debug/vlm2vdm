"""Logged access to the verified numbers: the only way a figure script gets a number.

  get(id)        -> the merged entry of paper/verify/out/VERIFIED_NUMBERS.json (value, display, ci95, status, ...)
  display(id)    -> its display string (the merger's rounding; print this, never re-round the value)
  value(id)      -> its raw value
  ci95(id)       -> (lo, hi) of its 95 % CI where the entry displays one (display_ci), else None
  figdata(name)  -> a file under paper/verify/out/figdata/: .json parsed, .npz as a dict of arrays, any other file
                    (jpg, png) as its absolute path
  design(key, value, source) -> value; a fixed design fact of the method text that has NO VN id (the 3x3 + 0f view
                    grid, its loss weights), recorded with the place in the paper or code that states it
  source(relpath, what) -> absolute path of a project data file that a figure spec names as a direct source (the
                    frame cache the model saw, the released items, stored per-row predictions), recorded with its
                    path relative to the project folder and its sha256; the caller parses the file
  write_log(fig) -> paper/figures/logs/<fig>_inputs.txt: the VN file's sha256 and generation time, every id used
                    (with its display string), every figdata file and source file (with sha256) and every
                    design value

A missing id, an entry without a value (unsourced) or a missing figdata file raises: there are no fallbacks and no
typed numbers. One process reads one version of VERIFIED_NUMBERS.json (it is regenerated while figures are built);
the log names that version.
"""
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.path.dirname(HERE)
PAPER = os.path.dirname(FIGURES)
VN_PATH = os.path.join(PAPER, "verify", "out", "VERIFIED_NUMBERS.json")
FIGDATA_DIR = os.path.join(PAPER, "verify", "out", "figdata")
LOG_DIR = os.path.join(FIGURES, "logs")
PROJECT_ROOT = os.path.dirname(PAPER)       # the semester-project folder

_book = None            # {"path", "sha256", "generated", "by_id"}
_ids = []               # ids used, in first-use order
_files = []             # (name, sha256) of figdata files used
_design = []            # (key, value, source)
_sources = []           # (relpath, sha256, what) of project data files read directly


def reset():
    """Forget the loaded file and everything recorded (a script that builds several figures calls it between)."""
    global _book
    _book = None
    del _ids[:], _files[:], _design[:], _sources[:]


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _load():
    global _book
    if _book is None or _book["path"] != VN_PATH:
        with open(VN_PATH, "rb") as f:
            raw = f.read()
        d = json.loads(raw.decode("utf-8"))
        _book = {"path": VN_PATH, "sha256": _sha256(raw), "generated": d.get("meta", {}).get("generated"),
                 "by_id": {e["id"]: e for e in d["entries"]}}
    return _book


def get(id_):
    """The entry of id_ (a copy). Raises KeyError for an unknown id and ValueError for an entry without a value."""
    e = _load()["by_id"].get(id_)
    if e is None:
        raise KeyError("VERIFIED_NUMBERS.json has no id %r (no fallbacks, no typed numbers)" % (id_,))
    if e.get("value") is None:
        raise ValueError("VERIFIED_NUMBERS.json id %r has no value (match %r)" % (id_, e.get("match")))
    if id_ not in _ids:
        _ids.append(id_)
    return dict(e)


def display(id_):
    return get(id_)["display"]


def value(id_):
    return get(id_)["value"]


def ci95(id_):
    """(lo, hi) of id_'s 95 % CI where the entry displays one (non-empty display_ci), else None; logs the id."""
    e = get(id_)
    if not e.get("display_ci"):
        return None
    lo, hi = e["ci95"]
    return (lo, hi)


def figdata(name, label=None):
    """Load paper/verify/out/figdata/<name> and record it with its sha256. label: what the log shows instead of the
    file name, for names that carry a source-video id (never printed anywhere)."""
    root = os.path.realpath(FIGDATA_DIR)
    path = os.path.realpath(os.path.join(root, name))
    if os.path.isabs(name) or not path.startswith(root + os.sep):
        raise ValueError("figdata name must be a path inside %s, got %r" % (FIGDATA_DIR, name))
    if not os.path.isfile(path):
        raise FileNotFoundError("figdata file does not exist (yet): %s" % path)
    with open(path, "rb") as f:
        raw = f.read()
    rec = (label if label else name, _sha256(raw))
    if rec not in _files:
        _files.append(rec)
    if name.endswith(".json"):
        return json.loads(raw.decode("utf-8"))
    if name.endswith(".npz"):
        import numpy as np
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    return path


def design(key, value, source):
    """Record and return a method-text design value that has no VN id; source says where the paper states it."""
    if not source or not str(source).strip():
        raise ValueError("design value %r needs its source" % (key,))
    rec = (key, value, source)
    if rec not in _design:
        _design.append(rec)
    return value


def source(relpath, what):
    """Record a project data file read directly (path relative to PROJECT_ROOT) and return its absolute path."""
    if not what or not str(what).strip():
        raise ValueError("source file %r needs a description of what it provides" % (relpath,))
    root = os.path.realpath(PROJECT_ROOT)
    path = os.path.realpath(os.path.join(root, relpath))
    if os.path.isabs(relpath) or not path.startswith(root + os.sep):
        raise ValueError("source must be a path inside %s, got %r" % (PROJECT_ROOT, relpath))
    if not os.path.isfile(path):
        raise FileNotFoundError("source file does not exist: %s" % path)
    with open(path, "rb") as f:
        sha = _sha256(f.read())
    rec = (os.path.relpath(path, root), sha, what)
    if rec not in _sources:
        _sources.append(rec)
    return path


def write_log(fig):
    """Write logs/<fig>_inputs.txt and return its path."""
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, "%s_inputs.txt" % fig)
    L = ["# Inputs of %s, written by vdmfig.vn.write_log at %s" % (fig, time.strftime("%Y-%m-%d %H:%M:%S %Z")),
         "script: %s" % os.path.abspath(sys.argv[0]) if sys.argv and sys.argv[0] else "script: (interactive)"]
    if _book is not None:
        L.append("VERIFIED_NUMBERS.json: %s  sha256 %s  generated %s" % (_book["path"], _book["sha256"],
                                                                       _book["generated"]))
    else:
        L.append("VERIFIED_NUMBERS.json: not read")
    L.append("")
    L.append("## VERIFIED_NUMBERS ids used (%d)  [id | display | status]" % len(_ids))
    for i in _ids:
        e = _book["by_id"][i]
        L.append("%s | %s | %s" % (i, e.get("display"), e.get("status")))
    L.append("")
    L.append("## figdata files used (%d)  [name | sha256]" % len(_files))
    for name, sha in _files:
        L.append("%s | %s" % (name, sha))
    L.append("")
    L.append("## project data files read directly (%d)  [path | sha256 | what]" % len(_sources))
    for rel, sha, what in _sources:
        L.append("%s | %s | %s" % (rel, sha, what))
    L.append("")
    L.append("## method-text design values without a VN id (%d)  [key | value | source]" % len(_design))
    for key, val, src in _design:
        L.append("%s | %r | %s" % (key, val, src))
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(L) + "\n")
    os.replace(tmp, path)
    return path
