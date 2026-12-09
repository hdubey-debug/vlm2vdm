"""Shared pieces of Coder P's verification scripts in paper/verify (INTERFACE.md): paths, the number entry of
INTERFACE §1 with its checks, the banned strings of INTERFACE §4 and a deterministic JSON writer.

Imported by public_numbers.py, config_numbers.py, selection_numbers.py, build_verified_numbers.py, make_tables.py and
check_terms.py. Python 3.9, standard library only.
"""
import hashlib
import json
import math
import os
import re
import sys

sys.dont_write_bytecode = True          # never leave .pyc files beside the project's modules

VERIFY = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(VERIFY)
ROOT = os.path.dirname(PAPER)           # .../semester-project
OUT = os.path.join(VERIFY, "out")
LOGS = os.path.join(VERIFY, "logs")

STATUSES = ("pre-registered", "measured", "post hoc", "config")
CI_UNITS = ("clip", "video", "none")
FIELDS = ("id", "value", "n", "k", "ci95", "ci_unit", "paper_term", "source", "source_keys", "script", "recipe",
          "status", "section", "tree_value", "note")
OPTIONAL_FIELDS = ("match",)             # only "unsourced", set by a coder when no artifact holds the number

# INTERFACE §4. "Route 1/2/3" is three strings; every string with "_" is also banned in its TeX-escaped form.
BANNED_BASE = ("Experiment 1", "Experiment 2", "Exp 1", "Exp 2", "Milestone", "Route 1", "Route 2", "Route 3",
               "Noul", "VCDM", "Step 3", "step 3", "readout+T", "win4", "full_d", "full_m", "full_s", "LODO-S3",
               "T_view", "T_global", "L_s3", "Lc_s3", "A_s3", "D_s3", "E2_s3", "ctrl_D_s3", "film15", "credence",
               "bounded evidential probability", "Empirical Certainty", "Epistemic Risk")
BANNED = BANNED_BASE + tuple(s.replace("_", "\\_") for s in BANNED_BASE if "_" in s)
WARN_VERBS = ("forces", "blocks", "solves", "prevents", "ensures", "proves", "confirms", "leverages", "utilizes")
DIVERSITY_WORDS = ("Vendi", "Stirling", "eigenvalue")
DIVERSITY_SYMBOLS = ("D_1", "VS_1", "D\\_1", "VS\\_1")
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_]*(\.[A-Za-z0-9][A-Za-z0-9_]*)+$")   # INTERFACE 2.1 keeps headA, headD


def banned_in(text, case_sensitive=True):
    """The banned strings found in text (case-sensitive by default, as the .tex lint; ids and paper terms are
    checked case-insensitively, which is stricter)."""
    if not text:
        return []
    if case_sensitive:
        return [b for b in BANNED if b in text]
    low = text.lower()
    return [b for b in BANNED if b.lower() in low]


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def check_entry(e):
    """Raise ValueError when an entry breaks INTERFACE §1 or §2/§4 (ids and paper terms)."""
    if not isinstance(e, dict):
        raise ValueError("entry is not an object: %r" % (e,))
    eid = e.get("id")
    missing = [f for f in FIELDS if f not in e]
    if missing:
        raise ValueError("%s: missing fields %s" % (eid, missing))
    extra = sorted(set(e) - set(FIELDS) - set(OPTIONAL_FIELDS))
    if extra:
        raise ValueError("%s: unknown fields %s" % (eid, extra))
    if not isinstance(eid, str) or not ID_RE.match(eid):
        raise ValueError("bad id %r (dotted [A-Za-z0-9_] tokens)" % (eid,))
    for field in ("id", "paper_term"):
        hits = banned_in(e.get(field) or "", case_sensitive=False)
        if hits:
            raise ValueError("%s: banned string(s) %s in %s" % (eid, hits, field))
    if not isinstance(e["paper_term"], str) or not e["paper_term"].strip():
        raise ValueError("%s: empty paper_term" % eid)
    if e["status"] not in STATUSES:
        raise ValueError("%s: status %r not in %s" % (eid, e["status"], STATUSES))
    unsourced = e.get("match") == "unsourced"
    if "match" in e and not unsourced:
        raise ValueError("%s: a coder may set match only to 'unsourced'" % eid)
    v = e["value"]
    if v is None:
        if not unsourced:
            raise ValueError("%s: value null without match 'unsourced'" % eid)
    elif not (isinstance(v, str) or _finite(v)):
        raise ValueError("%s: value must be a finite number or a string, got %r" % (eid, v))
    for f in ("n", "k"):
        if e[f] is not None and not (isinstance(e[f], int) and not isinstance(e[f], bool) and e[f] >= 0):
            raise ValueError("%s: %s must be a non-negative int or null" % (eid, f))
    if e["k"] is not None and (e["n"] is None or e["k"] > e["n"]):
        raise ValueError("%s: k needs n and k <= n" % eid)
    ci = e["ci95"]
    if ci is not None:
        if not (isinstance(ci, (list, tuple)) and len(ci) == 2 and all(_finite(c) for c in ci) and ci[0] <= ci[1]):
            raise ValueError("%s: ci95 must be [lo, hi] finite, lo <= hi" % eid)
        if e["ci_unit"] not in CI_UNITS:
            raise ValueError("%s: ci_unit %r not in %s" % (eid, e["ci_unit"], CI_UNITS))
    elif e["ci_unit"] not in (None, "none"):
        raise ValueError("%s: ci_unit without ci95" % eid)
    if e["tree_value"] is not None and not isinstance(e["tree_value"], str):
        raise ValueError("%s: tree_value must be the printed string or null" % eid)
    for f in ("source", "source_keys", "script", "recipe", "section", "note"):
        if not isinstance(e[f], str):
            raise ValueError("%s: %s must be a string" % (eid, f))
    return e


def entry(id_, value, paper_term, source, source_keys, recipe, status, section, script, n=None, k=None, ci95=None,
          ci_unit=None, tree_value=None, note="", unsourced=False):
    """One INTERFACE §1 entry, checked. Floats are kept unrounded; numpy scalars become Python numbers."""
    def py(x):
        if x is None or isinstance(x, (str, bool)):
            return x
        if hasattr(x, "item"):
            x = x.item()
        return x
    e = {"id": id_, "value": py(value), "n": py(n), "k": py(k),
         "ci95": None if ci95 is None else [float(py(ci95[0])), float(py(ci95[1]))],
         "ci_unit": ci_unit if ci95 is not None else None, "paper_term": paper_term, "source": source,
         "source_keys": source_keys, "script": script, "recipe": recipe, "status": status, "section": section,
         "tree_value": tree_value, "note": note}
    if isinstance(e["n"], float) and e["n"].is_integer():
        e["n"] = int(e["n"])
    if isinstance(e["k"], float) and e["k"].is_integer():
        e["k"] = int(e["k"])
    if unsourced:
        e["match"] = "unsourced"
    return check_entry(e)


def write_entries(path, entries):
    """Write entries sorted by id (duplicates refused), atomically, with sorted keys."""
    ids = [e["id"] for e in entries]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError("duplicate ids: %s" % dup)
    for e in entries:
        check_entry(e)
    write_json(path, sorted(entries, key=lambda e: e["id"]))


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def write_text(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path):
    """Path relative to semester-project/ when inside it (the form the entries use)."""
    p = os.path.realpath(path)
    for root in {os.path.realpath(ROOT), ROOT}:
        if p.startswith(root + os.sep):
            return p[len(root) + 1:]
    return path
