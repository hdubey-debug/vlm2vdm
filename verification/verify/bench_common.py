"""Shared helpers of Coder F1's 500-clip benchmark scripts (paper/verify; the contract is INTERFACE.md).

Read-only everywhere except paper/verify/out and paper/verify/logs. The project's own code is imported read-only:
film15_eval/eval_bench.py (benchmark metrics, equal-mass ECE, clip bootstrap, hit rule) and, through it,
vcdm_typed/eval_typed.py (decisions, equal-width ECE, intervals) and film15_eval/frozen_heads.py.

Scripts and the files they own (one owner per id; the merger refuses duplicates):
  bench_tables.py  -> out/bench_numbers.json         Table 3, §5.3, §5.4 (+ out/bench_tables_grid.json)
  bench_facts.py   -> out/bench_facts_numbers.json   §4.3, §4.4, Table 1 benchmark facts
  bench_checks.py  -> out/bench_checks_numbers.json  post hoc checks C3-C9 (+ out/bench_checks_grid.json,
                                                      out/text_solvable_choice_items.csv)
Grid files hold schema-valid entries that are not cited in the tree; their names do not match out/*_numbers.json, so
the merger does not read them (promotion is a rename). Every script writes its own section of the readable report
out/bench_checks_report.md (assembled from out/report_sections/).
"""
import glob
import json
import math
import os
import re
import sys
import time
import traceback

sys.dont_write_bytecode = True
VERIFY = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(VERIFY))
FILM = os.path.join(PROJECT, "film15_eval")
BENCH = os.path.join(PROJECT, "benchmark")
OUT = os.path.join(VERIFY, "out")
SECTIONS = os.path.join(OUT, "report_sections")
REPORT = os.path.join(OUT, "bench_checks_report.md")
RESULTS_JSON = os.path.join(FILM, "results", "results.json")
RUN_A = os.path.join(FILM, "runs", "run_a")
ITEMS_DIR = os.path.join(FILM, "data")
if FILM not in sys.path:
    sys.path.insert(0, FILM)
import numpy as np  # noqa: E402
import eval_bench as eb  # noqa: E402   film15_eval (read only)

et, fh = eb.et, eb.fh

# ---------------------------------------------------------------- vocabulary (INTERFACE §2, §3)
TYPES = ("noul", "choice", "score")
STRUCT = {"noul": "yesno", "choice": "choice", "score": "score"}
STRUCT_TERM = {"noul": "Yes/No", "choice": "Choice", "score": "Score"}
VAR_ID = {"raw": "direct", "T_global": "temp1", "T_view": "pvtemp", "A_s3": "headA", "D_s3": "headD",
          "ctrl_D_s3": "mheadD", "E2_s3": "kllora", "Lc_s3": "perlevel", "const": "const"}
VAR_TERM = {"raw": "direct readout", "T_global": "1-Temp", "T_view": "per-view temperature", "A_s3": "Head A",
            "D_s3": "Head D", "ctrl_D_s3": "matched Head D", "E2_s3": "KL-LoRA",
            "Lc_s3": "per-level ordinal Score head (Lc, full-train fit)", "const": "oracle constant guess"}
TABLE3 = ("raw", "T_global", "A_s3", "D_s3", "E2_s3")          # Table 3 variants besides const
LEARNED = ("A_s3", "D_s3", "E2_s3")                             # the main-text learned heads
RUNGS = eb.VIEWS                                                # v30, full_d, full_m, full_s, none
TRAINED = eb.TRAINED
CELL_ID = {"v30": "f30", "full_d": "f16", "full_m": "f8", "full_s": "f4", "none": "f0",
           "trained_rungs": "pool016", "all_rungs": "poolall"}
CELL_TERM = {"v30": "30f", "full_d": "16f (16-frame full view)", "full_m": "8f", "full_s": "4f", "none": "0f",
             "trained_rungs": "pooled 0f-16f (four trained rungs)", "all_rungs": "pooled 0f-30f (all five rungs)"}
SHORT = {"v30": "30f", "full_d": "16f", "full_m": "8f", "full_s": "4f", "none": "0f", "trained_rungs": "pool 0f-16f",
         "all_rungs": "pool 0f-30f"}
BANNED = ("Experiment 1", "Experiment 2", "Exp 1", "Exp 2", "Milestone", "Route 1", "Route 2", "Route 3", "Noul",
          "VCDM", "Step 3", "step 3", "readout+T", "win4", "full_d", "full_m", "full_s", "LODO-S3", "T_view",
          "T_global", "L_s3", "Lc_s3", "A_s3", "D_s3", "E2_s3", "ctrl_D_s3", "film15", "credence",
          "bounded evidential probability", "Empirical Certainty", "Epistemic Risk")
STATUSES = ("pre-registered", "measured", "post hoc", "config")
CI_UNITS = ("clip", "video", "none")
# the merger's id rule (vn_common.ID_RE: dotted [A-Za-z0-9_] tokens, each starting with a letter or digit), restricted
# to this coder's scope "bench"
ID_RE = re.compile(r"^bench(\.[A-Za-z0-9][A-Za-z0-9_]*)+$")

# ---------------------------------------------------------------- the tree's numbers (comparison column only)
# id -> (number exactly as printed in paper/MASTER_TREE_LOCKED_2026-12-06.md, section, owning script). Every id here
# must be emitted by its owner (checked at the end of each script); a number with no artifact is emitted as unsourced.
TREE = {
    # §1.6
    "bench.choice.direct.f0.conf_ge_090.n_rows": ("482", "§1.6", "bench_checks"),
    "bench.choice.direct.f0.conf_ge_090.accuracy": ("53%", "§1.6", "bench_checks"),
    # §4.1-§4.3, Table 1
    "bench.clips": ("500", "§4.1; §4.2; Table 1", "bench_facts"),
    "bench.items.all": ("4,260", "§4.3; Table 1", "bench_facts"),
    "bench.annotation.model": ("claude-haiku-5-5", "§4.3", "bench_facts"),
    "bench.annotation.effort": ("high", "§4.3", "bench_facts"),
    "bench.release.validated": ("false", "§4.3; §6.2", "bench_facts"),
    "bench.annotation.fps": ("2", "§4.3", "bench_facts"),
    "bench.annotation.n_frames": ("30", "§4.3", "bench_facts"),
    "bench.items.local": ("1,717", "§4.3", "bench_facts"),
    "bench.items.global": ("2,543", "§4.3", "bench_facts"),
    "bench.items.yesno": ("1,914", "§4.3; §5.3; Table 1", "bench_facts"),
    "bench.pairs.yesno": ("957", "§4.3", "bench_facts"),
    "bench.items.choice": ("1,507", "§4.3; §5.3; Table 1", "bench_facts"),
    "bench.choice.n_options": ("4", "§4.3", "bench_facts"),
    "bench.items.score": ("839", "§4.3; §5.3; Table 1", "bench_facts"),
    "bench.score.label0.n_items": ("191", "§4.3", "bench_facts"),
    "bench.score.label0_scheduled.n_items": ("191", "§4.3", "bench_facts"),
    "bench.score.label_mean": ("1.205", "§4.3; §5.3", "bench_facts"),
    "bench.items.op_order.share": ("65%", "§4.3; §6.2", "bench_facts"),
    "bench.items.op_count.share": ("20%", "§4.3", "bench_facts"),
    "bench.items.op_transition.share": ("13%", "§4.3", "bench_facts"),
    "bench.items.op_role.n_items": ("71", "§4.3", "bench_facts"),
    "bench.items.op_causal.n_items": ("16", "§4.3", "bench_facts"),
    "bench.brief_v3.n_clips": ("21", "§4.3", "bench_facts"),
    "bench.brief_v3.n_items": ("166", "§4.3", "bench_facts"),
    "bench.brief_v4.n_clips": ("438", "§4.3", "bench_facts"),
    "bench.brief_v4.n_items": ("3,838", "§4.3", "bench_facts"),
    "bench.brief_v5b.n_clips": ("41", "§4.3", "bench_facts"),
    "bench.brief_v5b.n_clips_attempted": ("44", "§4.3", "bench_facts"),
    "bench.brief_v5b.n_items": ("256", "§4.3", "bench_facts"),
    # §4.4
    "bench.rung.f30.fps": ("2.0", "§4.4", "bench_facts"),
    "bench.rung.f16.fps": ("1.0", "§4.4", "bench_facts"),
    "bench.rung.f8.fps": ("0.5", "§4.4", "bench_facts"),
    "bench.rung.f4.fps": ("0.25", "§4.4", "bench_facts"),
    "bench.rung.f8.last_frame_s": ("14", "§4.4", "bench_facts"),
    "bench.rung.f4.last_frame_s": ("12", "§4.4; §5.4; §6.2", "bench_facts"),
    "bench.yesno.f4.late_local.n_items": ("20", "§4.4", "bench_facts"),
    "bench.choice.f4.late_local.n_items": ("26", "§4.4", "bench_facts"),
    "bench.bootstrap.n_resamples": ("1,000", "§4.4", "bench_checks"),
    "bench.yesno.const.pool016.log_loss": ("0.693", "§4.4; Table 3", "bench_tables"),
    "bench.choice.const.pool016.log_loss": ("1.386", "§4.4; Table 3", "bench_tables"),
    "bench.score.const.pool016.log_loss": ("1.265", "§4.4; §5.3; Table 3", "bench_tables"),
    # §5.3
    "bench.allstruct.direct.pool016.ece_min": ("0.195", "§5.3", "bench_tables"),
    "bench.allstruct.direct.pool016.ece_max": ("0.269", "§5.3", "bench_tables"),
    "bench.choice.direct.f0.accuracy": ("0.409", "§4.3; §5.3; §6.2", "bench_tables"),
    "bench.choice.direct.f16.accuracy": ("0.712", "§5.3", "bench_tables"),
    "bench.choice.direct.f30.accuracy": ("0.754", "§5.3; Table 3", "bench_tables"),
    "bench.choice.headA.pool016.log_loss": ("1.046", "§5.3; §6.1; Table 3", "bench_tables"),
    "bench.choice.headD.pool016.log_loss": ("1.046", "§5.3; §6.1; Table 3", "bench_tables"),
    "bench.choice.kllora.pool016.log_loss": ("1.046", "§5.3; §6.1; Table 3", "bench_tables"),
    "bench.choice.temp1.pool016.log_loss": ("1.104", "§5.3; Table 3", "bench_tables"),
    "bench.choice.direct.pool016.log_loss": ("1.605", "§5.3; Table 3", "bench_tables"),
    "bench.choice.learned.pool016.ece_min": ("0.012", "§5.3", "bench_tables"),
    "bench.choice.learned.pool016.ece_max": ("0.030", "§5.3", "bench_tables"),
    "bench.choice.learned.f4.bias_min": ("+0.089", "§5.3", "bench_tables"),
    "bench.choice.learned.f4.bias_max": ("+0.093", "§5.3", "bench_tables"),
    "bench.choice.learned.f16f30.bias_max": ("-0.051", "§5.3", "bench_tables"),
    "bench.choice.learned.f16f30.bias_min": ("-0.084", "§5.3", "bench_tables"),
    "bench.yesno.direct.f16.accuracy": ("0.679", "§5.3", "bench_tables"),
    "bench.yesno.direct.f30.accuracy": ("0.671", "§5.3; Table 3", "bench_tables"),
    "bench.yesno.direct.f16.log_loss": ("0.83", "§5.3", "bench_tables"),
    "bench.yesno.direct.f30.log_loss": ("0.98", "§5.3; Table 3", "bench_tables"),
    "bench.yesno.temp1.pool016.log_loss": ("0.672", "§5.3; Table 3", "bench_tables"),
    "bench.yesno.headD.pool016.log_loss": ("0.681", "§5.3; Table 3", "bench_tables"),
    "bench.yesno.headD.worst016.ece": ("0.094", "§5.3; Table 3", "bench_tables"),
    "bench.yesno.kllora.pool016.log_loss": ("0.682", "§5.3; Table 3", "bench_tables"),
    "bench.yesno.kllora_minus_direct.rungs.auroc_min": ("+0.005", "§5.3", "bench_tables"),
    "bench.yesno.kllora_minus_direct.rungs.auroc_max": ("+0.014", "§5.3", "bench_tables"),
    "bench.yesno.kllora.pool016.accuracy": ("0.595", "§5.3; Table 3", "bench_tables"),
    "bench.yesno.direct.pool016.accuracy": ("0.613", "§5.3; Table 3", "bench_tables"),
    "bench.yesno.learned.f4f30.yes_rate_min": ("65%", "§5.3", "bench_tables"),
    "bench.yesno.learned.f4f30.yes_rate_max": ("88%", "§5.3", "bench_tables"),
    "bench.score.temp1.pool016.log_loss": ("1.435", "§5.3; Table 3", "bench_tables"),
    "bench.score.temp1.f16.log_loss": ("1.365", "§5.3", "bench_tables"),
    "bench.score.headD.pool016.log_loss": ("2.194", "§5.3; Table 3", "bench_tables"),
    "bench.score.kllora.pool016.log_loss": ("2.253", "§5.3; Table 3", "bench_tables"),
    "bench.score.direct.pool016.log_loss": ("1.834", "§5.3; Table 3", "bench_tables"),
    "bench.score.direct.f0.spearman": ("0.267", "§5.3", "bench_tables"),
    "bench.score.direct.f30.spearman": ("0.695", "§5.3", "bench_tables"),
    "bench.score.direct.f4.accuracy": ("0.431", "§5.3", "bench_tables"),
    "bench.score.direct.f30.accuracy": ("0.355", "§5.3; Table 3", "bench_tables"),
    "bench.score.direct.f4.mean_expected": ("1.401", "§5.3", "bench_checks"),
    "bench.score.direct.f8.mean_expected": ("1.690", "§5.3", "bench_checks"),
    "bench.score.direct.f16.mean_expected": ("1.849", "§5.3", "bench_checks"),
    "bench.score.direct.f30.mean_expected": ("1.908", "§5.3", "bench_checks"),
    "bench.score.direct.f8.offcand_gt010.share": ("0.2%", "§5.3", "bench_checks"),
    "bench.score.direct.f30.offcand_gt010.share": ("9.2%", "§5.3", "bench_checks"),
    "bench.score.kllora.f30.n_pred0": ("0", "§5.3", "bench_checks"),
    "bench.score.kllora.f16.n_pred0": ("0", "§5.3", "bench_checks"),
    "bench.score.kllora.f8.n_pred0": ("0", "§5.3", "bench_checks"),
    "bench.score.kllora.f4.n_pred0": ("0", "§5.3", "bench_checks"),
    "bench.score.kllora.f0.n_pred0": ("0", "§5.3", "bench_checks"),
    # §5.4
    "bench.yesnochoice.direct.f8.global_minus_local.accuracy_points_min": ("11", "§5.4", "bench_tables"),
    "bench.yesnochoice.direct.f8.global_minus_local.accuracy_points_max": ("12", "§5.4", "bench_tables"),
    "bench.yesno.f8.miss.n_rows": ("0", "§5.4", "bench_tables"),
    "bench.choice.f8.miss.n_rows": ("2", "§5.4", "bench_tables"),
    "bench.yesno.f4.miss.n_rows": ("118", "§5.4", "bench_tables"),
    "bench.choice.f4.miss.n_rows": ("173", "§5.4", "bench_tables"),
    "bench.yesno.direct.f4.hit_minus_miss.accuracy": ("+0.039", "§5.4", "bench_tables"),
    "bench.choice.direct.f4.hit_minus_miss.accuracy": ("-0.021", "§5.4", "bench_tables"),
    "bench.yesno.direct.f4.hit_minus_miss.mean_conf": ("-0.045", "§5.4", "bench_tables"),
    "bench.yesno.learned.f4.hit_minus_miss.mean_conf_min": ("+0.026", "§5.4", "bench_tables"),
    "bench.yesno.learned.f4.hit_minus_miss.mean_conf_max": ("+0.027", "§5.4", "bench_tables"),
}
# tree confidence intervals (printed in the tree; compared in the report, not by the merger)
TREE_CI = {"bench.yesno.direct.f4.hit_minus_miss.accuracy": "[-0.032, +0.110]",
           "bench.choice.direct.f4.hit_minus_miss.accuracy": "[-0.108, +0.063]"}


def rel(path):
    return os.path.relpath(path, PROJECT)


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


# ---------------------------------------------------------------- entries (INTERFACE §1)

def _num(x, what, allow_none=False):
    if x is None and allow_none:
        return None
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError("%s must be a number, got %r" % (what, x))
    if isinstance(x, (int, np.integer)):
        return int(x)
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("%s is not finite: %r" % (what, x))
    return x


def banned_in(text):
    low = text.lower()
    return [b for b in BANNED if b.lower() in low]


def make_entry(id_, value, paper_term, source, script, recipe, status, section, n=None, k=None, ci95=None,
               ci_unit=None, source_keys="", tree_value=None, note="", unsourced=False):
    """One INTERFACE §1 entry, validated: ids and paper terms free of §4 strings, a finite number (None only for an
    unsourced tree number), a known status, an interval only with its resampling unit."""
    if not isinstance(id_, str) or not ID_RE.match(id_):
        raise ValueError("bad id %r" % (id_,))
    for field, text in (("id", id_), ("paper_term", paper_term)):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("%s of %s is empty" % (field, id_))
        hits = banned_in(text)
        if hits:
            raise ValueError("%s of %s contains banned string(s) %s: %r" % (field, id_, hits, text))
    if unsourced:
        if value is not None or tree_value is None:
            raise ValueError("%s: an unsourced entry has value None and a tree value" % id_)
    elif isinstance(value, str):          # a configuration string (a model id, a flag); the merger accepts strings
        if not value.strip():
            raise ValueError("%s: empty string value" % id_)
    else:
        value = _num(value, "value of %s" % id_)
    n, k = _num(n, "n of %s" % id_, True), _num(k, "k of %s" % id_, True)
    for name, x in (("n", n), ("k", k)):
        if x is not None and (not isinstance(x, int) or x < 0):
            raise ValueError("%s of %s must be a count, got %r" % (name, id_, x))
    if n is not None and k is not None and k > n:
        raise ValueError("%s: k %d > n %d" % (id_, k, n))
    if ci95 is not None:
        if ci_unit not in CI_UNITS:
            raise ValueError("%s: an interval needs ci_unit in %s" % (id_, CI_UNITS))
        if len(ci95) != 2 or any(x is None for x in ci95):
            raise ValueError("%s: ci95 must be [lo, hi]" % id_)
        ci95 = [float(_num(x, "ci95 of %s" % id_)) for x in ci95]
        if ci95[0] > ci95[1]:
            raise ValueError("%s: reversed interval %s" % (id_, ci95))
    elif ci_unit is not None:
        raise ValueError("%s: ci_unit without an interval" % id_)
    if status not in STATUSES:
        raise ValueError("%s: status %r" % (id_, status))
    if tree_value is not None and (not isinstance(tree_value, str) or not tree_value.strip()):
        raise ValueError("%s: tree_value must be a non-empty string" % id_)
    for field, text in (("source", source), ("script", script), ("recipe", recipe), ("section", section)):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("%s of %s is empty" % (field, id_))
    e = {"id": id_, "value": value, "n": n, "k": k, "ci95": ci95, "ci_unit": ci_unit, "paper_term": paper_term,
         "source": source, "source_keys": source_keys or "", "script": script, "recipe": recipe, "status": status,
         "section": section, "tree_value": tree_value, "note": note or ""}
    if unsourced:
        e["match"] = "unsourced"          # the one match value a coder may set (vn_common.check_entry)
    return e


def ci_of(block):
    """(ci95, ci_unit) of a {point, ci95} block of eval_bench (None when the interval is missing)."""
    ci = block.get("ci95") if isinstance(block, dict) else None
    if not ci or ci[0] is None:
        return None, None
    return [float(ci[0]), float(ci[1])], "clip"


def primary_section(sec):
    """The one section an entry is filed under. The merger groups entries by their exact section (INTERFACE §1 shows
    one, "§5.3"), so a list of places ("Table 3; §5.3") reduces to the first (the tree's, when the tree cites the
    number); §5.3 and Table 3 are one group; the post hoc checks C3-C9 belong to Supplement S4."""
    first = sec.split(";")[0].strip()
    if first in ("§5.3", "Table 3"):
        return "§5.3/Table 3"
    if re.match(r"^C[0-9]$", first):
        return "S4 (%s)" % first
    return first


class Collector:
    """Entries of one script: tree-cited ids go to the numbers file, the rest wherever the caller says."""

    def __init__(self, script):
        self.script = script
        self.path = "paper/verify/%s.py" % script
        self.entries, self.grid = [], []
        self.ids = set()                  # every id added, numbers file and grid together (one owner per id)
        self.anchors, self.parts = [], []
        self.md = []                      # report sections (markdown strings), in order

    def add(self, id_, value, paper_term, recipe, status, section, source, grid=False, **kw):
        if id_ in self.ids:
            raise ValueError("%s added twice by %s" % (id_, self.script))
        tv, sec = None, section
        if id_ in TREE:
            tv, sec, owner = TREE[id_]
            if owner != self.script:
                raise ValueError("%s is owned by %s, not %s" % (id_, owner, self.script))
            if section and section not in sec:
                sec = sec + "; " + section
            grid = False
        e = make_entry(id_, value, paper_term, source, self.path, recipe, status, primary_section(sec),
                       tree_value=tv, **kw)
        (self.grid if grid else self.entries).append(e)
        self.ids.add(id_)
        return e

    def anchor(self, check, name, ok, detail):
        self.anchors.append({"check": check, "anchor": name, "pass": bool(ok), "detail": detail})
        log("ANCHOR %s [%s] %s: %s" % ("PASS" if ok else "FAIL", check, name, detail))
        return bool(ok)

    def require(self, check, name, ok, detail):
        if not self.anchor(check, name, ok, detail):
            raise AnchorFailure("[%s] %s: %s" % (check, name, detail))

    def run(self, name, fn):
        t0 = time.time()
        try:
            fn()
            self.parts.append((name, "done", ""))
        except AnchorFailure as e:
            self.parts.append((name, "STOPPED (anchor failed)", str(e)))
        except Exception:                                                            # noqa: BLE001 (loud, kept)
            self.parts.append((name, "CRASHED", traceback.format_exc()))
        log("part %s: %s (%.1f s)" % (name, self.parts[-1][1], time.time() - t0))
        if self.parts[-1][2]:
            log(self.parts[-1][2])


class AnchorFailure(Exception):
    pass


# ---------------------------------------------------------------- numbers helpers

def printed_match(value, printed):
    """True when value, rounded to the precision of the printed number, gives that number (a printed % compares
    100 x value; thousands separators and signs are ignored)."""
    if isinstance(value, str):
        return value.strip() == printed.strip()
    s = printed.strip().replace(",", "").replace("−", "-")
    pct = s.endswith("%")
    s = s.rstrip("%").strip()
    dec = len(s.split(".")[1]) if "." in s else 0
    v = float(value) * (100.0 if pct else 1.0)
    return "%.*f" % (dec, v) == "%.*f" % (dec, float(s))


def extremes(values):
    """((label of the minimum, minimum), (label of the maximum, maximum)) of {label: number}."""
    items = sorted(values.items(), key=lambda kv: (kv[1], kv[0]))
    return items[0], items[-1]


def signed(x, nd=3):
    return ("+" if x >= 0 else "-") + "%.*f" % (nd, abs(x))


def fmt_ci(ci, nd=3, sign=False):
    if not ci:
        return ""
    f = (lambda x: signed(x, nd)) if sign else (lambda x: "%.*f" % (nd, x))
    return " [%s, %s]" % (f(ci[0]), f(ci[1]))


def extra_metrics(type_, p, y):
    """The post hoc metrics the stored scorer lacks, on one set of rows: the unified ECE (eval_typed.ece: top label,
    10 equal-width bins, 1.0 in the last bin) and, for Yes/No, the yes-rate (share of rows whose decision is yes under
    eval_typed.decisions, a tie going to the later candidate, yes)."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    rs = et.row_scores(p, y, type_)
    out = {"ece": et.ece(rs["conf"], rs["correct"])}
    if type_ == "noul":
        out["yes_rate"] = float((et.decisions(p) == 1).mean())
    return out


def load_preds(type_):
    """(d, p): row fields and {variant: p [n, K]} of film15_eval/results/preds_<type>.npz (rows sorted by key, the
    scorer's order); the variants must be exactly frozen_heads.VARIANTS[type]."""
    path = os.path.join(FILM, "results", "preds_%s.npz" % type_)
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in ("key", "item_id", "video_id", "view", "label", "n_cand", "scope", "hit",
                               "evidence_span", "fps")}
        names = sorted(k[3:] for k in z.files if k.startswith("p__"))
        if names != sorted(fh.VARIANTS[type_]):
            raise ValueError("%s: variants %s, expected %s" % (path, names, fh.VARIANTS[type_]))
        p = {v: z["p__" + v] for v in fh.VARIANTS[type_]}
    if d["key"].tolist() != sorted(d["key"].tolist()):
        raise ValueError("%s: rows are not in key order" % path)
    return d, p


def load_results():
    with open(RESULTS_JSON) as f:
        return json.load(f)


# ---------------------------------------------------------------- outputs

def write_entries(path, entries):
    """A JSON list of entries sorted by id; refuses duplicate ids."""
    ids = [e["id"] for e in entries]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError("duplicate ids in %s: %s" % (path, dup[:10]))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(sorted(entries, key=lambda e: e["id"]), f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def merger_check(entries):
    """["id: error"] of the entries the merger's own validator (Coder P's vn_common.check_entry, imported read-only)
    refuses; one "vn_common: ..." item when that module cannot be imported."""
    try:
        import vn_common
    except Exception as e:                                                          # noqa: BLE001 (reported)
        return ["vn_common: not importable (%s: %s)" % (type(e).__name__, e)]
    bad = []
    for e in entries:
        try:
            vn_common.check_entry(e)
        except ValueError as err:
            bad.append("%s: %s" % (e.get("id"), err))
    return bad


def cross_file_duplicates():
    """{id: [files]} for ids that appear more than once over every out/*_numbers.json (anyone's)."""
    seen = {}
    for path in sorted(glob.glob(os.path.join(OUT, "*_numbers.json"))):
        try:
            with open(path) as f:
                rows = json.load(f)
        except (OSError, ValueError) as e:
            seen.setdefault("<unreadable>", []).append("%s (%s)" % (os.path.basename(path), e))
            continue
        for r in rows if isinstance(rows, list) else []:
            seen.setdefault(r.get("id"), []).append(os.path.basename(path))
    return {i: f for i, f in seen.items() if len(f) > 1}


def write_section(name, text):
    """Write out/report_sections/<name>.md and rebuild out/bench_checks_report.md from every section present."""
    os.makedirs(SECTIONS, exist_ok=True)
    with open(os.path.join(SECTIONS, name + ".md"), "w") as f:
        f.write(text.rstrip() + "\n")
    parts = sorted(glob.glob(os.path.join(SECTIONS, "*.md")))
    head = ["# 500-clip benchmark: verified numbers and post hoc checks (Coder F1)", "",
            "Generated by paper/verify/bench_tables.py, bench_facts.py and bench_checks.py (sections below, each "
            "rewritten when its script runs). Values come from stored artifacts only; the tree is the comparison "
            "column. ECE = the unified equal-width ECE (eval_typed.ece) unless marked equal-mass. CIs: 1,000 clip "
            "resamples, seed 0 (eval_bench's resample set).", ""]
    body = []
    for p in parts:
        with open(p) as f:
            body.append(f.read().rstrip() + "\n")
    tmp = REPORT + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(head) + "\n" + "\n".join(body))
    os.replace(tmp, REPORT)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def finish(col, numbers_name, grid_name, sections_md, extra_files=()):
    """Write the script's numbers and grid files and its report section; check tree coverage and cross-file
    duplicates; return the exit code (non-zero on any failed anchor, stopped or crashed part, missing tree id or
    duplicate id)."""
    problems = []
    ids = {e["id"] for e in col.entries}
    missing = sorted(i for i, (_, _, owner) in TREE.items() if owner == col.script and i not in ids)
    if missing:
        problems.append("tree ids not emitted: %s" % missing)
    bad = merger_check(col.entries + col.grid)
    if bad:
        problems.append("%d entries fail the merger's check_entry (first %s)" % (len(bad), bad[:3]))
    write_entries(os.path.join(OUT, numbers_name), col.entries)
    if grid_name:
        write_entries(os.path.join(OUT, grid_name), col.grid)
    dups = cross_file_duplicates()
    if dups:
        problems.append("duplicate ids across out/*_numbers.json: %s" % dict(list(dups.items())[:10]))
    failed = [a for a in col.anchors if not a["pass"]]
    bad_parts = [p for p in col.parts if p[1] != "done"]
    if failed:
        problems.append("%d anchor(s) failed" % len(failed))
    if bad_parts:
        problems.append("parts not done: %s" % [(p[0], p[1]) for p in bad_parts])
    lines = ["## Run status: %s" % col.path, "",
             "- Parts: " + "; ".join("%s: %s" % (p[0], p[1]) for p in col.parts),
             "- Anchors: %d passed, %d failed" % (len(col.anchors) - len(failed), len(failed)),
             "- Entries: %d in out/%s%s" % (len(col.entries), numbers_name,
                                            (", %d in out/%s" % (len(col.grid), grid_name)) if grid_name else ""),
             "- Problems: " + ("; ".join(problems) if problems else "none"), ""]
    if col.anchors:
        lines += ["Anchors (MUST values of EXPECTATIONS_CPU_CHECKS_20261206.md and stored-value reproductions):", "",
                  md_table(["check", "anchor", "result", "detail"],
                           [[a["check"], a["anchor"], "PASS" if a["pass"] else "**FAIL**", a["detail"]]
                            for a in col.anchors]), ""]
    for p in bad_parts:
        lines += ["Part %s %s:" % (p[0], p[1]), "", "```", p[2].strip(), "```", ""]
    write_section(sections_md, "\n".join(col.md) + "\n\n" + "\n".join(lines))
    for x in extra_files:
        log("wrote %s" % x)
    log("wrote out/%s (%d entries)%s; report section %s" % (
        numbers_name, len(col.entries), (", out/%s (%d)" % (grid_name, len(col.grid))) if grid_name else "",
        sections_md))
    for pr in problems:
        log("PROBLEM: %s" % pr)
    return 1 if problems else 0
