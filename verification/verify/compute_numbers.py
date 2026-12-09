#!/usr/bin/env python3
"""Compute budget and artifact checksums for supplement S5 (task 9, 2026-12-08): out/compute_numbers.json.

  cd <project root>
  /usr/bin/python3 -B paper/verify/compute_numbers.py --refresh-sacct        # login node: rewrite the Slurm snapshot
  srun --partition=compute --exclude='compute[005-007]' -c 8 --mem=32G -t 30 \
       env PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B paper/verify/compute_numbers.py

Definitions (each recipe repeats the one it uses):
  wall-clock hours  length of the union of the intervals of the jobs of a part (or stage): the time during which at
                    least one of them ran. Gaps between sequential jobs do not count; overlapping shards count once.
  GPU-hours         sum over Slurm jobs and array tasks (each task counts) of elapsed time x GPUs allocated.
Sources. Primary: the start and end of each job come from the job's own log or run record (scheduler line, `date`
header, stamped lines, run-record start/finish). Slurm accounting is a cross-check only: it is read from the saved
snapshot out/compute_sacct_snapshot.txt (written read-only by --refresh-sacct, never by a normal run, so reruns and
tests are deterministic), and every difference of log vs. Slurm elapsed or start is recorded in the entry notes. Two
kinds of log carry relative times only (head fitting, the CPU parameter check): their duration is the log's own last
relative stamp and their placement in time is the start of the matched Slurm record (said in the recipe).
GPUs per job: the GPU listing lines each job log prints (cross-checked against the Slurm allocation); one GPU model
everywhere (asserted).
Counted: the production runs of each stage, including cancelled attempts that the next run resumed or replaced.
Not counted: tests, probes, trial and pilot runs, timing runs, dry runs, consistency checks and diagnostics (EXCLUDED
below, with their Slurm ids where known). Shared GPUs: part of the frozen-head readout ran as worker processes on GPUs
shared with other jobs, outside any Slurm allocation (logs/share). Those launches are separate entries (launches,
summed resident hours, union wall-clock, duty cap) and never enter GPU-hours.
Checksums: SHA-256 of the release files (items and clips asserted against the release metadata), the selected KL-LoRA
checkpoint (asserted against the results manifest), the three stored frozen-head fit files (the full-train fits with
their fitted parameters; the State-Head projection is not stored in them) and, as a separately named artifact, the
frozen-head parameter bundle of the benchmark evaluation (prefix asserted against its gate log).
Never copies a log line into an entry or prints one: selection and decode logs name source videos.
Python 3.9, standard library only.
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
import subprocess
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import vn_common as vc  # noqa: E402
import phase1_common as pc  # noqa: E402

SCRIPT = "paper/verify/compute_numbers.py"
NUMBERS = "compute_numbers.json"
SNAPSHOT = os.path.join(vc.OUT, "compute_sacct_snapshot.txt")
SECTION = "S5"
CST = dt.timezone(dt.timedelta(hours=-6))       # every log and Slurm time here is CST (Nov 28 - Dec 4, no DST change)
SACCT_FORMAT = "JobID,JobName,Elapsed,Start,End,State,AllocTRES"
ELAPSED_TOL_S = 60                              # a larger |log - Slurm| elapsed difference is listed as a disagreement
START_TOL_S = 120

R = vc.ROOT
SEL = os.path.join(R, "benchmark", "selection")
TYPED = os.path.join(R, "vcdm_typed")
LORA = os.path.join(R, "vcdm_lora")
BENCH = os.path.join(R, "film15_eval")

SEL_SEARCH = [os.path.join(SEL, "logs", n) for n in (
    "local_20261203T010142.log", "global_20261203T012410.log", "global_resume_20261203T020339.log",
    "global_resume_20261203T020936.log")] + [os.path.join(SEL, "ext500", "logs", n) for n in (
        "run_20261203T123509.log", "run_20261203T130517.log")]
SEL_EXTRACT = [os.path.join(SEL, "logs", "decode_main_20261203T025057.log"),
               os.path.join(SEL, "ext500", "logs", "decode_20261203T182241.log"),
               os.path.join(SEL, "ext500", "logs", "decode_20261203T184044.log")]
ASCENT_LOG = os.path.join(SEL, "ext500", "logs", "run_20261203T130517.log")
FROZEN_DECODE_GLOB = os.path.join(TYPED, "logs", "slurm", "vcdm_decode_*.out")
FROZEN_READOUT = [os.path.join(TYPED, "queue", "mass_20261129", "slurm", "vcdm_q_%s.out" % j) for j in ("65101", "65102")]
FROZEN_RUNINFO_GLOB = os.path.join(TYPED, "runs", "mass_*", "typed_shard*_runinfo.json")
FROZEN_FIT = [(os.path.join(TYPED, "logs", "eval_mass_%s_20261129.log" % s), j)
              for s, j in (("ch", "65105"), ("sc", "65114"), ("nu", "65124"))]
# shared-GPU sessions of the readout shards and of the two readout gates; smoke tests, dry runs and diagnostics are not
# counted (EXCLUDED)
FROZEN_SHARED_GLOBS = [os.path.join(TYPED, "logs", "share", p) for p in (
    "mass_ch_20261129_*.jsonl", "mass_nu_20261129_*.jsonl", "mass_sc_20261129_*.jsonl", "gmatch_20261129_*.jsonl",
    "gscore_20261129_*.jsonl")]
LORA_GATE = os.path.join(LORA, "logs", "e2gate_65575.out")
LORA_GATE_REPORT = os.path.join(LORA, "logs", "gate_report.json")
LORA_TRAIN = os.path.join(LORA, "logs", "e2train_65576.out")
LORA_TRAIN_RUNINFO = os.path.join(LORA, "runs", "train_20261130", "runinfo.json")
LORA_EVAL = [os.path.join(LORA, "logs", "e2eval_65577_%d.out" % k) for k in (0, 1)]
LORA_EVAL_RUNINFO_GLOB = os.path.join(LORA, "runs", "eval_train_20261130", "typed_shard*_runinfo.json")
BENCH_DECODE = os.path.join(BENCH, "logs", "decode_full_20261204T004548.log")
BENCH_BUNDLE = (os.path.join(BENCH, "logs", "gate_frozen_20261204.log"), "66291")
BENCH_GATE = os.path.join(BENCH, "logs", "f15gate_66302.out")
BENCH_READOUT = [os.path.join(BENCH, "logs", "f15%s%d_%d.out" % (r, k, 66303 + 4 * (r == "b") + k))
                 for r in ("a", "b") for k in range(4)]
BENCH_RUNINFO_GLOB = os.path.join(BENCH, "runs", "run_[ab]", "typed_shard*_runinfo.json")
BENCH_SCORE = os.path.join(BENCH, "logs", "f15eval_66311.out")

RELEASE = os.path.join(R, "benchmark", "release", "film15", "data")
CKPT = os.path.join(LORA, "checkpoints", "train_20261130", "ckpt_row17500.pt")
CKPT_MANIFEST = os.path.join(LORA, "MANIFEST_EXP2_RESULTS.sha256")
FROZEN_FITS = (("choice", "Choice", "mass_ch_20261129", "choice"), ("yesno", "Yes/No", "mass_nu_20261129", "noul"),
               ("score", "Score", "mass_sc_20261129", "score"))
BUNDLE_NPZ = os.path.join(BENCH, "results", "frozen_params.npz")
BUNDLE_JSON = os.path.join(BENCH, "results", "frozen_params.json")

# Not counted (reason; Slurm ids where the logs or accounting name them). Queried for the snapshot, for the record.
EXCLUDED = (
    ("selection: pilot clip decodes", ("66109", "66111"), "pilot runs"),
    ("selection: round-2 pre-run checks, verification and dry run", ("66251", "66253", "66255", "66263"),
     "checks and dry run"),
    ("frozen heads: smoke tests, dry runs and diagnostics on shared GPUs (logs/share smoke_e2e_*, dry*; logs/diag)",
     (), "tests and diagnostics"),
    ("benchmark evaluation: gate try, decode trials, probe, tests, timing, consistency checks",
     ("66288", "66289", "66290", "66292", "66293", "66294", "66295", "66296", "66298", "66299", "66300", "66301"),
     "tests, trials, probes, timing"),
)
NOT_COVERED = ("benchmark item writing by API calls (no compute logs here)",
               "corpus clip embeddings (computed before this project)",
               "KL-LoRA CPU scoring and the matched-control fits (their logs are outside the logs folder, not named "
               "by its launch record)",
               "KL-LoRA item building and CPU model checks (data preparation and checks)",
               "the leave-one-dataset-out Score refits and per-level offsets (CPU only; logs in another folder)",
               "visual quality review of clips (by people)")

MONTHS = {m: i + 1 for i, m in enumerate(("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov",
                                          "Dec"))}
ELAPSED_RE = re.compile(r"^(?:(\d+)-)?(\d+):(\d\d):(\d\d)$")
DATE_HDR_RE = re.compile(r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) +(\d{1,2}) "
                         r"(\d{1,2}):(\d\d):(\d\d) (AM|PM) [A-Z]{3,4} (\d{4})\b")
ISO_RE = re.compile(r"^(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)([-+]\d{4})?$")
ISO_LINE_RE = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[-+]\d{4}) ")
TOD_RE = re.compile(r"^(\d\d):(\d\d):(\d\d)$")
TOD_LINE_RE = re.compile(r"^(\d\d:\d\d:\d\d) ")
JOB_LINE_RE = re.compile(r"^srun: job (\d+) queued")
CANCEL_RE = re.compile(r"CANCELLED AT (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)")
GPU_LINE_RE = re.compile(r"^\d+, (NVIDIA [^,]+), ")
REL_RE = re.compile(r"^\[\s*([\d.]+) s\]")
FILE_JOB_RE = re.compile(r"_(\d+)(?:_(\d+))?\.out$")
NAME_STAMP_RE = re.compile(r"_(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)(\d\d)\.log$")
DECODED_RE = re.compile(r"^decoded \d+ clips .* in ([\d.]+) s\s*$")
SECONDS_RE = re.compile(r"\"seconds\": ([\d.]+)")
DECODE_HDR_RE = re.compile(r"\bjob (\d+)_(\d+) of \d+ tasks\b")
QHDR_RE = re.compile(r"^(\d\d:\d\d:\d\d) job (\d+) on ")


# ---------------------------------------------------------------------------------------------------- parsing helpers

def parse_elapsed(s):
    """Slurm elapsed [D-]HH:MM:SS -> seconds (int)."""
    m = ELAPSED_RE.match((s or "").strip())
    if not m:
        raise ValueError("not a Slurm elapsed time: %r" % (s,))
    d, h, mi, se = m.groups()
    return int(d or 0) * 86400 + int(h) * 3600 + int(mi) * 60 + int(se)


def parse_date_header(text):
    """The first `date` output in text ("Fri Dec  4 01:11:28 AM CST 2026") -> aware datetime (CST), else None."""
    m = DATE_HDR_RE.search(text or "")
    if not m:
        return None
    mon, day, hh, mi, se, ampm, year = m.groups()
    h = int(hh) % 12 + (12 if ampm == "PM" else 0)
    return dt.datetime(int(year), MONTHS[mon], int(day), h, int(mi), int(se), tzinfo=CST)


def parse_iso(s):
    """2026-12-03T13:19:35-0600 or 2026-12-03T13:19:35 (Slurm, local CST) -> aware datetime."""
    m = ISO_RE.match((s or "").strip())
    if not m:
        raise ValueError("not an ISO time stamp: %r" % (s,))
    y, mo, d, h, mi, se, off = m.groups()
    tz = CST
    if off:
        sign = -1 if off[0] == "-" else 1
        tz = dt.timezone(sign * dt.timedelta(hours=int(off[1:3]), minutes=int(off[3:5])))
    return dt.datetime(int(y), int(mo), int(d), int(h), int(mi), int(se), tzinfo=tz)


def tod_after(base, hhmmss):
    """The first instant at or after base whose time of day is hhmmss (a log that stamps time of day only; a job that
    crosses midnight ends on the next day)."""
    m = TOD_RE.match(hhmmss)
    if not m:
        raise ValueError("not a time of day: %r" % (hhmmss,))
    cand = base.replace(hour=int(m.group(1)), minute=int(m.group(2)), second=int(m.group(3)), microsecond=0)
    if cand < base.replace(microsecond=0):
        cand += dt.timedelta(days=1)
    return cand


def union_seconds(intervals):
    """Length (s) of the union of (start, end) intervals; an interval that ends before it starts is refused."""
    iv = sorted(intervals)
    for a, b in iv:
        pc.require(b >= a, "interval ends before it starts: %s -> %s" % (a, b))
    total, cur_a, cur_b = 0.0, None, None
    for a, b in iv:
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                total += (cur_b - cur_a).total_seconds()
            cur_a, cur_b = a, b
        elif b > cur_b:
            cur_b = b
    if cur_b is not None:
        total += (cur_b - cur_a).total_seconds()
    return total


def gpu_hours(jobs):
    """Sum over jobs (each array task is its own job) of elapsed x GPUs, in hours."""
    return sum((j["end"] - j["start"]).total_seconds() * j["gpus"] for j in jobs) / 3600.0


def tres_gpus(tres):
    m = re.search(r"(?:^|,)gres/gpu(?::[^=,]+)?=(\d+)", tres or "")
    return int(m.group(1)) if m else 0


def parse_sacct(text):
    """{job id: {name, elapsed_s, start, end, state, gpus}} of a `sacct -X -P` snapshot ('#' lines are comments)."""
    out, header = {}, None
    for ln in text.splitlines():
        if not ln.strip() or ln.startswith("#"):
            continue
        cells = ln.split("|")
        if header is None:
            header = cells
            pc.require(header[:7] == SACCT_FORMAT.split(","), "unexpected sacct header %r" % (header,))
            continue
        rec = dict(zip(header, cells))
        out[rec["JobID"]] = {"name": rec["JobName"], "elapsed_s": parse_elapsed(rec["Elapsed"]),
                             "start": parse_iso(rec["Start"]), "end": parse_iso(rec["End"]), "state": rec["State"],
                             "gpus": tres_gpus(rec["AllocTRES"])}
    return out


def make_entry(id_, value, paper_term, source, source_keys, recipe, note="", n=None):
    return vc.entry(id_, value, paper_term, source, source_keys, recipe, "measured", SECTION, SCRIPT, n=n, note=note)


# ---------------------------------------------------------------------------------------------------- log readers

def read_lines(path):
    with open(path, errors="replace") as f:
        return f.read().splitlines()


def record(job, start, end, gpus, how, path, state="completed", gpu_model=None):
    pc.require(start is not None and end is not None and end >= start,
               "%s: no valid start/end in %s" % (job, vc.rel(path)))
    return {"job": job, "start": start, "end": end, "gpus": gpus, "gpu_model": gpu_model, "state": state, "how": how,
            "log": vc.rel(path)}


def gpu_listing(lines):
    """(GPU count, model or None) from the nvidia-smi listing lines a job prints at its top."""
    models = [m.group(1) for m in (GPU_LINE_RE.match(ln) for ln in lines[:12]) if m]
    pc.require(len(set(models)) <= 1, "mixed GPU models %s" % sorted(set(models)))
    return len(models), (models[0] if models else None)


def scheduler_job(lines, path):
    for ln in lines[:6]:
        m = JOB_LINE_RE.match(ln)
        if m:
            return m.group(1)
    raise pc.AnchorError("no scheduler job line in %s" % vc.rel(path))


def selection_run(path):
    """Selection stage log: start = stamp of its '=== ... start' line; end = stamp of its '=== ... done in' line, or
    the scheduler's cancellation stamp for a cancelled attempt."""
    lines = read_lines(path)
    jid = scheduler_job(lines, path)
    start = end = None
    state = None
    for ln in lines:
        m = ISO_LINE_RE.match(ln)
        if m and "=== " in ln and ": start" in ln and start is None:
            start = parse_iso(m.group(1))
        elif m and "=== " in ln and ": done in " in ln:
            end, state = parse_iso(m.group(1)), "completed"
        c = CANCEL_RE.search(ln)
        if c and end is None:
            end, state = parse_iso(c.group(1)), "cancelled"
    how = "start: '=== start' line stamp; end: %s" % ("'=== done' line stamp" if state == "completed" else
                                                      "scheduler cancellation stamp")
    return record(jid, start, end, 0, how, path, state=state)


def name_stamp(path):
    m = NAME_STAMP_RE.search(os.path.basename(path))
    pc.require(m is not None, "no time stamp in the file name %s" % vc.rel(path))
    return dt.datetime(*[int(x) for x in m.groups()], tzinfo=CST)


def selection_decode(path):
    """Clip extraction log: start = file-name stamp; duration = its 'decoded N clips ... in X s' line."""
    lines = read_lines(path)
    jid = scheduler_job(lines, path)
    secs = [float(m.group(1)) for m in (DECODED_RE.match(ln) for ln in lines) if m]
    pc.require(len(secs) == 1, "%s: %d 'decoded' lines" % (vc.rel(path), len(secs)))
    start = name_stamp(path)
    return record(jid, start, start + dt.timedelta(seconds=secs[0]), 0,
                  "start: file-name stamp; duration: 'decoded ... in X s' line", path)


def bench_decode(path):
    """Benchmark frame decoding log: start = file-name stamp; duration = 'seconds' of its summary line; the job id is
    the one in the decode record name it writes."""
    lines = read_lines(path)
    ids = sorted({m.group(1) for ln in lines for m in re.finditer(r"decode_bench_(\d+)\.jsonl", ln)})
    pc.require(len(ids) == 1, "%s: job ids %s" % (vc.rel(path), ids))
    secs = [float(m.group(1)) for ln in lines if ln.startswith("summary ") for m in [SECONDS_RE.search(ln)] if m]
    pc.require(len(secs) == 1, "%s: %d summary seconds" % (vc.rel(path), len(secs)))
    start = name_stamp(path)
    return record(ids[0], start, start + dt.timedelta(seconds=secs[0]), 0,
                  "start: file-name stamp; duration: summary 'seconds'", path)


def slurm_decode_task(path):
    """Array-task log of the public-set frame decoding: start = header `date`; end = footer 'done <date>'."""
    m = re.search(r"_(\d+)_(\d+)\.out$", path)
    pc.require(m is not None, "no job/task in %s" % vc.rel(path))
    jid = "%s_%s" % m.groups()
    lines = read_lines(path)
    h = DECODE_HDR_RE.search(lines[0])
    pc.require(h is not None and "%s_%s" % h.groups() == jid, "%s: header job differs from the file name" % jid)
    ends = [parse_date_header(ln) for ln in lines if ln.startswith("done ")]
    pc.require(len(ends) == 1, "%s: %d footer lines" % (jid, len(ends)))
    return record(jid, parse_date_header(lines[0]), ends[0], 0, "start: header date; end: footer date", path)


def runinfo_launches(paths):
    out = []
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        for la in d.get("launches", []):
            out.append(dict(la, _file=vc.rel(p)))
    return out


def queue_job(path, launches):
    """GPU queue job (time of day only): start = header time; its date = that of the earliest run launch recorded with
    this Slurm job id; end = the last stamped line (rolled over midnight when needed)."""
    jid = FILE_JOB_RE.search(os.path.basename(path)).group(1)
    lines = read_lines(path)
    h = QHDR_RE.match(lines[0])
    pc.require(h is not None and h.group(2) == jid, "%s: header job differs from the file name" % jid)
    gpus, model = gpu_listing(lines)
    mine = sorted(parse_iso(la["started"]) for la in launches if str(la.get("slurm_job_id")) == jid)
    pc.require(mine, "%s: no run launch records this job" % jid)
    first = mine[0]
    hh, mm, ss = (int(x) for x in h.group(1).split(":"))
    start = first.replace(hour=hh, minute=mm, second=ss, microsecond=0)
    if start > first:
        start -= dt.timedelta(days=1)
    pc.require((first - start).total_seconds() < 6 * 3600, "%s: header time far from the first launch" % jid)
    last = [m.group(1) for m in (TOD_LINE_RE.match(ln) for ln in lines) if m][-1]
    return record(jid, start, tod_after(start, last), gpus,
                  "start: header time, dated by the first run launch of this job; end: last stamped line", path,
                  gpu_model=model)


def header_job(path, end_rule, end_record=None):
    """Job log with a `date` header (job id from the file name). end_rule: 'done' (last 'typed_shard..: done' stamp),
    'stopped' ('training stopped: completed' stamp), 'last_stamp' (last stamped line), 'relative' (start + last
    relative stamp) or 'record' (end_record, from the job's run record)."""
    jm = FILE_JOB_RE.search(os.path.basename(path))
    pc.require(jm is not None, "no job id in %s" % vc.rel(path))
    jid = jm.group(1) + ("_" + jm.group(2) if jm.group(2) else "")
    lines = read_lines(path)
    start = parse_date_header(lines[0])
    pc.require(start is not None, "%s: no date header" % jid)
    gpus, model = gpu_listing(lines)
    if end_rule in ("done", "stopped", "last_stamp"):
        pat = {"done": re.compile(r"^(\d\d:\d\d:\d\d) typed_shard\d+of\d+: done;"),
               "stopped": re.compile(r"^(\d\d:\d\d:\d\d) training stopped: completed"),
               "last_stamp": TOD_LINE_RE}[end_rule]
        hits = [m.group(1) for m in (pat.match(ln) for ln in lines) if m]
        pc.require(hits, "%s: no end line (%s)" % (jid, end_rule))
        end = tod_after(start, hits[-1])
        how = {"done": "'done' line stamp", "stopped": "'training stopped' line stamp",
               "last_stamp": "last stamped line (no stamped end line)"}[end_rule]
    elif end_rule == "relative":
        secs = [float(m.group(1)) for m in (REL_RE.match(ln) for ln in lines) if m]
        pc.require(secs, "%s: no relative stamps" % jid)
        end, how = start + dt.timedelta(seconds=max(secs)), "header date + last relative stamp"
    elif end_rule == "record":
        end, how = end_record, "run record 'finished'"
    else:
        raise ValueError(end_rule)
    return record(jid, start, end, gpus, "start: header date; end: " + how, path, gpu_model=model)


def relative_job(path, jid, sacct):
    """A log with relative stamps only: duration = its last relative stamp; start = the matched Slurm record."""
    lines = read_lines(path)
    secs = [float(m.group(1)) for m in (REL_RE.match(ln) for ln in lines) if m]
    pc.require(secs, "%s: no relative stamps" % vc.rel(path))
    pc.require(jid in sacct, "job %s not in the Slurm snapshot" % jid)
    s = sacct[jid]
    pc.require(abs(max(secs) - s["elapsed_s"]) <= 10, "%s: log duration %.1f s vs Slurm %s %d s: not the same job" % (
        vc.rel(path), max(secs), jid, s["elapsed_s"]))
    return record(jid, s["start"], s["start"] + dt.timedelta(seconds=max(secs)), 0,
                  "duration: last relative stamp of the log; start: Slurm record %s (the log has relative times only; "
                  "matched by duration)" % jid, path)


def shared_launches(paths):
    """Worker launches on shared GPUs: per sentinel session (event 'start'; dry sessions skipped), the interval from
    'worker_started' to the first 'worker_ended' / 'worker_killed' / summary."""
    out = []
    for p in paths:
        sess, active = None, None
        with open(p, errors="replace") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                kind, ev = d.get("kind"), d.get("event")
                if kind == "event" and ev == "start":
                    pc.require(active is None, "%s: new session while a worker runs" % vc.rel(p))
                    sess = {"dry": bool(d.get("dry"))}
                elif kind == "event" and ev == "worker_started":
                    if sess is not None and not sess["dry"]:
                        active = (d["t"], d.get("duty"))
                elif active is not None and ((kind == "event" and ev in ("worker_ended", "worker_killed"))
                                             or kind == "summary"):
                    out.append({"start": dt.datetime.fromtimestamp(active[0], CST),
                                "end": dt.datetime.fromtimestamp(d["t"], CST), "duty": active[1], "file": vc.rel(p)})
                    active = None
        pc.require(active is None, "%s: a worker launch has no end" % vc.rel(p))
    return out


# ---------------------------------------------------------------------------------------------------- Slurm snapshot

def sacct_ids():
    ids = {"66101", "66118", "66123", "66125", "66258", "66264", "66128", "66284", "66285", "64886", "64887", "65101",
           "65102", "65105", "65114", "65124", "65575", "65576", "65577", "66291", "66297", "66302", "66311"}
    ids |= {str(66303 + k) for k in range(8)}
    for _, jobs, _ in EXCLUDED:
        ids |= set(jobs)
    return sorted(ids)


def refresh_snapshot():
    cmd = ["sacct", "-X", "-P", "-j", ",".join(sacct_ids()), "--format=" + SACCT_FORMAT]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, check=True)
    head = ("# Slurm accounting snapshot (read-only cross-check of the log times) written by %s --refresh-sacct\n"
            "# written: %s\n# command: %s\n" % (SCRIPT, time.strftime("%Y-%m-%d %H:%M:%S %Z"), " ".join(cmd)))
    vc.write_text(SNAPSHOT, head + res.stdout)
    pc.log("wrote %s (%d lines)" % (vc.rel(SNAPSHOT), res.stdout.count("\n")))


# ---------------------------------------------------------------------------------------------------- main

def hours(seconds):
    return seconds / 3600.0


def fmt_s(x):
    return ("%+d s" % round(x)) if x else "0 s"


def cross_check(jobs, sacct):
    """Per job: log - Slurm differences (elapsed, start) and the GPU count check. -> (notes, disagreements)."""
    notes, dis = [], []
    for j in jobs:
        s = sacct.get(j["job"])
        pc.require(s is not None, "job %s is not in the Slurm snapshot" % j["job"])
        pc.require(s["gpus"] == j["gpus"], "job %s: log shows %d GPUs, Slurm allocated %d" % (j["job"], j["gpus"],
                                                                                         s["gpus"]))
        d_el = (j["end"] - j["start"]).total_seconds() - s["elapsed_s"]
        d_st = (j["start"] - s["start"]).total_seconds()
        notes.append((j["job"], d_el, d_st))
        if abs(d_el) > ELAPSED_TOL_S or abs(d_st) > START_TOL_S:
            dis.append("%s: log - Slurm elapsed %s, start %s" % (j["job"], fmt_s(d_el), fmt_s(d_st)))
    return notes, dis


def check_note(notes):
    if not notes:
        return ""
    el = [n[1] for n in notes]
    st = [n[2] for n in notes]
    return ("Slurm cross-check (%d jobs): log - Slurm elapsed %s to %s, start %s to %s" % (
        len(notes), fmt_s(min(el)), fmt_s(max(el)), fmt_s(min(st)), fmt_s(max(st))))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refresh-sacct", action="store_true", help="rewrite the Slurm snapshot (read-only sacct) and exit")
    a = ap.parse_args(argv)
    if a.refresh_sacct:
        refresh_snapshot()
        return
    pc.log("compute_numbers: start")
    pc.require(os.path.exists(SNAPSHOT), "no Slurm snapshot: run with --refresh-sacct first")
    with open(SNAPSHOT) as f:
        sacct = parse_sacct(f.read())
    held = pc.other_numbers((NUMBERS,))

    # ---- jobs per part
    frozen_launches = runinfo_launches(sorted(glob.glob(FROZEN_RUNINFO_GLOB)))
    decode_logs = sorted(glob.glob(FROZEN_DECODE_GLOB),
                         key=lambda q: tuple(int(x) for x in re.search(r"_(\d+)_(\d+)\.out$", q).groups()))
    pc.require(len(decode_logs) == 17, "expected 17 public-set decode task logs, found %d" % len(decode_logs))
    with open(LORA_GATE_REPORT) as f:
        gate_rep = json.load(f)
    pc.require(str(gate_rep.get("slurm_job_id")) == "65575" and gate_rep.get("pass") is True,
               "gate report is not job 65575 / not passed")
    train_info = runinfo_launches([LORA_TRAIN_RUNINFO])
    eval_info = runinfo_launches(sorted(glob.glob(LORA_EVAL_RUNINFO_GLOB)))
    bench_info = runinfo_launches(sorted(glob.glob(BENCH_RUNINFO_GLOB)))
    shared_files = sorted({p for g in FROZEN_SHARED_GLOBS for p in glob.glob(g)})
    shared = shared_launches(shared_files)

    P = {}   # (stage, part) -> list of job records
    P[("selection", "search")] = [selection_run(p) for p in SEL_SEARCH]
    P[("selection", "extract")] = [selection_decode(p) for p in SEL_EXTRACT]
    P[("frozen", "decode")] = [slurm_decode_task(p) for p in decode_logs]
    P[("frozen", "readout")] = [queue_job(p, frozen_launches) for p in FROZEN_READOUT]
    P[("frozen", "fit")] = [relative_job(p, j, sacct) for p, j in FROZEN_FIT]
    P[("kllora", "gate")] = [header_job(LORA_GATE, "record", parse_iso(gate_rep["finished"]))]
    P[("kllora", "train")] = [header_job(LORA_TRAIN, "stopped")]
    P[("kllora", "eval")] = [header_job(p, "done") for p in LORA_EVAL]
    P[("bench", "decode")] = [bench_decode(BENCH_DECODE)]
    P[("bench", "bundle")] = [relative_job(BENCH_BUNDLE[0], BENCH_BUNDLE[1], sacct)]
    P[("bench", "gate")] = [header_job(BENCH_GATE, "last_stamp")]
    P[("bench", "readout")] = [header_job(p, "done") for p in BENCH_READOUT]
    P[("bench", "score")] = [header_job(BENCH_SCORE, "relative")]

    # ---- anchors on the job records
    ids = [j["job"] for js in P.values() for j in js]
    pc.require(len(ids) == len(set(ids)), "a job is counted twice: %s" % sorted({i for i in ids if ids.count(i) > 1}))
    pc.require([j["state"] for j in P[("selection", "search")]] ==
               ["completed", "cancelled", "cancelled", "completed", "cancelled", "completed"],
               "selection attempts: unexpected states")
    # run records agree with the job logs where both exist: each log end is within 5 s of a run record's finish
    for jobs, infos in ((P[("kllora", "train")], train_info), (P[("kllora", "eval")], eval_info),
                        (P[("bench", "readout")], bench_info)):
        fin = [parse_iso(la["finished"]) for la in infos if la.get("finished")]
        for j in jobs:
            pc.require(any(abs((f - j["end"]).total_seconds()) <= 5 for f in fin),
                       "job %s: no run record finishes at its log end" % j["job"])
    # the round-2 ascent anchor (VN sel.round2.ascent_s)
    stamps = {}
    for ln in read_lines(ASCENT_LOG):
        m = ISO_LINE_RE.match(ln)
        if m and ln[len(m.group(0)):].startswith("greedy done"):
            stamps["greedy"] = parse_iso(m.group(1))
        if m and ln[len(m.group(0)):].startswith("ascent: wall-time limit"):
            stamps["limit"] = parse_iso(m.group(1))
    ascent = (stamps["limit"] - stamps["greedy"]).total_seconds()
    pc.require(ascent == 12195 == held["sel.round2.ascent_s"][1]["value"],
               "round-2 ascent %r s vs VN sel.round2.ascent_s %r" % (ascent, held["sel.round2.ascent_s"][1]["value"]))
    # one GPU model and one GPU per GPU job, everywhere it is recorded
    gpu_jobs = [j for js in P.values() for j in js if j["gpus"]]
    models = {j["gpu_model"] for j in gpu_jobs} | {gate_rep.get("gpu")}
    models |= {la.get("gpu") for la in frozen_launches + train_info + eval_info + bench_info}
    pc.require(len(models) == 1 and None not in models, "GPU models %s" % sorted(map(str, models)))
    model = models.pop()
    pc.require({j["gpus"] for j in gpu_jobs} == {1}, "a GPU job holds other than one GPU")
    pc.require(all(la.get("gpu") == model for la in frozen_launches if not la.get("slurm_job_id")),
               "a shared-GPU launch ran on another model")
    pc.log("anchors: ascent %d s = VN sel.round2.ascent_s; GPU model %s, 1 GPU per GPU job (%d jobs)" % (
        ascent, model, len(gpu_jobs)))

    # ---- Slurm cross-check
    disagreements, part_notes = [], {}
    for key, jobs in P.items():
        notes, dis = cross_check(jobs, sacct)
        part_notes[key] = check_note(notes)
        disagreements += dis
    pc.log("Slurm cross-check: %d disagreement(s) beyond %d s elapsed / %d s start%s" % (
        len(disagreements), ELAPSED_TOL_S, START_TOL_S, (": " + "; ".join(disagreements)) if disagreements else ""))

    # ---- checksums
    meta_path = os.path.join(RELEASE, "metadata.json")
    with open(meta_path) as f:
        meta_files = json.load(f)["files"]
    sha = {"items": vc.sha256_file(os.path.join(RELEASE, "items.jsonl")),
           "clips": vc.sha256_file(os.path.join(RELEASE, "clips.jsonl")), "meta": vc.sha256_file(meta_path)}
    pc.require(sha["items"] == meta_files["items.jsonl"]["sha256"] and
               sha["clips"] == meta_files["clips.jsonl"]["sha256"], "release files differ from metadata.json hashes")
    sha["ckpt"] = vc.sha256_file(CKPT)
    man = [ln.split() for ln in read_lines(CKPT_MANIFEST) if ln.strip().endswith("checkpoints/train_20261130/"
                                                                                  "ckpt_row17500.pt")]
    pc.require(len(man) == 1 and man[0][0] == sha["ckpt"], "checkpoint differs from MANIFEST_EXP2_RESULTS.sha256")
    pc.require(held["config.lora.selected_row"][1]["value"] == 17500, "VN config.lora.selected_row is not 17,500")
    fit_sha = {}
    for key, _, run, typ in FROZEN_FITS:
        p = os.path.join(TYPED, "results", run, "results_typed.json")
        with open(p) as f:
            fit = json.load(f)["types"][typ]["fit"]
        heads = fit["heads"]
        pc.require(all(isinstance(heads[h]["theta"], list) and heads[h]["theta"] for h in ("A", "D")),
                   "%s: no fitted View-Head / State-Head parameters" % run)
        pc.require("components" not in fit["states"] and "T" in fit["T_global"], "%s: unexpected fit layout" % run)
        fit_sha[key] = (vc.sha256_file(p), p)
    sha["bundle"], sha["bundle_meta"] = vc.sha256_file(BUNDLE_NPZ), vc.sha256_file(BUNDLE_JSON)
    pref = sorted({m.group(1) for ln in read_lines(BENCH_BUNDLE[0])
                   for m in [re.search(r"frozen_params\.npz \(sha256 ([0-9a-f]{12})", ln)] if m})
    pc.require(len(pref) == 1 and sha["bundle"].startswith(pref[0]), "bundle hash differs from its gate log")
    pc.log("anchors: items/clips = metadata.json; checkpoint = results manifest; bundle prefix = gate log")

    # ---- entries
    WALL = ("wall-clock hours: length of the union of the jobs' intervals (time during which at least one ran; "
            "gaps do not count, overlapping jobs count once)")
    GPUH = "GPU-hours: sum over Slurm jobs and array tasks of elapsed time x GPUs allocated (from the jobs' logs)"
    STAGE = {"selection": "500-clip benchmark clip selection", "frozen": "frozen heads", "kllora": "KL-LoRA",
             "bench": "500-clip benchmark evaluation"}
    PART = {("selection", "search"): "clip search (local stage, global stage, round-2 extension; CPU)",
            ("selection", "extract"): "clip extraction (CPU)",
            ("frozen", "decode"): "frame decoding of the public videos (CPU)",
            ("frozen", "readout"): "readout and hidden-state extraction on allocated GPUs",
            ("frozen", "fit"): "head fitting and evaluation (CPU)",
            ("kllora", "gate"): "gate (GPU)", ("kllora", "train"): "training (GPU)",
            ("kllora", "eval"): "evaluation readout (GPU)",
            ("bench", "decode"): "frame decoding (CPU)",
            ("bench", "bundle"): "frozen-head parameter check (CPU)", ("bench", "gate"): "gate (GPU)",
            ("bench", "readout"): "readout (GPU)", ("bench", "score"): "scoring and bootstrap (CPU)"}
    E = []

    def src(jobs):
        logs = sorted({j["log"] for j in jobs})
        return logs[0] if len(logs) == 1 else ("%s (%d files)" % (os.path.commonprefix(logs) + "*", len(logs))
                                                if len(logs) > 3 else "; ".join(logs))

    def job_list(jobs):
        return ", ".join("%s %s s%s" % (j["job"], "{:,}".format(round((j["end"] - j["start"]).total_seconds())),
                                         "" if j["state"] == "completed" else " (" + j["state"] + ")") for j in jobs)

    for (st, pt), jobs in P.items():
        base = "compute.%s.%s" % (st, pt)
        hows = "; ".join(sorted({j["how"] for j in jobs}))
        cancelled = sum(j["state"] != "completed" for j in jobs)
        canc = " (%d cancelled attempt%s included)" % (cancelled, "s" * (cancelled > 1)) if cancelled else ""
        note = "jobs: %s. %s." % (job_list(jobs) if len(jobs) <= 8 else "%d array tasks %s to %s" % (
            len(jobs), jobs[0]["job"], jobs[-1]["job"]), part_notes[(st, pt)])
        term = "Compute, %s, %s" % (STAGE[st], PART[(st, pt)])
        E.append(make_entry(base + ".jobs", len(jobs), term + ": Slurm jobs (array tasks counted)", src(jobs),
                            "one job per log" + (" (array task from the file name)" if "_" in jobs[0]["job"] else ""),
                            "number of Slurm jobs and array tasks%s" % canc, note=note))
        E.append(make_entry(base + ".wall_hours", hours(union_seconds([(j["start"], j["end"]) for j in jobs])),
                            term + ": wall-clock hours", src(jobs), hows, WALL, note=note))
        gh = gpu_hours(jobs)
        E.append(make_entry(base + ".gpu_hours", gh if gh else 0, term + ": GPU-hours", src(jobs), hows + "; GPU "
                            "listing lines of each log", GPUH, note=note))
        gp = sorted({j["gpus"] for j in jobs})
        pc.require(len(gp) == 1, "%s: mixed GPU counts" % base)
        E.append(make_entry(base + ".gpus_per_job", gp[0], term + ": GPUs per job", src(jobs),
                            "GPU listing lines of each log; Slurm AllocTRES gres/gpu (cross-check)",
                            "GPUs listed by each job log (0 = CPU job); equal to the Slurm allocation"))

    # shared GPUs (no allocation): never in GPU-hours
    caps = {}
    for s in shared:
        caps[s["duty"]] = caps.get(s["duty"], 0) + 1
    pc.require(set(caps) <= {0.1, 1.0}, "unexpected duty caps %s" % caps)
    sh_src = "%s (%d files)" % (vc.rel(os.path.join(TYPED, "logs", "share")) + "/{mass_*,gmatch_*,gscore_*}.jsonl",
                                len(shared_files))
    sh_keys = "events start (dry flag), worker_started (t, duty), worker_ended / worker_killed / summary (t)"
    sh_note = ("readout shards of the three structures and the two readout gates; smoke tests, dry runs and "
               "diagnostics excluded; duty cap 0.1 = the worker may run at most 10%% of the time, 1.0 = idle card; "
               "%d launches at 0.1, %d at 1.0" % (caps.get(0.1, 0), caps.get(1.0, 0)))
    sh_term = "Compute, frozen heads, readout and hidden-state extraction on shared GPUs (no allocation)"
    E.append(make_entry("compute.frozen.shared.launches", len(shared), sh_term + ": worker launches", sh_src, sh_keys,
                        "number of worker launches (worker_started events in non-dry sessions)", note=sh_note))
    E.append(make_entry("compute.frozen.shared.wall_hours", hours(union_seconds([(s["start"], s["end"])
                                                                                 for s in shared])),
                        sh_term + ": wall-clock hours", sh_src, sh_keys, WALL + "; interval = worker start to its end "
                        "event", note=sh_note))
    E.append(make_entry("compute.frozen.shared.resident_hours",
                        hours(sum((s["end"] - s["start"]).total_seconds() for s in shared)),
                        sh_term + ": summed worker-resident hours", sh_src, sh_keys, "sum over launches of worker "
                        "start to its end event; not GPU-hours (no allocation; the worker ran at most its duty cap "
                        "of the time)", note=sh_note))
    E.append(make_entry("compute.frozen.shared.capped_launches", caps.get(0.1, 0),
                        sh_term + ": launches capped at 10% of the GPU time", sh_src, sh_keys,
                        "launches whose worker_started duty is 0.1", note=sh_note))

    # stage totals and the total
    stage_jobs = {}
    for (st, _), jobs in P.items():
        stage_jobs.setdefault(st, []).extend(jobs)
    allint = []
    for st, jobs in stage_jobs.items():
        iv = [(j["start"], j["end"]) for j in jobs] + ([(s["start"], s["end"]) for s in shared] if st == "frozen"
                                                         else [])
        allint += iv
        term = "Compute, %s, all parts" % STAGE[st]
        extra = "; includes the shared-GPU worker intervals" if st == "frozen" else ""
        srcs = "compute.%s.*" % st
        E.append(make_entry("compute.%s.all.jobs" % st, len(jobs), term + ": Slurm jobs (array tasks counted)", srcs,
                            "sum of the parts", "number of Slurm jobs and array tasks over the parts" +
                            (" (shared-GPU launches not included)" if st == "frozen" else "")))
        E.append(make_entry("compute.%s.all.wall_hours" % st, hours(union_seconds(iv)), term + ": wall-clock hours",
                            srcs, "union over the parts' job intervals" + extra, WALL))
        gh = gpu_hours(jobs)
        E.append(make_entry("compute.%s.all.gpu_hours" % st, gh if gh else 0, term + ": GPU-hours", srcs,
                            "sum of the parts", GPUH + (" (shared-GPU launches not included)" if st == "frozen"
                                                        else "")))
    alljobs = [j for js in stage_jobs.values() for j in js]
    E.append(make_entry("compute.total.all.jobs", len(alljobs), "Compute, all four stages: Slurm jobs (array tasks "
                        "counted)", "compute.*.all.jobs", "sum over stages", "number of Slurm jobs and array tasks "
                        "over the four stages (shared-GPU launches not included)",
                        note="not covered: " + "; ".join(NOT_COVERED) + ". Not counted: " + "; ".join(
                            "%s (%s)" % (w, ", ".join(j) if j else "no Slurm id") for w, j, _ in EXCLUDED) + "."))
    E.append(make_entry("compute.total.all.wall_hours", hours(union_seconds(allint)), "Compute, all four stages: "
                        "wall-clock hours", "compute.*.all.wall_hours", "union over every counted interval", WALL))
    E.append(make_entry("compute.total.all.gpu_hours", gpu_hours(alljobs), "Compute, all four stages: GPU-hours",
                        "compute.*.all.gpu_hours", "sum over stages", GPUH + " (shared-GPU launches not included)",
                        note="Slurm cross-check disagreements beyond %d s elapsed or %d s start: %s" % (
                            ELAPSED_TOL_S, START_TOL_S, "; ".join(disagreements) if disagreements else "none")))
    gsrc = "GPU job logs (GPU listing lines); run records (gpu); %s" % vc.rel(LORA_GATE_REPORT)
    E.append(make_entry("compute.gpu.model", model, "Compute, GPU model of every GPU job", gsrc,
                        "nvidia-smi listing lines; runinfo launches[].gpu; gate_report gpu",
                        "the one model recorded by every GPU job log and run record (asserted)"))
    E.append(make_entry("compute.gpu.per_job", 1, "Compute, GPUs per GPU job", gsrc, "GPU listing lines; Slurm "
                        "AllocTRES gres/gpu", "GPUs listed by each GPU job log (all equal; equal to the allocation)"))

    # checksums
    def art(id_, value, term, path, keys, recipe):
        E.append(make_entry(id_, value, term, vc.rel(path), keys, recipe))
    art("artifact.bench_items.sha256", sha["items"], "500-clip benchmark release, item file: SHA-256",
        os.path.join(RELEASE, "items.jsonl"), "file bytes; metadata.json files[items.jsonl].sha256",
        "SHA-256 of the file; equals the hash in the release metadata (asserted)")
    art("artifact.bench_clips.sha256", sha["clips"], "500-clip benchmark release, clip list: SHA-256",
        os.path.join(RELEASE, "clips.jsonl"), "file bytes; metadata.json files[clips.jsonl].sha256",
        "SHA-256 of the file; equals the hash in the release metadata (asserted)")
    art("artifact.bench_metadata.sha256", sha["meta"], "500-clip benchmark release, metadata file: SHA-256",
        meta_path, "file bytes", "SHA-256 of the file")
    art("artifact.kllora_adapter.sha256", sha["ckpt"], "KL-LoRA selected adapter checkpoint (row 17,500): SHA-256",
        CKPT, "file bytes; MANIFEST_EXP2_RESULTS.sha256 line of this file",
        "SHA-256 of the file; equals the results manifest (asserted); the row equals VN config.lora.selected_row")
    for key, name, run, _ in FROZEN_FITS:
        h, p = fit_sha[key]
        art("artifact.frozen_fit_%s.sha256" % key, h, "Frozen heads, stored full-train fit file, %s: SHA-256" % name,
            p, "file bytes (types.<structure>.fit holds the fitted 1-Temp, per-view temperatures, View-Head and "
            "State-Head parameters)", "SHA-256 of the file; the State-Head's 64-dimension projection is not stored in "
            "it (no stored file under the frozen-head folder holds it)")
    art("artifact.frozen_bundle.sha256", sha["bundle"], "Frozen-head parameter bundle of the 500-clip benchmark "
        "evaluation (arrays): SHA-256", BUNDLE_NPZ, "file bytes; gate log 'frozen_params.npz (sha256 <12 hex>...'",
        "SHA-256 of the file; its prefix equals the one the parameter-check log prints (asserted)")
    art("artifact.frozen_bundle_meta.sha256", sha["bundle_meta"], "Frozen-head parameter bundle of the 500-clip "
        "benchmark evaluation (description): SHA-256", BUNDLE_JSON, "file bytes", "SHA-256 of the file")

    for w in pc.write_all(NUMBERS, E):
        pc.log("wrote %s" % vc.rel(w))
    pc.log("compute_numbers: %d entries; GPU-hours %.3f; disagreements %d" % (len(E), gpu_hours(alljobs),
                                                                          len(disagreements)))


if __name__ == "__main__":
    pc.run_main(main)
