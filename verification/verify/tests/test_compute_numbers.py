"""Tests of the compute-budget parser (compute_numbers.py, supplement S5).

Why these matter: the compute table states how long each stage ran and how many GPU-hours it used. A wrong elapsed
parse (days dropped, AM/PM misread, a job that crosses midnight read as negative or as 24 h too short), an array task
counted once for the whole array, or GPU-hours that ignore the GPU count would print a budget that is off by hours and
that no reader can catch. Wall-clock and GPU-hours are different quantities by definition (parallel shards overlap in
wall-clock time but each holds its own GPU), so the tests pin both.
"""
import datetime as dt
import os
import sys

import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import compute_numbers as cn  # noqa: E402
import vn_common as vc  # noqa: E402

CST = cn.CST


def t(y, mo, d, h, mi, s):
    return dt.datetime(y, mo, d, h, mi, s, tzinfo=CST)


def job(jid, start, end, gpus):
    return {"job": jid, "start": start, "end": end, "gpus": gpus}


# ------------------------------------------------------------------------------------------------ elapsed and times

def test_slurm_elapsed_keeps_days_and_rejects_garbage():
    assert cn.parse_elapsed("07:15:24") == 7 * 3600 + 15 * 60 + 24
    assert cn.parse_elapsed("00:00:17") == 17
    assert cn.parse_elapsed("1-02:00:05") == 86400 + 2 * 3600 + 5     # a job over one day must not lose the day
    with pytest.raises(ValueError):
        cn.parse_elapsed("7:15")
    with pytest.raises(ValueError):
        cn.parse_elapsed("Unknown")


def test_date_header_reads_am_pm_and_double_space_day():
    # The job scripts print `date` (12-hour clock, a day < 10 padded with a space); 12 AM is midnight, 12 PM noon.
    assert cn.parse_date_header("host g001 job 66302 date Fri Dec  4 01:11:28 AM CST 2026") == t(2026, 12, 4, 1, 11, 28)
    assert cn.parse_date_header("date Mon Nov 30 06:24:08 PM CST 2026") == t(2026, 11, 30, 18, 24, 8)
    assert cn.parse_date_header("date Sat Nov 28 12:05:00 AM CST 2026") == t(2026, 11, 28, 0, 5, 0)
    assert cn.parse_date_header("date Sat Nov 28 12:05:00 PM CST 2026") == t(2026, 11, 28, 12, 5, 0)
    assert cn.parse_date_header("no date here") is None


def test_time_of_day_end_rolls_over_midnight():
    # The KL-LoRA evaluation shard started 23:50:47 and logged its end as 03:41:22 (time of day only): the end is on
    # the next day, 3 h 50 min 35 s later, never 20 h earlier.
    start = t(2026, 11, 30, 23, 50, 47)
    end = cn.tod_after(start, "03:41:22")
    assert end == t(2026, 12, 1, 3, 41, 22)
    assert (end - start).total_seconds() == 3 * 3600 + 50 * 60 + 35
    assert cn.tod_after(t(2026, 11, 30, 18, 27, 45), "23:46:10") == t(2026, 11, 30, 23, 46, 10)


def test_iso_stamps_with_and_without_offset_are_the_same_instant():
    # Run logs write 2026-12-03T13:19:35-0600; Slurm writes local time without an offset (the cluster runs on CST).
    assert cn.parse_iso("2026-12-03T13:19:35-0600") == cn.parse_iso("2026-12-03T13:19:35")
    assert cn.parse_iso("2026-12-03T16:42:50-0600") - cn.parse_iso("2026-12-03T13:19:35-0600") == \
        dt.timedelta(seconds=12195)


# ------------------------------------------------------------------------------------------------ GPU-hours, wall-clock

def test_every_array_task_counts_and_gpu_hours_are_elapsed_times_gpus():
    # Two array tasks of one array (65577_0, 65577_1) each held a GPU: both count, as two jobs.
    tasks = [job("65577_0", t(2026, 11, 30, 23, 50, 47), t(2026, 12, 1, 3, 41, 22), 1),
             job("65577_1", t(2026, 11, 30, 23, 50, 47), t(2026, 12, 1, 3, 57, 26), 1)]
    assert cn.gpu_hours(tasks) == pytest.approx((13835 + 14799) / 3600.0)
    # a job with two GPUs counts twice its elapsed time; a CPU job counts nothing
    two = [job("1", t(2026, 1, 1, 0, 0, 0), t(2026, 1, 1, 1, 30, 0), 2),
           job("2", t(2026, 1, 1, 0, 0, 0), t(2026, 1, 1, 5, 0, 0), 0)]
    assert cn.gpu_hours(two) == pytest.approx(3.0)


def test_wall_clock_is_the_union_of_intervals_not_the_sum():
    # Eight readout shards ran in parallel for about 35-45 min: the stage's wall-clock is under an hour while its
    # GPU-hours are about five. Gaps between sequential jobs are not wall-clock time of the stage.
    s = t(2026, 12, 4, 1, 19, 51)
    shards = [job(str(i), s, s + dt.timedelta(minutes=35 + i), 1) for i in range(8)]
    assert cn.union_seconds([(j["start"], j["end"]) for j in shards]) == 42 * 60
    assert cn.gpu_hours(shards) == pytest.approx(sum(35 + i for i in range(8)) / 60.0)
    gap = [(t(2026, 1, 1, 0, 0, 0), t(2026, 1, 1, 1, 0, 0)), (t(2026, 1, 1, 2, 0, 0), t(2026, 1, 1, 2, 30, 0)),
           (t(2026, 1, 1, 0, 30, 0), t(2026, 1, 1, 0, 45, 0))]
    assert cn.union_seconds(gap) == 90 * 60
    assert cn.union_seconds([]) == 0


def test_an_interval_that_ends_before_it_starts_is_refused():
    with pytest.raises(cn.pc.AnchorError):
        cn.union_seconds([(t(2026, 1, 1, 2, 0, 0), t(2026, 1, 1, 1, 0, 0))])


# ------------------------------------------------------------------------------------------------ Slurm snapshot

SNAP = """# sacct snapshot written by paper/verify/compute_numbers.py
# command: sacct -X -P -j 65577,66297 --format=JobID,JobName,Elapsed,Start,End,State,AllocTRES
JobID|JobName|Elapsed|Start|End|State|AllocTRES
65577_0|e2eval|03:50:37|2026-11-30T23:50:46|2026-12-01T03:41:23|COMPLETED|billing=8,cpu=8,gres/gpu=1,mem=64G,node=1
65577_1|e2eval|04:06:41|2026-11-30T23:50:46|2026-12-01T03:57:27|COMPLETED|billing=8,cpu=8,gres/gpu=1,mem=64G,node=1
66258|ext500|00:20:46|2026-12-03T12:35:09|2026-12-03T12:55:55|CANCELLED by 1|billing=48,cpu=48,mem=20000M,node=1
"""


def test_sacct_snapshot_parses_array_tasks_gpus_and_states():
    rec = cn.parse_sacct(SNAP)
    assert set(rec) == {"65577_0", "65577_1", "66258"}
    assert rec["65577_1"]["elapsed_s"] == 4 * 3600 + 6 * 60 + 41 and rec["65577_1"]["gpus"] == 1
    assert rec["66258"]["gpus"] == 0 and rec["66258"]["state"].startswith("CANCELLED")
    assert rec["65577_0"]["start"] == t(2026, 11, 30, 23, 50, 46)
    assert cn.tres_gpus("billing=8,cpu=8,gres/gpu=2,mem=64G,node=1") == 2


# ------------------------------------------------------------------------------------------------ log readers

def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def test_selection_log_uses_the_done_line_or_the_cancellation_stamp(tmp_path):
    # A cancelled attempt has no done line; its end is the scheduler's cancellation stamp in the same log. The job id
    # comes from the scheduler line, and no other text of the log is kept (the logs name source videos).
    done = write(tmp_path, "run_a.log", "srun: job 66264 queued and waiting for resources\n"
                 "2026-12-03T13:05:19-0600 === ext500 run: start (workers 48) ===\n"
                 "2026-12-03T13:19:35-0600 greedy done\n"
                 "2026-12-03T16:47:20-0600 === ext500 run: done in 13321.5 s ===\n")
    r = cn.selection_run(done)
    assert r["job"] == "66264" and r["state"] == "completed" and r["gpus"] == 0
    assert (r["end"] - r["start"]).total_seconds() == 13321
    cancelled = write(tmp_path, "run_b.log", "srun: job 66258 queued and waiting for resources\n"
                      "2026-12-03T12:35:11-0600 === ext500 run: start (workers 48) ===\n"
                      "slurmstepd: error: *** STEP 66258.0 ON nodeX CANCELLED AT 2026-12-03T12:55:55 ***\n")
    r = cn.selection_run(cancelled)
    assert r["state"] == "cancelled" and r["end"] == t(2026, 12, 3, 12, 55, 55)
    assert set(r) <= {"job", "start", "end", "gpus", "gpu_model", "state", "how", "log"}


def test_header_log_counts_gpu_listing_lines_and_takes_the_id_from_the_file_name(tmp_path):
    # The array-task log of 65577_0 prints another job number in its header; the file name is the reliable id.
    p = write(tmp_path, "e2eval_65577_0.out",
              "host g001 job 65681 array task 0 date Mon Nov 30 11:50:47 PM CST 2026\n"
              "0, NVIDIA H100 PCIe, 0 %, 1 MiB\n"
              "03:41:22 typed_shard0of2: done; {\"wall_s\": 13825.3}\n")
    r = cn.header_job(p, end_rule="done")
    assert r["job"] == "65577_0" and r["gpus"] == 1 and r["gpu_model"] == "NVIDIA H100 PCIe"
    assert r["end"] == t(2026, 12, 1, 3, 41, 22)


def test_ids_and_paper_terms_of_entries_carry_no_banned_or_path_strings():
    # The merger refuses banned strings; the table must also never show a folder, job or node name.
    e = cn.make_entry("compute.bench.readout.gpu_hours", 5.27, "500-clip benchmark evaluation, readout, GPU-hours",
                      "film15_eval/logs/f15a0_66303.out", "header date; done line", "sum of elapsed x GPUs")
    assert not vc.banned_in(e["id"], case_sensitive=False) and not vc.banned_in(e["paper_term"], case_sensitive=False)
    with pytest.raises(ValueError):
        cn.make_entry("compute.bench.readout.gpu_hours", 1.0, "film15 readout", "s", "k", "r")
