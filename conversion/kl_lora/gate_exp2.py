"""The first GPU job of Experiment 2 (about 30 minutes): checks G1-G4, writes logs/gate_report.json, and exits 0 only
if every check passes (EXPECTATIONS_EXP2_20261130.md §1: any failure -> no training starts).

  <tarsier python> gate_exp2.py [--report logs/gate_report.json]          (ops/gate.sbatch)

G1  At initialisation, through the trainer's path (model_exp2.Exp2Model.row -> build_inputs -> forward_positions), the
    LoRA-on answer-position logits (full vocabulary) and KL text-position logits are bitwise equal (torch.equal) to the
    unwrapped Tarsier2's, on 20 rows (7 Noul, 7 Choice, 6 Score: 3 LSVQ + 3 NExT-QA counts; E2-train items chosen by
    sha256("exp2|gate1|<item_id>"); views cycling through the frame views, the last row of each type at none); also
    with LoRA switched off. The unwrapped pass runs before the adapter exists; all three reuse each row's inputs.
    Informational (not a pass condition): on 2 of the rows, the trainer path's answer logits against TypedReadout's own
    model call and its text-position logits against the standard forward's full logits (SPEC_EXP2 §2 on the GPU).
G2  LoRA off, the readout (readout_typed.candidate_readout) reproduces Experiment 1's stored cand_logp
    (vcdm_typed/runs/mass_{ch,nu,sc}_20261129) within whole bf16 steps: max |delta| <= 0.375 over 60 stored val rows,
    20 per type, of E2-holdout items (Choice/Noul: the Experiment 1 val items on E2-holdout videos; Score: the LSVQ val
    and NExT-QA val count items of E2-holdout), rows chosen by sha256("exp2|gate2|<key>"). Both paths are checked: the
    trainer's (shared vision features, positions-only logits) and the evaluation's (TypedReadout.forward_typed).
    Reported: max |delta| and the share of rows whose cand_logp are exactly equal, per path and per type.
G3  120 training micro-steps with the trainer's code (TarsierBackend.train_row, Trainer.optimizer_step: accumulation 8,
    AdamW, clip, schedule) at the training mixture (train_exp2.Sampler rows), 10 of them forced to the longest rows
    (the 10 LSVQ train items with the largest frames, at full_d; every 12th micro-step); then 60 evaluation rows (20
    per type, from data/role_final_exp2.jsonl by sha256("exp2|gate3|<key>")) through TypedReadout.forward_typed with
    the adapter on; then 2 greedy captions (LoRA off) and their NLL. Measured: s/row per type for training (mixture
    rows after the first 8, the warm-up) and for evaluation, the optimizer step, the caption generation and NLL, a
    checkpoint save, and the peak GPU memory (max allocated, max reserved). Checkpoint round trip: answer logits of 3
    rows, Trainer.save_checkpoint, the adapter overwritten with noise, Trainer.load_checkpoint, the same logits again
    (torch.equal). The gate's checkpoint is deleted afterwards.
G4  Projected GPU-hours:
      training job = 21,000 x mean over the three types of the training s/row (types are sampled 1/3 each)
                     + 21,000 / 8 optimizer steps x the step time
                     + 10 validations x (sum over types of panel rows x evaluation s/row + 100 caption NLLs)
                     + 100 caption generations + 10 checkpoint saves + one model load
      final eval   = sum over types of the SPEC_EXP2 §5 rows (data/role_final_exp2.jsonl) x evaluation s/row
                     + 2 model loads (2 shards)
    PASS only if training job <= 8.5 h, training job + final eval <= 18.0 GPU-h, peak reserved <= 70 GiB, and G1, G2
    and the round trip pass.
"""
import argparse
import collections
import hashlib
import json
import math
import os
import shutil
import socket
import sys
import time
import traceback

sys.dont_write_bytecode = True          # never write bytecode into ../vcdm_typed, ../vlm2vcdm or the Tarsier code
import numpy as np  # noqa: E402

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PKG_DIR)
import train_exp2 as tr  # noqa: E402  (puts vcdm_typed on sys.path)
import readout_typed  # noqa: E402
import views_grid  # noqa: E402

# Thresholds: EXPECTATIONS_EXP2_20261130.md §1 (frozen with its sha256 before this job is submitted)
G2_MAX_ABS_DELTA = 0.375              # whole bf16 steps
TRAIN_JOB_MAX_H = 8.5                 # projected training job (its Slurm limit is 10 h)
TOTAL_AFTER_GATE_MAX_GPU_H = 18.0     # projected training job + final evaluation (user cap 24, gate included)
PEAK_RESERVED_MAX_GIB = 70.0          # of the 80 GiB of an H100

N_G1 = {"noul": 7, "choice": 7, "score_lsvq": 3, "score_nextqa": 3}
N_G2_PER_TYPE = 20
N_G3_TRAIN = 120
N_G3_FORCED = 10
FORCED_EVERY = 12
N_G3_WARMUP = 8
N_G3_EVAL_PER_TYPE = 20
N_CAPTION_TIMING = 2
N_ROUNDTRIP_ROWS = 3
N_VALIDATIONS = len(tr.validation_rows())
N_CAPTIONS = 100
N_EVAL_SHARDS = 2
REPORT = os.path.join(PKG_DIR, "logs", "gate_report.json")
EXP1_RUNS = [os.path.join(tr.SEMESTER_DIR, "vcdm_typed", "runs", r)
             for r in ("mass_ch_20261129", "mass_nu_20261129", "mass_sc_20261129")]
ROLE_STEP3 = os.path.join(tr.DATA_DIR, "role_step3_exp2.jsonl")
ROLE_FINAL = os.path.join(tr.DATA_DIR, "role_final_exp2.jsonl")
FRAME_VIEWS = [v for v in tr.VIEW_NAMES if v != "none"]


def h64(text):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


# ---------------------------------------------------------------- row choices (pure, CPU)

def g1_rows(pools):
    """[(item, view)] of G1: per group the lowest-hash E2-train items; row k gets frame view (4k mod 9), so the 20
    rows cover all nine frame views; then the last row of each type is set to none."""
    groups = [("noul", pools["noul"]), ("choice", pools["choice"]), ("score_lsvq", pools["lsvq"]),
              ("score_nextqa", pools["nextqa"])]
    out = []
    for name, lines in groups:
        best = sorted(lines, key=lambda x: (h64("exp2|gate1|%s" % x["item_id"]), x["item_id"]))[:N_G1[name]]
        for x in best:
            out.append((x["item"], FRAME_VIEWS[(4 * len(out)) % len(FRAME_VIEWS)]))   # 4 is prime to 9: all views
    for typ in ("noul", "choice", "score"):
        last = max(i for i, (it, _) in enumerate(out) if it["type"] == typ)
        out[last] = (out[last][0], "none")
    return out


def g2_keys(step3_lines):
    """20 keys "<item_id>|<view>" per type among the stored grid rows of the E2-holdout step-3 items."""
    out = {}
    for typ in tr.TYPES:
        keys = ["%s|%s" % (x["item_id"], v) for x in step3_lines if x["type"] == typ for v in x["views"]]
        out[typ] = sorted(keys, key=lambda k: (h64("exp2|gate2|%s" % k), k))[:N_G2_PER_TYPE]
    return out


def g3_eval_keys(final_lines):
    out = {}
    for typ in tr.TYPES:
        keys = ["%s|%s" % (x["item_id"], v) for x in final_lines if x["type"] == typ for v in x["views"]]
        out[typ] = sorted(keys, key=lambda k: (h64("exp2|gate3|%s" % k), k))[:N_G3_EVAL_PER_TYPE]
    return out


def frame_area(npy):
    with open(os.path.splitext(npy)[0] + ".json") as f:
        m = json.load(f)
    return int(m["height"]) * int(m["width"])


def forced_lines(pools, n=N_G3_FORCED):
    """The n LSVQ training items with the largest frames (the most visual tokens at full_d)."""
    return sorted(pools["lsvq"], key=lambda x: (-frame_area(x["item"]["frames_path"]), x["item_id"]))[:n]


def g3_samples(pools, sampler, forced):
    """120 micro-steps: training rows 0..109 of the sampler, with a forced longest row at every 12th place."""
    out, row, k = [], 0, 0
    for i in range(N_G3_TRAIN):
        if (i + 1) % FORCED_EVERY == 0 and k < len(forced):
            x = forced[k]
            k += 1
            out.append({"row": None, "type": "score", "pool": "lsvq", "item_id": x["item_id"], "item": x["item"],
                        "view": "full_d", "positions": tr.VIEW_POS["full_d"], "weight": 1.0, "perm": None,
                        "forced": True})
        else:
            s = sampler.sample(row)
            s["forced"] = False
            out.append(s)
            row += 1
    return out


def stored_rows(keys, runs=EXP1_RUNS):
    """{key: stored Experiment 1 line} for the given keys."""
    want, found = set(keys), {}
    for run in runs:
        for name in sorted(os.listdir(run)):
            if not name.endswith(".jsonl"):
                continue
            with open(os.path.join(run, name)) as f:
                for line in f:
                    k = line[9:line.index('"', 9)] if line.startswith('{"key": "') else None
                    if k in want:
                        found[k] = json.loads(line)
    missing = want - set(found)
    if missing:
        raise RuntimeError("%d Experiment 1 rows not found, e.g. %s" % (len(missing), sorted(missing)[:3]))
    return found


# ---------------------------------------------------------------- the projection (pure, CPU)

def project(m, counts):
    """Projected hours from the measurements m and the row counts (see the module docstring)."""
    s_train = m["train_s_per_row"]
    s_eval = m["eval_s_per_row"]
    train_rows_h = counts["train_rows"] * float(np.mean([s_train[t] for t in tr.TYPES])) / 3600.0
    steps_h = counts["train_rows"] / float(counts["accum"]) * m["opt_step_s"] / 3600.0
    val_each_s = sum(counts["panel_rows"][t] * s_eval[t] for t in tr.TYPES) + counts["captions"] * m["caption_nll_s"]
    val_h = counts["validations"] * val_each_s / 3600.0
    caption_h = counts["captions"] * m["caption_generate_s"] / 3600.0
    ckpt_h = counts["validations"] * m["checkpoint_save_s"] / 3600.0
    load_h = m["load_s"] / 3600.0
    train_job_h = train_rows_h + steps_h + val_h + caption_h + ckpt_h + load_h
    eval_h = sum(counts["final_rows"][t] * s_eval[t] for t in tr.TYPES) / 3600.0 + counts["eval_shards"] * load_h
    return {"train_rows_h": train_rows_h, "optimizer_steps_h": steps_h, "validations_h": val_h,
            "one_validation_s": val_each_s, "caption_generation_h": caption_h, "checkpoints_h": ckpt_h,
            "load_h": load_h, "train_job_h": train_job_h, "final_eval_gpu_h": eval_h,
            "total_after_gate_gpu_h": train_job_h + eval_h}


def verdict(checks, proj, peak_reserved_gib):
    parts = {"G1_bitwise_identity_at_init": bool(checks.get("G1", {}).get("pass")),
             "G2_lora_off_reproduces_exp1": bool(checks.get("G2", {}).get("pass")),
             "checkpoint_round_trip": bool(checks.get("G3", {}).get("round_trip_equal")),
             "peak_reserved_le_%g_GiB" % PEAK_RESERVED_MAX_GIB: (peak_reserved_gib is not None
                                                                 and peak_reserved_gib <= PEAK_RESERVED_MAX_GIB),
             "train_job_le_%g_h" % TRAIN_JOB_MAX_H: proj is not None and proj["train_job_h"] <= TRAIN_JOB_MAX_H,
             "total_after_gate_le_%g_gpu_h" % TOTAL_AFTER_GATE_MAX_GPU_H: (
                 proj is not None and proj["total_after_gate_gpu_h"] <= TOTAL_AFTER_GATE_MAX_GPU_H)}
    return parts, all(parts.values())


def counts_from_roles():
    panel = collections.Counter(x["type"] for x in tr.read_jsonl(tr.ROLE_PANEL) for _ in x["views"])
    final = collections.Counter(x["type"] for x in tr.read_jsonl(ROLE_FINAL) for _ in x["views"])
    return {"train_rows": tr.R_TOTAL, "accum": tr.ACCUM, "validations": N_VALIDATIONS, "captions": N_CAPTIONS,
            "eval_shards": N_EVAL_SHARDS, "panel_rows": dict(panel), "final_rows": dict(final)}


# ---------------------------------------------------------------- GPU checks

def check_g1(em, rows, frames_of):
    torch, lora, me = em.torch, tr_lora(), tr_me()
    prepared = []
    for item, view in rows:
        pos = tr.VIEW_POS[view]
        prepared.append((item, view, em.row(item, frames_of(item) if pos else None, pos)))
    with torch.no_grad():
        base = [tuple(t.cpu() for t in me.forward_positions(em.model, r["inputs"], r["text_pos"]))
                for _, _, r in prepared]
    info = {}
    for i in (0, len(prepared) - 1):                   # SPEC_EXP2 §2 on the GPU, informational
        _, _, r = prepared[i]
        vis = r["vis"]
        batch = {"input_ids": r["ids"], "attention_mask": torch.ones_like(r["ids"]), "pixel_values": vis["pixel_values"],
                 "image_grid_thw": vis["image_grid_thw"], "num_images": torch.tensor([vis["num_images"]]).to(r["ids"].device)}
        with torch.no_grad():
            hooked = em.model(**batch, use_cache=False).logits[0, -1].cpu()
            head = em.model.language_model.lm_head
            saved = dict(head._forward_pre_hooks)
            head._forward_pre_hooks.clear()
            try:
                full = em.model(**batch, use_cache=False).logits[0]
                full_txt = full[r["text_pos"]].cpu()
                del full
            finally:
                head._forward_pre_hooks.update(saved)
        info["row%d" % i] = {"answer_equal_to_typedreadout_call": bool(torch.equal(base[i][0], hooked)),
                             "text_equal_to_full_forward": bool(torch.equal(base[i][1], full_txt)),
                             "text_max_abs_delta": float((base[i][1].float() - full_txt.float()).abs().max())}
    mods = em.wrap()
    out = []
    for (item, view, r), (a0, t0) in zip(prepared, base):
        with torch.no_grad():
            a1, t1 = (t.cpu() for t in me.forward_positions(em.model, r["inputs"], r["text_pos"]))
            with lora.disabled(em.layers):
                a2, t2 = (t.cpu() for t in me.forward_positions(em.model, r["inputs"], r["text_pos"]))
        out.append({"item_id": item["item_id"], "type": item["type"], "view": view, "seq_len": r["seq_len"],
                    "on_answer": bool(torch.equal(a1, a0)), "on_text": bool(torch.equal(t1, t0)),
                    "off_answer": bool(torch.equal(a2, a0)), "off_text": bool(torch.equal(t2, t0))})
    ok = all(all(v for k, v in o.items() if k.startswith(("on_", "off_"))) for o in out)
    return {"pass": ok, "rows": out, "lora_modules": len(mods), "shortcut_check_informational": info,
            "views": sorted({v for _, v in rows}), "types": dict(collections.Counter(it["type"] for it, _ in rows))}


def tr_lora():
    import lora
    return lora


def tr_me():
    import model_exp2
    return model_exp2


def check_g2(em, step3_lines, frames_of):
    torch, lora = em.torch, tr_lora()
    keys = g2_keys(step3_lines)
    stored = stored_rows([k for ks in keys.values() for k in ks])
    by_id = {x["item_id"]: x["item"] for x in step3_lines}
    res = {"trainer_path": [], "eval_path": []}
    for typ in tr.TYPES:
        for k in keys[typ]:
            iid, view = k.split("|")
            item, pos, want = by_id[iid], tr.VIEW_POS[view], np.asarray(stored[k]["cand_logp"])
            arr = frames_of(item) if pos else None
            with lora.disabled(em.layers):
                r = em.row(item, arr, pos)
                got_t = np.asarray(em.readout(r, typ)["cand_logp"])
                prompt, spans = readout_typed.build_prompt(item)
                vis = r["vis"] if pos else None
                logits, _, _, _ = em.scorer.forward_typed(prompt, vis, spans,
                                                          prefill=readout_typed.assistant_prefill(item))
                got_e = np.asarray(readout_typed.candidate_readout(
                    logits, em.scorer.candidate_ids(typ, item["candidates"]), typ == "noul")["cand_logp"])
            for path, got in (("trainer_path", got_t), ("eval_path", got_e)):
                res[path].append({"key": k, "type": typ, "max_abs_delta": float(np.max(np.abs(got - want))),
                                  "exactly_equal": bool(np.array_equal(got, want))})
    summ = {}
    for path, rows in res.items():
        summ[path] = {"max_abs_delta": max(r["max_abs_delta"] for r in rows),
                      "share_exactly_equal": float(np.mean([r["exactly_equal"] for r in rows])),
                      "per_type": {t: {"max_abs_delta": max(r["max_abs_delta"] for r in rows if r["type"] == t),
                                       "share_exactly_equal": float(np.mean([r["exactly_equal"] for r in rows
                                                                             if r["type"] == t]))}
                                   for t in tr.TYPES}}
    ok = all(s["max_abs_delta"] <= G2_MAX_ABS_DELTA for s in summ.values())
    return {"pass": ok, "threshold": G2_MAX_ABS_DELTA, "summary": summ, "rows": res, "n_rows": len(res["trainer_path"])}


def check_g3(em, pools, final_lines, caption_videos, run_name):
    torch, lora = em.torch, tr_lora()
    backend = tr.TarsierBackend(em)
    sampler = tr.Sampler(pools)
    forced = forced_lines(pools)
    samples = g3_samples(pools, sampler, forced)
    trainer = tr.Trainer(backend, sampler, [], caption_videos, run_name, runs_dir=tr.RUNS_DIR, ckpt_dir=tr.CKPT_DIR,
                         log=lambda m: None)
    os.makedirs(trainer.run_dir, exist_ok=True)
    os.makedirs(trainer.ckpt_dir, exist_ok=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    train_rows, step_s = [], []
    real_step = trainer.optimizer_step

    def timed_step():
        t0 = time.perf_counter()
        norm = real_step()
        torch.cuda.synchronize()
        step_s.append(time.perf_counter() - t0)
        return norm

    trainer.optimizer_step = timed_step                 # the trainer's own step, timed
    for i, s in enumerate(samples):
        out, stop, detail = trainer.train_one(s)        # the training loop's row: seed, train_row, bookkeeping, step
        train_rows.append({"i": i, "type": s["type"], "view": s["view"], "forced": s["forced"], "item_id": s["item_id"],
                           "seconds": out["seconds"], "seq_len": out["seq_len"], "finite": out["finite"],
                           "total": out["total"], "grad_norm": out.get("grad_norm")})
        if stop:
            raise RuntimeError("training row %d stopped the run: %s (%s)" % (i, stop, detail))
    trainer.optimizer_step = real_step
    peak_train = (torch.cuda.max_memory_allocated() / 2.0 ** 30, torch.cuda.max_memory_reserved() / 2.0 ** 30)
    mix = [r for r in train_rows if not r["forced"] and r["i"] >= N_G3_WARMUP]
    s_train = {t: float(np.mean([r["seconds"] for r in mix if r["type"] == t])) for t in tr.TYPES}
    forced_s = [r["seconds"] for r in train_rows if r["forced"]]
    # evaluation rows (TypedReadout.forward_typed, adapter on)
    keys = g3_eval_keys(final_lines)
    by_id = {x["item_id"]: x["item"] for x in final_lines}
    eval_rows = []
    lora.set_dropout(em.layers, False)
    for typ in tr.TYPES:
        for k in keys[typ]:
            iid, view = k.split("|")
            item = by_id[iid]
            plan = {v["view"]: v for v in views_grid.item_views(item)}[view]
            t0 = time.perf_counter()
            pos = plan["positions"]
            vis = em.scorer.vision(backend.frames(item["frames_path"])[list(pos)]) if pos else None
            prompt, _ = readout_typed.build_prompt(item)
            logits, h, _, info = em.scorer.forward_typed(prompt, vis, None, prefill=readout_typed.assistant_prefill(item))
            readout_typed.candidate_readout(logits, em.scorer.candidate_ids(typ, item["candidates"]), typ == "noul")
            eval_rows.append({"key": k, "type": typ, "seconds": time.perf_counter() - t0, "seq_len": info["seq_len"]})
    s_eval = {t: float(np.mean([r["seconds"] for r in eval_rows if r["type"] == t])) for t in tr.TYPES}
    # captions
    vids = caption_videos[:N_CAPTION_TIMING]
    t0 = time.perf_counter()
    caps = backend.make_captions(vids)
    gen_s = (time.perf_counter() - t0) / len(vids)
    t0 = time.perf_counter()
    nll = backend.caption_nll(vids, caps)
    nll_s = (time.perf_counter() - t0) / len(vids)
    # checkpoint round trip
    rt_rows = [s for s in samples if not s["forced"]][:N_ROUNDTRIP_ROWS]

    def answers():
        out = []
        for s in rt_rows:
            pos = s["positions"]
            r = em.row(s["item"], backend.frames(s["item"]["frames_path"]) if pos else None, pos)
            out.append(em.answer_logits(r).cpu())
        return out

    before = answers()
    t0 = time.perf_counter()
    path = trainer.save_checkpoint(None)
    save_s = time.perf_counter() - t0
    size = os.path.getsize(path)
    with torch.no_grad():
        g = torch.Generator(device="cpu").manual_seed(1)
        for p in lora.lora_parameters(em.layers):
            p.copy_(torch.randn(p.shape, generator=g).to(p.device, p.dtype) * 0.01)
    noisy = answers()
    trainer.load_checkpoint()
    after = answers()
    rt_equal = all(torch.equal(a, b) for a, b in zip(before, after))
    rt_changed = any(not torch.equal(a, b) for a, b in zip(before, noisy))
    shutil.rmtree(trainer.ckpt_dir, ignore_errors=True)
    peak_all = (torch.cuda.max_memory_allocated() / 2.0 ** 30, torch.cuda.max_memory_reserved() / 2.0 ** 30)
    return {"train_rows": train_rows, "train_s_per_row": s_train, "train_s_per_row_all_rows": {
                t: float(np.mean([r["seconds"] for r in train_rows if r["type"] == t])) for t in tr.TYPES},
            "forced_rows_s": forced_s, "forced_rows_seq_len": [r["seq_len"] for r in train_rows if r["forced"]],
            "forced_items": [x["item_id"] for x in forced], "all_losses_finite": all(r["finite"] for r in train_rows),
            "opt_step_s": float(np.mean(step_s)), "n_optimizer_steps": len(step_s),
            "eval_rows": eval_rows, "eval_s_per_row": s_eval,
            "caption_generate_s": gen_s, "caption_nll_s": nll_s, "caption_tokens": [len(c) for c in caps],
            "caption_nll": nll, "checkpoint_save_s": save_s, "checkpoint_bytes": size,
            "round_trip_equal": rt_equal, "round_trip_noise_changed_logits": rt_changed,
            "peak_gib_train": {"allocated": peak_train[0], "reserved": peak_train[1]},
            "peak_gib": {"allocated": peak_all[0], "reserved": peak_all[1]}}


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", default=REPORT)
    args = ap.parse_args(argv)
    t_start = time.time()
    report = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": socket.gethostname(),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "thresholds": {"g2_max_abs_delta": G2_MAX_ABS_DELTA, "train_job_max_h": TRAIN_JOB_MAX_H,
                             "total_after_gate_max_gpu_h": TOTAL_AFTER_GATE_MAX_GPU_H,
                             "peak_reserved_max_gib": PEAK_RESERVED_MAX_GIB,
                             "source": "EXPECTATIONS_EXP2_20261130.md §1"},
              "spec_sha256": tr.file_sha256(tr.SPEC_PATH),
              "expectations_sha256": tr.file_sha256(tr.EXPECTATIONS) if os.path.exists(tr.EXPECTATIONS) else None,
              "checks": {}, "errors": {}}

    def save():
        report["wall_s"] = round(time.time() - t_start, 1)
        os.makedirs(os.path.dirname(args.report), exist_ok=True)
        tr.write_json(args.report, report)

    pools = tr.train_pools(tr.read_jsonl(tr.ROLE_TRAIN))
    step3 = tr.read_jsonl(ROLE_STEP3)
    final = tr.read_jsonl(ROLE_FINAL)
    with open(tr.ROLE_CAPTION) as f:
        caption_videos = json.load(f)["videos"]
    counts = counts_from_roles()
    report["counts"] = counts
    import torch
    import readout_typed as rt
    import model_exp2
    from vlm2vcdm import frames as m2frames
    t0 = time.perf_counter()
    scorer = rt.TypedReadout()
    em = model_exp2.Exp2Model(scorer, wrap=False)
    load_s = time.perf_counter() - t0
    report["load_s"] = load_s
    report["gpu"] = torch.cuda.get_device_name(0)
    report["run_info"] = {k: v for k, v in scorer.run_info().items() if k in ("torch", "transformers", "gpu", "host")}
    cache = {}

    def frames_of(item):
        fp = item["frames_path"]
        if fp not in cache:
            cache.clear()
            cache[fp] = m2frames.load_frames(fp)[0]
        return cache[fp]

    for name, fn in (("G1", lambda: check_g1(em, g1_rows(pools), frames_of)),
                     ("G2", lambda: check_g2(em, step3, frames_of)),
                     ("G3", lambda: check_g3(em, pools, final, caption_videos,
                                             "gate_%s" % (os.environ.get("SLURM_JOB_ID") or os.getpid())))):
        t0 = time.time()
        try:
            report["checks"][name] = fn()
        except Exception:
            report["errors"][name] = traceback.format_exc()
            report["checks"][name] = {"pass": False}
            if name == "G1" and not em.wrapped:
                em.wrap()
        report["checks"][name]["seconds"] = round(time.time() - t0, 1)
        save()
    g3 = report["checks"].get("G3", {})
    proj, peak = None, None
    if "train_s_per_row" in g3:
        meas = {"train_s_per_row": g3["train_s_per_row"], "eval_s_per_row": g3["eval_s_per_row"],
                "opt_step_s": g3["opt_step_s"], "caption_nll_s": g3["caption_nll_s"],
                "caption_generate_s": g3["caption_generate_s"], "checkpoint_save_s": g3["checkpoint_save_s"],
                "load_s": load_s}
        proj = project(meas, counts)
        peak = g3["peak_gib"]["reserved"]
        report["checks"]["G4"] = {"measured": meas, "projection": proj, "peak_reserved_gib": peak}
    parts, ok = verdict(report["checks"], proj, peak)
    report["pass_parts"] = parts
    report["pass"] = ok
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    save()
    print("GATE %s: %s" % ("PASS" if ok else "FAIL", json.dumps(parts)), flush=True)
    if proj:
        print("projected: training job %.2f h, final eval %.2f GPU-h, total after gate %.2f GPU-h; peak reserved "
              "%.1f GiB" % (proj["train_job_h"], proj["final_eval_gpu_h"], proj["total_after_gate_gpu_h"], peak),
              flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
