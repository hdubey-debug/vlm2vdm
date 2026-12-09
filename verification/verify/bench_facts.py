#!/usr/bin/env python3
"""Part C: the 500-clip benchmark's facts (§4.3, §4.4, Table 1) from the release, the annotation run and the caches.

  cd <project root>
  srun --partition=compute --exclude='compute[005-007]' -c 8 --mem=32G -t 90 \
       env PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B paper/verify/bench_facts.py > paper/verify/logs/<name>.log 2>&1

Sources (read only)
  benchmark/release/film15/data/{items.jsonl, clips.jsonl, metadata.json}   the release (sha256 checked against
                                                                             metadata.files first)
  benchmark/main/run_config.json{,.before_ext500,.v5b_1828}, records/*.json  the annotation run: model and effort
                                                                             (commit.py stamps cfg annotator_model /
                                                                             annotator_effort into every record and item)
  benchmark/brief/registry.json                                              brief sha256 -> version
  benchmark/main/progress.json, staging/<clip>.draft.json                    the zero-count schedule (ledger
                                                                             zero_required; draft score items' zero_item;
                                                                             draft sha256 = the record's draft_sha256)
  benchmark/frames/<clip>/frames.json                                        the frames the annotator saw
  film15_eval/frames/n16|n30/film15/<clip>.json, runs/run_a                  the frames each rung shows the model
  film15_eval/results/results.json                                           stored full_s coverage (late local items)
Every fact is status "config" (a design or configuration fact of the release), except Table 1's clips per
structure (bench.clips.<structure>, status "measured" as the coordinator asked, cross-checked against
film15_eval/results/preds_<type>.npz); the C5 MUST anchors of EXPECTATIONS_CPU_CHECKS_20261206.md on operator shares
and scope counts are asserted here.
"""
import collections
import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_common as bc  # noqa: E402

np, eb, fh = bc.np, bc.eb, bc.fh
sys.path.insert(0, os.path.join(bc.BENCH, "tools"))
import make_zero_schedule as mzs  # noqa: E402   benchmark/tools (read only): the zero-count hash rule
import views_bench as vb  # noqa: E402            film15_eval (read only): rung positions

SCRIPT = "bench_facts"
REL = os.path.join(bc.BENCH, "release", "film15", "data")
MAIN = os.path.join(bc.BENCH, "main")
CONFIG = "config"
ITEMS_SRC = "benchmark/release/film15/data/items.jsonl"
STATE = {}
STRUCT_OF = {"noul": "yesno", "choice": "choice", "score": "score"}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def jsonl(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def clips_by_structure(items):
    """{primitive: set of clip ids}: a clip counts once per structure it has at least one item of."""
    out = collections.defaultdict(set)
    for it in items:
        out[it["primitive"]].add(it["clip_id"])
    return out


def share_entry(col, i, k, n, term, recipe, section, src, note=""):
    return col.add(i, k / float(n), term, recipe, CONFIG, section, src, n=int(n), k=int(k), note=note)


def count_entry(col, i, value, term, recipe, section, src, note="", grid=False):
    return col.add(i, int(value), term, recipe, CONFIG, section, src, note=note, grid=grid)


# ---------------------------------------------------------------- Table 1: clips per structure

CLIPS_WANT = {"noul": 496, "choice": 458, "score": 443}   # the coordinator's counts (2026-12-07)


def table1_clips(col):
    """Distinct clip ids among each structure's released items; each set must equal the distinct video_id of the
    matching preds_<type>.npz (the rows every benchmark number is computed on)."""
    cps = clips_by_structure(STATE["items"])
    npz = {}
    for t in bc.TYPES:
        with np.load(os.path.join(bc.FILM, "results", "preds_%s.npz" % t), allow_pickle=False) as z:
            npz[t] = set(z["video_id"].tolist())
    col.require("C", "clips per structure: Yes/No 496, Choice 458, Score 443, each the same clip set as the "
                "distinct video_id of preds_<type>.npz", all(len(cps[t]) == CLIPS_WANT[t] and cps[t] == npz[t]
                                                             for t in bc.TYPES),
                "; ".join("%s: %d in items.jsonl, %d in the npz, same set %s" % (
                    bc.STRUCT_TERM[t], len(cps[t]), len(npz[t]), cps[t] == npz[t]) for t in bc.TYPES))
    for t in bc.TYPES:
        col.add("bench.clips.%s" % STRUCT_OF[t], len(cps[t]), "500-clip benchmark: clips with at least one %s item"
                % bc.STRUCT_TERM[t], "distinct clip_id among the items with primitive %s" % t, "measured", "Table 1",
                ITEMS_SRC, note="the same clip set as the distinct video_id of film15_eval/results/preds_%s.npz" % t)
    STATE["clips_per_structure"] = {t: len(cps[t]) for t in bc.TYPES}


# ---------------------------------------------------------------- release

def release(col):
    meta = json.load(open(os.path.join(REL, "metadata.json")))
    for name, info in sorted(meta["files"].items()):
        path = os.path.join(REL, name)
        with open(path) as f:
            lines = sum(1 for x in f if x.strip())
        col.require("C", "release %s: sha256 and line count = metadata.files" % name,
                    sha256(path) == info["sha256"] and lines == info["lines"],
                    "%s lines (metadata %s)" % (lines, info["lines"]))
    items = jsonl(os.path.join(REL, "items.jsonl"))
    clips = jsonl(os.path.join(REL, "clips.jsonl"))
    STATE.update(items=items, clips=clips, meta=meta)
    clip_ids = [c["clip_id"] for c in clips]
    with_items = sorted({it["clip_id"] for it in items})
    col.require("C", "clips: 500 distinct, every clip has items", len(set(clip_ids)) == 500 == len(clip_ids)
                and set(with_items) == set(clip_ids), "%d clips, %d with items" % (len(set(clip_ids)), len(with_items)))
    count_entry(col, "bench.clips", len(clip_ids), "500-clip benchmark: clips", "lines of clips.jsonl (distinct "
                "clip ids, each with at least one item)", "Table 1", "benchmark/release/film15/data/clips.jsonl")
    prim = collections.Counter(it["primitive"] for it in items)
    col.require("C", "items per structure = metadata.counts.primitive", dict(prim) == meta["counts"]["primitive"],
                str(dict(prim)))
    for t in bc.TYPES:
        count_entry(col, "bench.items.%s" % STRUCT_OF[t], prim[t], "500-clip benchmark: %s items" % bc.STRUCT_TERM[t],
                    "items with primitive %s" % t, "Table 1", ITEMS_SRC,
                    note="%d clips" % len({it["clip_id"] for it in items if it["primitive"] == t}))
    count_entry(col, "bench.items.all", len(items), "500-clip benchmark: items, all structures", "lines of "
                "items.jsonl", "Table 1", ITEMS_SRC)
    ids = [it["item_id"] for it in items]
    col.require("C", "item ids unique", len(set(ids)) == len(ids), "%d ids" % len(ids))
    # scope (C5 MUST: local 1,717, global 2,543)
    scope = collections.Counter(it["scope"] for it in items)
    col.require("C5", "scope local 1,717 and global 2,543 (MUST)", scope["local"] == 1717 and scope["global"] == 2543,
                str(dict(scope)))
    for sc in ("local", "global"):
        count_entry(col, "bench.items.%s" % sc, scope[sc], "500-clip benchmark: %s items (all structures)" % sc,
                    "items with scope %s" % sc, "§4.3", ITEMS_SRC,
                    note="by structure: " + ", ".join("%s %d" % (bc.STRUCT_TERM[t], sum(
                        1 for it in items if it["scope"] == sc and it["primitive"] == t)) for t in bc.TYPES))
    # Yes/No pairs: one true and one false claim each
    pairs = collections.defaultdict(list)
    for it in items:
        if it["primitive"] == "noul":
            pairs[it["pair_id"]].append(it)
    good = [p for p in pairs.values() if len(p) == 2 and sorted(x["answer"] for x in p) == ["no", "yes"]]
    same = sum(1 for p in good if p[0]["scope"] == p[1]["scope"] and p[0]["operator"] == p[1]["operator"]
               and p[0]["evidence_span"] == p[1]["evidence_span"])
    col.require("C", "Yes/No: every pair has exactly one true and one false claim", len(good) == len(pairs) and
                2 * len(pairs) == prim["noul"] and len(pairs) == meta["n_noul_pairs"],
                "%d pairs, %d with one yes and one no" % (len(pairs), len(good)))
    count_entry(col, "bench.pairs.yesno", len(pairs), "500-clip benchmark: Yes/No pairs (one true and one false "
                "claim each)", "distinct pair_id over Yes/No items; each pair has answers yes and no", "§4.3",
                ITEMS_SRC, note="%d pairs share scope, operator and evidence span within the pair" % same)
    # Choice: options and answer positions
    choice = [it for it in items if it["primitive"] == "choice"]
    nopt = collections.Counter(len(it["options"]) for it in choice)
    letters = collections.Counter(it["answer"] for it in choice)
    col.require("C", "Choice: 4 options (A-D) on every item", dict(nopt) == {4: len(choice)} and all(
        sorted(it["options"]) == ["A", "B", "C", "D"] for it in choice), str(dict(nopt)))
    count_entry(col, "bench.choice.n_options", 4, "500-clip benchmark: options per Choice item", "len(options) of "
                "every Choice item (keys A, B, C, D)", "§4.3", ITEMS_SRC)
    for L in "ABCD":
        count_entry(col, "bench.choice.answer_%s.n_items" % L.lower(), letters[L], "500-clip benchmark: Choice items "
                    "whose correct option is %s" % L, "count of answer == %s" % L, "§4.3", ITEMS_SRC,
                    note="answer positions A/B/C/D: %s; set by code (commit.py correct_letters), not by the annotator"
                         % ", ".join("%s %d" % (x, letters[x]) for x in "ABCD"))
    # Score labels
    score = [it for it in items if it["primitive"] == "score"]
    lab = [int(it["answer"]) for it in score]
    dist = collections.Counter(lab)
    for lv in range(5):
        share_entry(col, "bench.score.label%d.share" % lv, dist[lv], len(lab), "500-clip benchmark: share of Score "
                    "items with true count %d" % lv, "items with answer %d / Score items" % lv, "§4.3", ITEMS_SRC)
    count_entry(col, "bench.score.label0.n_items", dist[0], "500-clip benchmark: Score items whose true count is 0",
                "count of Score answer 0", "§4.3", ITEMS_SRC, note="label distribution 0-4: %s" % ", ".join(
                    "%d: %d" % (lv, dist[lv]) for lv in range(5)))
    col.add("bench.score.label_mean", float(np.mean(lab)), "500-clip benchmark: true mean count of the Score items",
            "mean of the Score answers (0-4)", CONFIG, "§4.3", ITEMS_SRC, n=len(lab),
            note="sum %d over %d items" % (sum(lab), len(lab)))
    STATE["score_items"] = score
    # operators (C5 MUST: order ~65 %, count ~20 %, transition ~13 %, role 71, causal 16)
    ops = collections.Counter(it["operator"] for it in items)
    n = len(items)
    must = (abs(ops["order"] / n - 0.65) < 0.005 and abs(ops["count"] / n - 0.20) < 0.005 and
            abs(ops["transition"] / n - 0.13) < 0.005 and ops["role"] == 71 and ops["causal"] == 16)
    col.require("C5", "operator shares over 4,260 items: order ~65 %, count ~20 %, transition ~13 %, role 71, "
                      "causal 16 (MUST; 'about' read as rounding to the printed whole percent)", must,
                ", ".join("%s %d (%.2f %%)" % (o, ops[o], 100.0 * ops[o] / n) for o in sorted(ops)))
    for o in sorted(ops):
        share_entry(col, "bench.items.op_%s.share" % o, ops[o], n, "500-clip benchmark: share of items with "
                    "operator %s" % o, "items with operator %s / all items" % o, "§4.3", ITEMS_SRC,
                    note="by structure: " + ", ".join("%s %d" % (bc.STRUCT_TERM[t], sum(
                        1 for it in items if it["operator"] == o and it["primitive"] == t)) for t in bc.TYPES) +
                    "; by scope: " + ", ".join("%s %d" % (sc, sum(1 for it in items if it["operator"] == o and
                                                                    it["scope"] == sc)) for sc in ("local", "global")))
        count_entry(col, "bench.items.op_%s.n_items" % o, ops[o], "500-clip benchmark: items with operator %s" % o,
                    "count of operator %s" % o, "§4.3", ITEMS_SRC)
        for t in bc.TYPES:
            k = sum(1 for it in items if it["operator"] == o and it["primitive"] == t)
            share_entry(col, "bench.%s.op_%s.share" % (STRUCT_OF[t], o), k, prim[t], "500-clip benchmark: share of %s "
                        "items with operator %s" % (bc.STRUCT_TERM[t], o), "%s items with operator %s / %s items" % (
                            t, o, t), "§4.3", ITEMS_SRC)
    STATE["ops"] = ops
    # brief versions
    by_v = collections.defaultdict(lambda: [set(), 0])
    for it in items:
        by_v[it["brief_version"]][0].add(it["clip_id"])
        by_v[it["brief_version"]][1] += 1
    STATE["brief_items"] = {v: (len(c), k) for v, (c, k) in by_v.items()}
    for v, (cl, k) in sorted(by_v.items()):
        count_entry(col, "bench.brief_%s.n_clips" % v, len(cl), "500-clip benchmark: clips whose items were written "
                    "under brief %s" % v, "distinct clip ids of released items with brief_version %s" % v, "§4.3",
                    ITEMS_SRC)
        count_entry(col, "bench.brief_%s.n_items" % v, k, "500-clip benchmark: items written under brief %s" % v,
                    "released items with brief_version %s" % v, "§4.3", ITEMS_SRC)
    col.add("bench.release.validated", "true" if meta["validated"] else "false", "500-clip benchmark: release "
            "validated flag", "metadata.json field validated (a JSON boolean, written here as text)", CONFIG,
            "§4.3", "benchmark/release/film15/data/metadata.json",
            note="version %s, built %s" % (meta["version"], meta["build_utc"]))


# ---------------------------------------------------------------- annotation run: model, effort, briefs, frames

def annotation(col):
    items, clips = STATE["items"], STATE["clips"]
    released = {c["clip_id"] for c in clips}
    cfgs = {}
    for name in ("run_config.json", "run_config.json.before_ext500", "run_config.json.v5b_1828"):
        c = json.load(open(os.path.join(MAIN, name)))
        cfgs[name] = (c.get("annotator_model"), c.get("annotator_effort"), os.path.basename(c.get("brief_path", "")))
    registry = json.load(open(os.path.join(bc.BENCH, "brief", "registry.json")))
    recs = {}
    for path in sorted(os.listdir(os.path.join(MAIN, "records"))):
        if path.endswith(".json"):
            r = json.load(open(os.path.join(MAIN, "records", path)))
            recs[r["clip_id"]] = r
    rec_models = collections.Counter((r["annotator"]["model"], r["annotator"]["effort"]) for r in recs.values())
    rel_models = collections.Counter((recs[c]["annotator"]["model"], recs[c]["annotator"]["effort"])
                                     for c in released if c in recs)
    item_models = collections.Counter((it["annotator"]["model"], it["annotator"]["effort"]) for it in items)
    models = set(rec_models) | set(item_models) | {(m, e) for m, e, _ in cfgs.values()}
    STATE["annot"] = {"cfgs": cfgs, "rec_models": rec_models, "rel_models": rel_models, "item_models": item_models,
                      "n_records": len(recs), "released_without_record": sorted(released - set(recs))}
    col.require("C", "one annotator model and effort everywhere (3 run configs, %d records, %d items)" % (
        len(recs), len(items)), len(models) == 1, "distinct (model, effort): %s" % sorted(models))
    (model, effort), = models
    col.add("bench.annotation.model", model, "500-clip benchmark: annotator model id", "the one annotator_model of "
            "benchmark/main/run_config.json*, stamped by tools/commit.py into every record and item", CONFIG, "§4.3",
            "benchmark/main/run_config.json; benchmark/main/records/*.json; " + ITEMS_SRC,
            note="run configs: %s; records %s (all %d); records of the 500 released clips %s; items %s" % (
                "; ".join("%s %s/%s" % (k, m, e) for k, (m, e, _) in sorted(cfgs.items())),
                dict(rec_models), len(recs), dict(rel_models), dict(item_models)))
    col.add("bench.annotation.effort", effort, "500-clip benchmark: annotator effort setting", "annotator_effort of "
            "the run configs, stamped into every record and item", CONFIG, "§4.3",
            "benchmark/main/run_config.json; benchmark/main/records/*.json", note="same counts as the model id")
    # brief versions of the records (attempts that were committed)
    ver = {c: registry.get(r["brief_sha256"], "unknown:" + r["brief_sha256"][:12]) for c, r in recs.items()}
    item_ver = collections.defaultdict(set)
    for it in items:
        item_ver[it["clip_id"]].add(it["brief_version"])
    mism = sorted(c for c in released if c in ver and item_ver[c] != {ver[c]})
    col.anchor("C", "each released clip's items carry the brief version of its record", not mism,
               "%d mismatches %s" % (len(mism), mism[:5]))
    allv = collections.Counter(ver.values())
    relv = collections.Counter(ver[c] for c in released if c in ver)
    STATE["record_versions"] = (allv, relv)
    n_items_clip = collections.Counter(it["clip_id"] for it in items)
    for v in sorted(allv):
        unrel = sorted(c for c, x in ver.items() if x == v and c not in released)
        count_entry(col, "bench.brief_%s.n_clips_attempted" % v, allv[v], "500-clip benchmark: clips with a committed "
                    "annotation under brief %s (released or not)" % v, "records in benchmark/main/records whose "
                    "brief_sha256 maps to %s in benchmark/brief/registry.json" % v, "§4.3",
                    "benchmark/main/records/*.json; benchmark/brief/registry.json",
                    note="%d of them released, %d not released %s; released clips with items under %s: %d" % (
                        relv[v], len(unrel), unrel, v, STATE["brief_items"].get(v, (0, 0))[0]))
    prog = json.load(open(os.path.join(MAIN, "progress.json")))["clips"]
    status = collections.Counter(e["status"] for e in prog.values())
    STATE["progress_status"] = status
    STATE["no_item_records"] = sorted(c for c in recs if n_items_clip.get(c, 0) == 0)
    # the frames the annotator saw
    fps, nfr, t0, t1, steps = collections.Counter(), collections.Counter(), [], [], set()
    for c in sorted(released):
        fj = json.load(open(os.path.join(bc.BENCH, "frames", c, "frames.json")))
        ts = [fr["t"] for fr in fj["frames"]]
        fps[fj["fps"]] += 1
        nfr[len(ts)] += 1
        t0.append(ts[0])
        t1.append(ts[-1])
        steps |= {round(b - a, 9) for a, b in zip(ts, ts[1:])}
    STATE["annot_frames"] = (dict(fps), dict(nfr), (min(t0), max(t0)), (min(t1), max(t1)), sorted(steps))
    col.require("C", "annotator frames: every released clip has 30 frames at fps 2.0, t = 0.0 ... 14.5 s",
                dict(fps) == {2.0: 500} and dict(nfr) == {30: 500} and set(t0) == {0.0} and set(t1) == {14.5}
                and steps == {0.5}, "fps %s, frames %s, first %s, last %s, steps %s" % STATE["annot_frames"])
    with open(os.path.join(bc.BENCH, "brief", "ANNOTATOR_BRIEF_v4_main.md")) as f:
        quote = [x.strip() for x in f.read().split("\n")[2:4]]
    col.add("bench.annotation.fps", 2.0, "500-clip benchmark: frame rate of the stills given to the annotator",
            "fps field of benchmark/frames/<clip>/frames.json, 500 released clips", CONFIG, "§4.3",
            "benchmark/frames/<clip>/frames.json", note="brief v4: '%s'" % " ".join(quote))
    col.add("bench.annotation.n_frames", 30, "500-clip benchmark: stills given to the annotator per clip",
            "frames listed in benchmark/frames/<clip>/frames.json (t = 0.0, 0.5, ..., 14.5 s)", CONFIG, "§4.3",
            "benchmark/frames/<clip>/frames.json", note="every released clip: 30 frames, t from 0.0 to 14.5 s, step "
            "0.5 s (frames sampled at 2 fps from the clip start; the model's 30f rung uses other times, see §4.4)")
    with open(os.path.join(bc.BENCH, "REPORT_EXT500_2026-12-03.md")) as f:
        STATE["ext500_quote"] = [x.strip() for x in f if "Haiku" in x or "v5b" in x][:4]


# ---------------------------------------------------------------- zero-count schedule

def zero_schedule(col):
    items, clips = STATE["items"], STATE["clips"]
    released = sorted(c["clip_id"] for c in clips)
    prog = json.load(open(os.path.join(MAIN, "progress.json")))["clips"]
    rule_ok = [c for c in prog if bool(prog[c]["zero_required"]) == bool(mzs.zero_required(c))]
    col.require("C", "ledger zero_required = the hash rule of tools/make_zero_schedule.py for every clip",
                len(rule_ok) == len(prog), "%d of %d clips agree" % (len(rule_ok), len(prog)))
    recs = {c: json.load(open(os.path.join(MAIN, "records", c + ".json"))) for c in released}
    flags, sha_bad, n_mismatch = {}, [], []
    by_clip = collections.defaultdict(list)
    for it in STATE["score_items"]:
        by_clip[it["clip_id"]].append(it)
    for c in released:
        path = os.path.join(MAIN, "staging", c + ".draft.json")
        if not os.path.exists(path):
            sha_bad.append((c, "no draft"))
            continue
        raw = open(path, "rb").read()
        if hashlib.sha256(raw).hexdigest() != recs[c]["draft_sha256"]:
            sha_bad.append((c, "draft sha256 differs from the record"))
            continue
        d = json.loads(raw.decode("utf-8"))
        rel_s = sorted(by_clip.get(c, []), key=lambda it: it["item_id"])
        if len(rel_s) != len(d["score"]):
            n_mismatch.append((c, len(rel_s), len(d["score"])))
        for j, s in enumerate(d["score"]):
            iid = "%s-S%02d" % (c, j + 1)
            flags[iid] = (bool(s.get("zero_item")), int(s["answer"]))
    col.anchor("C", "every released clip's staged draft is the committed one (sha256 = record draft_sha256) and its "
                    "Score items map 1:1 to the release", not sha_bad and not n_mismatch,
               "%d draft problems %s; %d count mismatches %s" % (len(sha_bad), sha_bad[:3], len(n_mismatch),
                                                                  n_mismatch[:3]))
    rel_ans = {it["item_id"]: int(it["answer"]) for it in STATE["score_items"]}
    agree = all(flags[i][1] == a for i, a in rel_ans.items() if i in flags)
    col.require("C", "the drafts' Score answers equal the released answers", agree and set(rel_ans) <= set(flags),
                "%d of %d released Score items found in drafts" % (len(set(rel_ans) & set(flags)), len(rel_ans)))
    zero = [i for i, a in rel_ans.items() if a == 0]
    sched0 = [i for i in zero if flags[i][0]]
    unsched0 = [i for i in zero if not flags[i][0]]
    flag_nonzero = [i for i in rel_ans if flags[i][0] and rel_ans[i] != 0]
    req = [c for c in released if prog[c]["zero_required"]]
    req_with = [c for c in req if any(flags.get(i, (False,))[0] for i in ["%s-S%02d" % (c, j) for j in range(1, 10)])]
    STATE["zero"] = {"zero": len(zero), "scheduled": len(sched0), "unscheduled": len(unsched0),
                     "flag_nonzero": len(flag_nonzero), "req_clips": len(req), "req_with_zero": len(req_with),
                     "zero_clips": len({i.split("-")[0] for i in zero}),
                     "sched_clips": len({i.split("-")[0] for i in sched0})}
    z = STATE["zero"]
    count_entry(col, "bench.score.label0_scheduled.n_items", len(sched0), "500-clip benchmark: count-0 Score items "
                "written as scheduled zero items", "released Score items with answer 0 whose draft item has zero_item "
                "true (the release itself has no scheduling field; the committed drafts do)", "§4.3",
                "benchmark/main/staging/<clip>.draft.json; benchmark/main/progress.json; " + ITEMS_SRC,
                note="count-0 items %d: %d flagged zero_item (scheduled), %d not flagged; flagged items with a "
                     "non-zero answer %d; released clips with zero_required %d (hash rule: sha256(clip id) mod 5 < 2), "
                     "%d of them carry a flagged item; count-0 items sit in %d clips" % (
                         z["zero"], z["scheduled"], z["unscheduled"], z["flag_nonzero"], z["req_clips"],
                         z["req_with_zero"], z["zero_clips"]))
    count_entry(col, "bench.score.label0_unscheduled.n_items", len(unsched0), "500-clip benchmark: count-0 Score "
                "items not flagged as scheduled zero items", "released Score items with answer 0 and zero_item false",
                "§4.3", "benchmark/main/staging/<clip>.draft.json")
    count_entry(col, "bench.zero_schedule.n_clips", len(req), "500-clip benchmark: released clips scheduled to carry "
                "a count-0 Score item", "released clips with progress.json zero_required true", "§4.3",
                "benchmark/main/progress.json", note="%d of them carry a flagged item" % len(req_with))


# ---------------------------------------------------------------- rung frame times (§4.4)

def rungs(col):
    clips = sorted(c["clip_id"] for c in STATE["clips"])
    cache = {}
    for n in ("n16", "n30"):
        cache[n] = {c: json.load(open(os.path.join(bc.FILM, "frames", n, "film15", c + ".json"))) for c in clips}
    out = {}
    for view, cname, pos, _ in vb.VIEWS:
        if cname is None:
            continue
        first, last, spacing, dur = [], [], [], []
        for c in clips:
            t = [float(cache[cname][c]["t_rel_s"][p]) for p in pos]
            first.append(t[0])
            last.append(t[-1])
            spacing.append((t[-1] - t[0]) / (len(t) - 1))
            dur.append(float(cache[cname][c]["duration_s"]))
        out[view] = {"n": len(pos), "first": np.array(first), "last": np.array(last), "spacing": np.array(spacing),
                     "dur": np.array(dur)}
    # cross-check against the rows the model saw (run A)
    rows, info = fh.read_rows(bc.RUN_A)
    bad = 0
    for r in rows:
        v = r["view"]
        if v == "none":
            bad += bool(r["t_rel_s"])
            continue
        _, cname, pos, _ = [x for x in vb.VIEWS if x[0] == v][0]
        want = [float(cache[cname][r["video_id"]]["t_rel_s"][p]) for p in pos]
        bad += [float(x) for x in r["t_rel_s"]] != want
    col.require("C", "every run A row's frame times = the cache times at the rung's positions (views_bench)",
                bad == 0 and len(rows) == eb.EXPECTED_ROWS, "%d rows, %d differ" % (len(rows), bad))
    STATE["rows"] = rows
    STATE["rungs"] = out
    for view, x in out.items():
        cid = bc.CELL_ID[view]
        ms = float(x["spacing"].mean())
        nominal = x["n"] / 15.0
        col.add("bench.rung.%s.fps" % cid, 1.0 / ms, "500-clip benchmark: effective frame rate of the %s rung" %
                bc.SHORT[view], "1 / mean spacing of the shown frames (seconds between first and last / (n - 1)), "
                "averaged over the 500 clips", CONFIG, "§4.4", "film15_eval/frames/%s/film15/<clip>.json" % (
                    "n30" if view == "v30" else "n16"), n=500,
                note="%d frames; nominal %d/15 s = %.4f fps; mean spacing %.4f s (min %.4f, max %.4f); frames span "
                     "%.4f-%.4f s on average (clip length %.3f s); sampler: uniform over the clip including first and "
                     "last frames" % (x["n"], x["n"], nominal, ms, x["spacing"].min(), x["spacing"].max(),
                                       x["first"].mean(), x["last"].mean(), x["dur"].mean()))
        col.add("bench.rung.%s.spacing_s" % cid, ms, "500-clip benchmark: mean seconds between shown frames, %s" %
                bc.SHORT[view], "mean over clips of (last - first) / (n - 1)", CONFIG, "§4.4",
                "film15_eval/frames/<cache>/film15/<clip>.json", n=500)
        for which in ("first", "last"):
            col.add("bench.rung.%s.%s_frame_s" % (cid, which), float(np.median(x[which])), "500-clip benchmark: "
                    "time of the %s shown frame, %s (median over clips)" % (which, bc.SHORT[view]),
                    "median over the 500 clips of t_rel_s of the rung's %s frame" % which, CONFIG, "§4.4",
                    "film15_eval/frames/<cache>/film15/<clip>.json", n=500,
                    note="min %.4f, max %.4f s" % (x[which].min(), x[which].max()))


# ---------------------------------------------------------------- late local items at 4f (§4.4)

def late_local(col):
    R = bc.load_results()
    items = eb.load_items(bc.ITEMS_DIR)
    fps = eb.clip_fps(items)
    by = eb.by_type(STATE["rows"])
    STATE["late"] = {}
    for t in ("noul", "choice"):
        rt, _ = by[t]
        ev = eb.evidence_fields(rt, items, fps)
        view = np.array([r["view"] for r in rt])
        fs = view == "full_s"
        loc = fs & (ev["scope"] == "local")
        late = loc & (ev["span"][:, 0] - 1.0 / ev["fps"] > ev["last_frame_s"])
        stored = R["types"][t]["evidence"]["full_s_coverage"]
        col.require("C", "%s: late local items at 4f = results.json full_s_coverage (eval_bench's rule)" % t,
                    int(late.sum()) == stored["local_items_starting_after_last_frame"] and
                    int(loc.sum()) == stored["local_items"], "%d late of %d local (stored %d of %d)" % (
                        late.sum(), loc.sum(), stored["local_items_starting_after_last_frame"], stored["local_items"]))
        always_miss = bool((ev["hit"][late] == 0).all())
        col.require("C", "%s: every late local item is a miss at 4f" % t, always_miss, "%d rows" % late.sum())
        STATE["late"][t] = (int(late.sum()), int(loc.sum()), int((ev["hit"][fs] == 0).sum()))
        count_entry(col, "bench.%s.f4.late_local.n_items" % STRUCT_OF[t], int(late.sum()), "500-clip benchmark: %s "
                    "local items whose evidence starts after the last 4f frame (always a miss at 4f)" %
                    bc.STRUCT_TERM[t], "local items with evidence_first - 1/fps > time of the last 4f frame "
                    "(eval_bench.evidence_block rule)", "§4.4", "film15_eval/runs/run_a; film15_eval/data",
                    note="%d of %d local items; all of them are misses at 4f; 4f misses in all: %d" % (
                        late.sum(), loc.sum(), STATE["late"][t][2]))


# ---------------------------------------------------------------- report

def report(col):
    S = STATE
    L = ["# Part C: benchmark facts (paper/verify/bench_facts.py)", "",
         "## Tree numbers owned by this script: tree -> verified", ""]
    allent = {e["id"]: e for e in col.entries}
    rows = []
    for i, (tv, sec, owner) in bc.TREE.items():
        if owner != SCRIPT:
            continue
        e = allent.get(i)
        if e is None:
            rows.append([sec, i, tv, "(not emitted)", "**MISSING**", ""])
            continue
        v = e["value"]
        shown = v if isinstance(v, str) else ("%.1f%%" % (100 * v) if tv.endswith("%") else
                                              ("%d" % v if isinstance(v, int) else "%.4f" % v))
        rows.append([sec, i, tv, shown, "match" if bc.printed_match(v, tv) else "**CHANGED**", e["note"][:300]])
    L += [bc.md_table(["section", "id", "tree", "verified", "match", "note"], rows), ""]
    if "clips_per_structure" in S:
        L += ["## Table 1: clips per structure", "", "- Clips with at least one item of the structure (bench.clips.<"
              "structure>): %s; the same clip sets as the prediction files' video_id." % ", ".join(
                  "%s %d" % (bc.STRUCT_TERM[t], n) for t, n in S["clips_per_structure"].items()), ""]
    if "annot" in S:
        a = S["annot"]
        L += ["## Annotator model strings", "",
              "- Run configs: " + "; ".join("`%s`: model `%s`, effort `%s`, brief %s" % (k, m, e, b)
                                            for k, (m, e, b) in sorted(a["cfgs"].items())),
              "- Records (all %d committed clips): %s" % (a["n_records"], dict(a["rec_models"])),
              "- Records of the 500 released clips: %s; released clips without a record: %s" % (
                  dict(a["rel_models"]), a["released_without_record"] or "none"),
              "- Released items (4,260): %s" % dict(a["item_models"]),
              "- The string is the configured id (tools/commit.py stamps cfg annotator_model and annotator_effort); "
              "no file records which model actually served the requests.",
              "- REPORT_EXT500_2026-12-03.md: " + " / ".join("'%s'" % q for q in S.get("ext500_quote", [])),
              "- Annotator frames: fps %s, frames per clip %s, first t %s, last t %s, steps %s" % S["annot_frames"],
              "- Committed records per brief: all %s; released clips %s; progress.json statuses %s; records whose "
              "clip has no released item: %s" % (dict(S["record_versions"][0]), dict(S["record_versions"][1]),
                                                  dict(S["progress_status"]), S["no_item_records"]), ""]
    if "zero" in S:
        z = S["zero"]
        L += ["## Count-0 Score items", "",
              "- Released count-0 items: %d (in %d clips). Flagged zero_item in the committed draft (scheduled): %d; "
              "not flagged: %d; flagged with a non-zero answer: %d." % (z["zero"], z["zero_clips"], z["scheduled"],
                                                                       z["unscheduled"], z["flag_nonzero"]),
              "- Released clips with zero_required (hash rule): %d; of them with a flagged item: %d." % (
                  z["req_clips"], z["req_with_zero"]),
              "- The release (items.jsonl) has no scheduling field; scheduling is recorded only in the ledger and "
              "the drafts.", ""]
    if "rungs" in S:
        rows = []
        for view, x in S["rungs"].items():
            ms = float(x["spacing"].mean())
            rows.append([bc.SHORT[view], x["n"], "%.4f" % x["first"].mean(), "%.4f" % np.median(x["last"]),
                         "%.4f" % ms, "%.4f" % (1.0 / ms), "%.4f" % (x["n"] / 15.0)])
        L += ["## Rung frame times (500 clips; uniform over the clip, first and last frames included)", "",
              bc.md_table(["rung", "frames", "first (mean, s)", "last (median, s)", "mean spacing (s)",
                           "effective fps", "nominal n/15"], rows), "",
              "30f cannot be both '2.0 FPS' and 'spanning [0, 15 s] including first and last frames': 30 frames "
              "over about 14.95 s with both ends kept are about 0.515 s apart (about 1.94 fps). The annotator's 30 "
              "stills are a different set (t = 0.0 ... 14.5 s, 0.5 s apart).", ""]
    if "late" in S:
        L += ["## Late local items at 4f", ""] + ["- %s: %d of %d local items start after the last 4f frame (+1 "
                                                  "source frame); all are misses; 4f misses in all: %d" % (
                                                      bc.STRUCT_TERM[t], a, b, c) for t, (a, b, c) in
                                                  S["late"].items()] + [""]
    col.md.append("\n".join(L))


def main():
    col = bc.Collector(SCRIPT)
    col.run("C.release", lambda: release(col))
    if "items" in STATE:
        col.run("C.table1_clips", lambda: table1_clips(col))
        col.run("C.annotation", lambda: annotation(col))
        col.run("C.zero_schedule", lambda: zero_schedule(col))
        col.run("C.rungs", lambda: rungs(col))
        if "rows" in STATE:
            col.run("C.late_local", lambda: late_local(col))
    col.run("report", lambda: report(col))
    return bc.finish(col, "bench_facts_numbers.json", None, "20_bench_facts")


if __name__ == "__main__":
    sys.exit(main())
