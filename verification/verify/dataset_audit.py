"""Dataset audit of the 500-clip benchmark (SPEC_PHASE1_VERIFY.md §6): out/audit_numbers.json (section "S3") and
out/figdata/span_hist.json.

Sources: benchmark/release/film15/data/{items.jsonl, clips.jsonl}; film15_eval/frames/n16/film15/<clip>.json
(t_rel_s); film15_eval/results/preds_choice.npz; film15_eval/runs/run_a and film15_eval/data (eval_bench's evidence
rule, for the late-start anchor); the benchmark grids and the other out/*_numbers.json files.
Status: dataset facts follow the existing analogous ids (clip counts: measured, as bench.clips.<s>; item counts,
shares, span facts: config, as bench.items.*, bench.rung.f4.last_frame_s and bench.<s>.f4.late_local.n_items);
the checks (word-length parity, the 0f accuracy per cohort, the ECE binning flip) are post hoc; promoted grid cells
keep their recorded fields.
  - structure overlap: clips carrying all three structures, exactly two (by pair), exactly one (by structure), none.
  - evidence spans of local items (Yes/No and Choice; Score has none): n, median start and end, median / p10 / p90
    length (numpy percentiles, linear), the count starting at or after the clip's last 4f frame (n16 position 12),
    the count ending at the clip end (15 s); 0.5 s histograms of start and end on [0, 15] -> figdata. Anchors:
    eval_bench's own late rule (start - 1/fps > last 4f frame time) reproduces the stored 20 / 26; the n16 position
    12 time is each clip's last 4f frame in run A; its median over the 500 clips equals bench.rung.f4.last_frame_s;
    release and film15_eval spans agree.
  - word-length parity, words = len(text.split()): Yes/No twin pairs (true minus false, clip bootstrap 95 % CI with
    eval_typed.boot_diff: 1,000 resamples of clips, seed 0); Choice correct option vs distractors, strictly longest /
    shortest, and the rule "pick the longest option" (eval_typed.decisions on the word counts: a tie goes to the later
    option; the uniform random tie-break's expected accuracy is in the note).
  - annotation cohorts (brief v3 / v4 / v5b): items per structure, operator shares, direct-readout 0f Choice accuracy;
    text-solvable Choice by operator and cohort: the grid cells not already in VN, promoted verbatim after the flags
    are recomputed from preds_choice.npz (raw: right at 0f under the direct readout; strict: also under KL-LoRA).
  - ECE binning flip: every structure, cell (f0, f4, f8, f16, f30, pool016) and pair of the six variants, the order
    under equal-width ece against equal-mass ece_em; flips and ties are listed (note); the four cells of each flip
    are promoted when no numbers file holds them.
  srun --partition=compute --exclude='compute[005-007]' -c 8 --mem=32G -t 90 \
       env PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B paper/verify/dataset_audit.py
"""
import collections
import itertools
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vn_common as vc  # noqa: E402
import phase1_common as pc  # noqa: E402

import numpy as np  # noqa: E402

import bench_common as bc  # noqa: E402   (film15_eval/eval_bench.py, vcdm_typed/eval_typed.py, read only)

et, eb, fh = bc.et, bc.eb, bc.fh
SCRIPT = "paper/verify/dataset_audit.py"
NUMBERS = "audit_numbers.json"
SECTION = "S3"
REL = os.path.join(vc.ROOT, "benchmark", "release", "film15", "data")
ITEMS = os.path.join(REL, "items.jsonl")
CLIPS = os.path.join(REL, "clips.jsonl")
N16 = os.path.join(bc.FILM, "frames", "n16", "film15")
PRIM = {"noul": "yesno", "choice": "choice", "score": "score"}
STRUCT_TERM = {"yesno": "Yes/No", "choice": "Choice", "score": "Score"}
COHORTS = ("v3", "v4", "v5b")
OPERATORS = ("order", "count", "transition", "role", "causal")
CLIP_END_S = 15.0
F4_LAST_POS = 12                      # 4f shows n16 positions 0, 4, 8, 12 (results.json full_s_coverage note)
FLIP_CELLS = ("f0", "f4", "f8", "f16", "f30", "pool016")
FLIP_VARIANTS = ("direct", "temp1", "headA", "headD", "kllora", "mheadD")
BENCH = "500-clip benchmark"


def words(text):
    return len(text.split())


def structure_overlap(by, clips):
    """by: {structure: set of clips}; clips: every clip id -> the counts of each region (all three, each pair only,
    each structure only, none) and the totals exactly_two / exactly_one."""
    y, c, s = by["yesno"], by["choice"], by["score"]
    out = {"all3": 0, "yesno_choice_only": 0, "yesno_score_only": 0, "choice_score_only": 0, "yesno_only": 0,
           "choice_only": 0, "score_only": 0, "no_structure": 0}
    for k in clips:
        key = (k in y, k in c, k in s)
        out[{(True, True, True): "all3", (True, True, False): "yesno_choice_only",
             (True, False, True): "yesno_score_only", (False, True, True): "choice_score_only",
             (True, False, False): "yesno_only", (False, True, False): "choice_only",
             (False, False, True): "score_only", (False, False, False): "no_structure"}[key]] += 1
    out["exactly_two"] = out["yesno_choice_only"] + out["yesno_score_only"] + out["choice_score_only"]
    out["exactly_one"] = out["yesno_only"] + out["choice_only"] + out["score_only"]
    return out


def longest_option_stats(word_counts, answer):
    """word_counts [n, 4]; answer [n] option index -> rule accuracy (eval_typed.decisions on the word counts: the
    longest option, a tie to the later option), strict longest / shortest counts, uniform-tie-break expectation."""
    w = np.asarray(word_counts, dtype=np.float64)
    a = np.asarray(answer, dtype=int)
    rows = np.arange(len(a))
    pick = et.decisions(w)
    wc = w[rows, a]
    others = np.where(np.arange(w.shape[1])[None, :] == a[:, None], np.nan, w)
    longest = w == w.max(axis=1, keepdims=True)
    return {"n": int(len(a)), "rule_right": int((pick == a).sum()),
            "strict_longest": int((wc > np.nanmax(others, axis=1)).sum()),
            "strict_shortest": int((wc < np.nanmin(others, axis=1)).sum()),
            "random_tiebreak_expected_right": float((longest[rows, a] / longest.sum(axis=1)).sum()),
            "items_with_tied_longest": int((longest.sum(axis=1) > 1).sum())}


def late_start_count(starts, last):
    return int((np.asarray(starts) >= np.asarray(last)).sum())


def ece_flips(table, variants):
    """table: {(structure, cell): {variant: (ece, ece_em)}} -> (flips, ties, comparisons). A flip: the two binnings
    order the pair in opposite directions; a tie (an equal value under either binning) is listed apart, never a flip."""
    flips, ties, n = [], [], 0
    for (s, c), vals in table.items():
        for a, b in itertools.combinations(variants, 2):
            if a not in vals or b not in vals:
                continue
            n += 1
            d1, d2 = vals[a][0] - vals[b][0], vals[a][1] - vals[b][1]
            if d1 == 0 or d2 == 0:
                ties.append((s, c, a, b))
            elif d1 * d2 < 0:
                flips.append((s, c, a, b))
    return flips, ties, n


def pct(x, q):
    return float(np.percentile(np.asarray(x, dtype=np.float64), q))


def main():
    pc.log("dataset_audit: start")
    held = pc.other_numbers((NUMBERS,))
    grid = pc.load_grids()
    hv = lambda i: held[i][1]["value"]  # noqa: E731
    with open(ITEMS) as f:
        items = [json.loads(x) for x in f if x.strip()]
    with open(CLIPS) as f:
        clips = [json.loads(x) for x in f if x.strip()]
    clip_ids = [c["clip_id"] for c in clips]
    pc.require(len(items) == hv("bench.items.all") == 4260 and len(clip_ids) == hv("bench.clips") == 500 and
               len(set(clip_ids)) == 500 and all(c["end_s"] - c["start_s"] == CLIP_END_S for c in clips),
               "release: %d items, %d clips" % (len(items), len(clip_ids)))
    E, lines = [], []
    src_items = vc.rel(ITEMS)

    def add(id_, value, term, keys, recipe, status, **kw):
        E.append(vc.entry(id_, value, term, kw.pop("source", src_items), keys, recipe, status, SECTION, SCRIPT, **kw))

    # ------------------------------------------------------------------ structure overlap
    by = {s: set() for s in PRIM.values()}
    for it in items:
        by[PRIM[it["primitive"]]].add(it["clip_id"])
    for s in by:
        pc.require(len(by[s]) == hv("bench.clips.%s" % s), "clips with %s: %d vs bench.clips.%s %r" % (
            s, len(by[s]), s, hv("bench.clips.%s" % s)))
    ov = structure_overlap(by, clip_ids)
    pc.require(sum(ov[k] for k in ("all3", "exactly_two", "exactly_one", "no_structure")) == 500, "overlap sums")
    lines.append("structure overlap: %s (the spec expected 423 with all three: %s)" % (
        ov, "as expected" if ov["all3"] == 423 else "DIFFERENT"))
    OVT = {"all3": "clips carrying all three structures", "exactly_two": "clips carrying exactly two structures",
           "exactly_one": "clips carrying exactly one structure", "no_structure": "clips carrying no item",
           "yesno_choice_only": "clips carrying Yes/No and Choice items only",
           "yesno_score_only": "clips carrying Yes/No and Score items only",
           "choice_score_only": "clips carrying Choice and Score items only",
           "yesno_only": "clips carrying Yes/No items only", "choice_only": "clips carrying Choice items only",
           "score_only": "clips carrying Score items only"}
    for k, term in OVT.items():
        add("bench.clips.%s" % k, ov[k], "%s: %s" % (BENCH, term), "clip_id, primitive",
            "distinct clip_id per primitive (noul = Yes/No, choice, score) over the released items; regions of the "
            "three sets", "measured", n=500)

    # ------------------------------------------------------------------ evidence spans of local items
    items_fe = eb.load_items(bc.ITEMS_DIR)
    for it in items:
        b = items_fe[it["item_id"]]["bench"]
        pc.require(b["evidence_span"] == it["evidence_span"] and b["scope"] == it["scope"],
                   "%s: release and film15_eval spans differ" % it["item_id"])
    pc.require(len(items_fe) == len(items), "film15_eval holds %d items" % len(items_fe))
    n16 = {}
    for c in clip_ids:
        n16[c] = pc.read_json(os.path.join(N16, c + ".json"))["t_rel_s"]
        pc.require(len(n16[c]) == 16, "%s: %d n16 frames" % (c, len(n16[c])))
    t_last = {c: float(n16[c][F4_LAST_POS]) for c in clip_ids}
    med_last = float(np.median([t_last[c] for c in clip_ids]))
    pc.require(med_last == hv("bench.rung.f4.last_frame_s"), "median last 4f frame %r vs %r" % (
        med_last, hv("bench.rung.f4.last_frame_s")))
    rows, _ = fh.read_rows(bc.RUN_A)
    fps = eb.clip_fps(items_fe)
    by_t = eb.by_type(rows)
    R = bc.load_results()
    for t in ("noul", "choice"):
        rt, _ = by_t[t]
        fs = [r for r in rt if r["view"] == "full_s"]
        for r in fs:
            pc.require(float(max(r["t_rel_s"])) == t_last[r["video_id"]], "%s: last 4f frame %r vs n16[12] %r" % (
                r["key"], max(r["t_rel_s"]), t_last[r["video_id"]]))
        ev = eb.evidence_fields(rt, items_fe, fps)
        view = np.array([r["view"] for r in rt])
        loc = (view == "full_s") & (ev["scope"] == "local")
        late = loc & (ev["span"][:, 0] - 1.0 / ev["fps"] > ev["last_frame_s"])
        st = R["types"][t]["evidence"]["full_s_coverage"]
        want = hv("bench.%s.f4.late_local.n_items" % PRIM[t])
        pc.require(int(late.sum()) == st["local_items_starting_after_last_frame"] == want and
                   int(loc.sum()) == st["local_items"], "%s: eval_bench late rule gives %d of %d (stored %d of %d)" % (
                       t, late.sum(), loc.sum(), st["local_items_starting_after_last_frame"], st["local_items"]))
        lines.append("anchor %s: eval_bench's late rule reproduces %d of %d local items (= %s)" % (
            t, late.sum(), loc.sum(), "bench.%s.f4.late_local.n_items" % PRIM[t]))
    edges = np.round(np.arange(0.0, CLIP_END_S + 0.25, 0.5), 10)
    span_fig = {"definition": "evidence spans [start, end] (s, clip time) of the local items; histograms with 0.5 s bins "
                              "on [0, 15] (numpy.histogram: the last bin includes 15.0)",
                "bin_edges_s": edges.tolist(), "median_last_4f_frame_s": med_last,
                "median_last_4f_frame_id": "bench.rung.f4.last_frame_s", "structures": {}}
    groups = {"yesno": [it for it in items if it["primitive"] == "noul" and it["scope"] == "local"],
              "choice": [it for it in items if it["primitive"] == "choice" and it["scope"] == "local"]}
    groups["local"] = groups["yesno"] + groups["choice"]
    pc.require(not [it for it in items if it["primitive"] == "score" and it["scope"] == "local"],
               "Score has local items")
    pc.require(len(groups["local"]) == hv("bench.items.local"), "local items %d vs bench.items.local" % len(
        groups["local"]))
    for g, its in groups.items():
        st_ = np.array([it["evidence_span"][0] for it in its], dtype=np.float64)
        en = np.array([it["evidence_span"][1] for it in its], dtype=np.float64)
        ln = en - st_
        tl = np.array([t_last[it["clip_id"]] for it in its])
        late_ge = late_start_count(st_, tl)
        # eval_bench's late rule on the same release spans: its count is the existing late_local id; the items in
        # between start within one video-frame interval (1/fps) after the last 4f frame
        late_eb = int((st_ - 1.0 / np.array([fps[it["clip_id"]] for it in its]) > tl).sum())
        if g != "local":
            pc.require(late_eb == hv("bench.%s.f4.late_local.n_items" % g), "%s: eval_bench late rule on the release "
                       "spans gives %d, bench.%s.f4.late_local.n_items %r" % (g, late_eb, g, hv(
                           "bench.%s.f4.late_local.n_items" % g)))
        at_end = int((en >= CLIP_END_S).sum())
        pre = "bench.%s.local_span" % g if g != "local" else "bench.local_span"
        gterm = "%s local items" % STRUCT_TERM[g] if g != "local" else "local items (Yes/No and Choice; Score has none)"
        keys = "evidence_span of the items with scope local%s" % (
            "" if g == "local" else " and primitive %s" % ("noul" if g == "yesno" else g))
        add(pre + ".n_items", len(its), "%s: %s" % (BENCH, gterm), keys, "count", "config")
        for name, val, what in (("start_median", float(np.median(st_)), "median evidence start (s)"),
                                ("end_median", float(np.median(en)), "median evidence end (s)"),
                                ("length_median", float(np.median(ln)), "median evidence length (s)"),
                                ("length_p10", pct(ln, 10), "10th percentile of the evidence length (s)"),
                                ("length_p90", pct(ln, 90), "90th percentile of the evidence length (s)")):
            add("%s.%s" % (pre, name), val, "%s: %s, %s" % (BENCH, gterm, what), keys, "numpy median / percentile "
                "(linear) over the items; length = end - start", "config", n=len(its))
        add(pre + ".start_ge_f4_last.n_items", late_ge, "%s: %s whose evidence starts at or after the time of the "
            "clip's last 4f frame (no one-frame tolerance)" % (BENCH, gterm), keys + "; n16 t_rel_s[12]",
            "count of start >= t_rel_s[12] of the clip's 16-frame cache (the last of the 4f frames 0, 4, 8, 12)",
            "config", n=len(its),
            note="not the late-start count of section 4.4: eval_bench's rule (start - 1/fps > last 4f frame) gives "
                 "%d%s; the other %d start within one video-frame interval (1/fps) after the last 4f frame" % (
                     late_eb, " (= bench.%s.f4.late_local.n_items)" % g if g != "local" else "", late_ge - late_eb))
        add(pre + ".end_at_clip_end.n_items", at_end, "%s: %s whose evidence ends at the clip end (15 s)" % (
            BENCH, gterm), keys, "count of end >= 15.0", "config", n=len(its))
        span_fig["structures"][g] = {"n_items": len(its), "start_hist": np.histogram(st_, edges)[0].tolist(),
                                     "end_hist": np.histogram(en, edges)[0].tolist(),
                                     "start_ge_f4_last": late_ge, "end_at_clip_end": at_end}
        lines.append("spans %s: n %d, start median %.3f, end median %.3f, length median %.3f [p10 %.3f, p90 %.3f], "
                     "start >= last 4f frame %d (eval_bench late rule %d), end at 15 s %d" % (
                         g, len(its), np.median(st_), np.median(en), np.median(ln), pct(ln, 10), pct(ln, 90), late_ge,
                         late_eb, at_end))

    # ------------------------------------------------------------------ word-length parity
    pairs = collections.defaultdict(dict)
    for it in items:
        if it["primitive"] == "noul":
            pairs[it["pair_id"]][it["answer"]] = it
    pc.require(len(pairs) == hv("bench.pairs.yesno") == 957 and all(set(p) == {"yes", "no"} for p in pairs.values()),
               "Yes/No pairs")
    pids = sorted(pairs)
    wt = np.array([words(pairs[p]["yes"]["prompt_text"]) for p in pids], dtype=np.float64)
    wf = np.array([words(pairs[p]["no"]["prompt_text"]) for p in pids], dtype=np.float64)
    pclip = [pairs[p]["yes"]["clip_id"] for p in pids]
    pc.require(pclip == [pairs[p]["no"]["clip_id"] for p in pids], "a pair spans two clips")
    d = wt - wf
    bd = et.boot_diff(d, pclip)["pooled"]
    pc.require(abs(bd["point"] - float(d.mean())) <= 1e-12 and bd["n"] == 957, "boot_diff point")
    recipe_w = "words = len(text.split()) of the claim text (prompt_text)"
    add("bench.yesno.twins.words_true.mean", float(wt.mean()), "%s: Yes/No twin pairs, mean words of the true claim" %
        BENCH, "prompt_text of the answer-yes item of each pair_id", recipe_w, "post hoc", n=957)
    add("bench.yesno.twins.words_false.mean", float(wf.mean()), "%s: Yes/No twin pairs, mean words of the false claim"
        % BENCH, "prompt_text of the answer-no item of each pair_id", recipe_w, "post hoc", n=957)
    add("bench.yesno.twins.diff_words_true_false.mean", bd["point"], "%s: Yes/No twin pairs, mean words of the true "
        "claim minus the false claim" % BENCH, "prompt_text per pair_id", recipe_w + "; paired per pair; 95 % CI: "
        "1,000 resamples of clips, seed 0 (eval_typed.boot_diff)", "post hoc", n=957, ci95=bd["ci95"],
        ci_unit="clip", note="%d clips" % len(set(pclip)))
    for name, cnt, what in (("true_longer", int((d > 0).sum()), "the true claim is longer"),
                            ("true_equal", int((d == 0).sum()), "both claims have the same number of words"),
                            ("true_shorter", int((d < 0).sum()), "the true claim is shorter")):
        add("bench.yesno.twins.%s.n_pairs" % name, cnt, "%s: Yes/No twin pairs where %s" % (BENCH, what),
            "prompt_text per pair_id", recipe_w, "post hoc", n=957)
    lines.append("word parity Yes/No: true %.3f, false %.3f, diff %+.4f [%+.4f, %+.4f]; longer/equal/shorter %d/%d/%d" % (
        wt.mean(), wf.mean(), bd["point"], bd["ci95"][0], bd["ci95"][1], (d > 0).sum(), (d == 0).sum(), (d < 0).sum()))
    ch = [it for it in items if it["primitive"] == "choice"]
    pc.require(len(ch) == hv("bench.items.choice") == 1507 and all(sorted(it["options"]) == list("ABCD") for it in ch),
               "Choice items")
    W = np.array([[words(it["options"][L]) for L in "ABCD"] for it in ch], dtype=np.float64)
    ans = np.array(["ABCD".index(it["answer"]) for it in ch])
    lo = longest_option_stats(W, ans)
    wc = W[np.arange(len(ans)), ans]
    wd = W[np.arange(4)[None, :] != ans[:, None]]
    recipe_o = "words = len(text.split()) of each option text"
    add("bench.choice.words_correct.mean", float(wc.mean()), "%s: Choice, mean words of the correct option" % BENCH,
        "options[answer]", recipe_o, "post hoc", n=1507)
    add("bench.choice.words_distractor.mean", float(wd.mean()), "%s: Choice, mean words of a distractor option" %
        BENCH, "the three options other than answer", recipe_o + "; mean over all 4,521 distractors", "post hoc",
        n=int(wd.size))
    add("bench.choice.correct_longest.share", lo["strict_longest"] / 1507.0, "%s: Choice items whose correct option "
        "is strictly the longest" % BENCH, "options, answer", recipe_o + "; strictly more words than each "
        "distractor (chance 1/4 when the four lengths are distinct)", "post hoc", n=1507, k=lo["strict_longest"])
    add("bench.choice.correct_shortest.share", lo["strict_shortest"] / 1507.0, "%s: Choice items whose correct "
        "option is strictly the shortest" % BENCH, "options, answer", recipe_o + "; strictly fewer words than each "
        "distractor", "post hoc", n=1507, k=lo["strict_shortest"])
    add("bench.choice.longest_rule.accuracy", lo["rule_right"] / 1507.0, "%s: Choice, accuracy of the rule \"pick the "
        "longest option\"" % BENCH, "options, answer", recipe_o + "; the option with the most words, a tie to the "
        "later option (eval_typed.decisions, the benchmark's decision rule)", "post hoc", n=1507, k=lo["rule_right"],
        note="%d items have a tied longest option; a uniform random tie-break would be right on %.2f items in "
             "expectation (%.4f)" % (lo["items_with_tied_longest"], lo["random_tiebreak_expected_right"],
                                     lo["random_tiebreak_expected_right"] / 1507))
    lines.append("word parity Choice: correct %.3f, distractor %.3f, strictly longest %d, strictly shortest %d, rule "
                 "%d/1507 (random tie-break %.2f)" % (wc.mean(), wd.mean(), lo["strict_longest"],
                                                      lo["strict_shortest"], lo["rule_right"],
                                                      lo["random_tiebreak_expected_right"]))

    # ------------------------------------------------------------------ annotation cohorts
    coh = collections.Counter((it["brief_version"], PRIM[it["primitive"]]) for it in items)
    ops = collections.Counter((it["brief_version"], it["operator"]) for it in items)
    pc.require(set(it["brief_version"] for it in items) == set(COHORTS) and
               set(it["operator"] for it in items) == set(OPERATORS), "cohorts / operators")
    for b in COHORTS:
        tot = sum(coh[(b, s)] for s in PRIM.values())
        pc.require(tot == hv("bench.brief_%s.n_items" % b), "brief %s: %d items" % (b, tot))
        for s in PRIM.values():
            add("bench.brief_%s.%s.n_items" % (b, s), coh[(b, s)], "%s: %s items written under brief %s" % (
                BENCH, STRUCT_TERM[s], b), "brief_version, primitive", "count", "config")
        for o in OPERATORS:
            add("bench.brief_%s.op_%s.share" % (b, o), ops[(b, o)] / float(tot), "%s: share of the brief %s items "
                "with operator %s" % (BENCH, b, o), "brief_version, operator", "items of the cohort with the "
                "operator / items of the cohort (all structures)", "config", n=tot, k=ops[(b, o)])
    for o in OPERATORS:
        pc.require(sum(ops[(b, o)] for b in COHORTS) == hv("bench.items.op_%s.n_items" % o), "operator %s" % o)
    dch, pch = bc.load_preds("choice")
    i0 = np.where(dch["view"] == "none")[0]
    y0 = np.asarray(dch["label"], dtype=int)[i0]
    raw_ok = et.row_scores(pch["raw"][i0], y0, "choice")["correct"] == 1
    e2_ok = et.row_scores(pch["E2_s3"][i0], y0, "choice")["correct"] == 1
    rel = {it["item_id"]: it for it in items}
    iid = dch["item_id"][i0].tolist()
    pc.require(len(iid) == 1507 and int(raw_ok.sum()) == hv("bench.choice.textsolvable_raw.n_items") and
               int((raw_ok & e2_ok).sum()) == hv("bench.choice.textsolvable_strict.n_items"),
               "text-solvable flags: %d / %d" % (raw_ok.sum(), (raw_ok & e2_ok).sum()))
    flags = {"raw": raw_ok, "strict": raw_ok & e2_ok}
    tsids, expect = [], {}
    for name, fl in flags.items():
        for key, gname in (("operator", "operator"), ("brief_version", "brief")):
            for g in sorted({rel[i][key] for i in iid}):
                cid = "bench.choice.textsolvable_%s.%s_%s.share" % (name, gname, g.lower())
                m = np.array([rel[i][key] == g for i in iid])
                tsids.append(cid)
                expect[cid] = (int(fl[m].sum()), int(m.sum()))
    ts, tlines = pc.promote(tsids, grid, held)
    for e in ts:
        pc.require((e["k"], e["n"]) == expect[e["id"]], "%s: grid %s/%s vs recomputed %s" % (
            e["id"], e["k"], e["n"], expect[e["id"]]))
    E += ts
    lines += ["text-solvable: " + x for x in tlines]
    src_pred = "film15_eval/results/preds_choice.npz"
    for b in COHORTS:
        m = np.array([rel[i]["brief_version"] == b for i in iid])
        k, n = int(raw_ok[m].sum()), int(m.sum())
        cell = "bench.choice.textsolvable_raw.brief_%s.share" % b
        pc.require((k, n) == expect[cell], "0f accuracy %s" % b)
        add("bench.choice.direct.f0.brief_%s.accuracy" % b, k / float(n), "direct readout, Choice, %s, 0f, items "
            "written under brief %s, accuracy" % (BENCH, b), "p__raw; view none; brief_version of the item",
            "share of the cohort's 0f rows whose decision (eval_typed.decisions) is the label", "post hoc", n=n, k=k,
            source=src_pred, note="the same count as %s (text-solvable, raw flag)" % cell)
        lines.append("cohort %s: Choice 0f direct accuracy %d/%d = %.4f" % (b, k, n, k / float(n)))

    # ------------------------------------------------------------------ ECE binning flip
    table = {}
    for s in ("yesno", "choice", "score"):
        for c in FLIP_CELLS:
            vals = {}
            for v in FLIP_VARIANTS:
                a, b = ("bench.%s.%s.%s.ece" % (s, v, c), "bench.%s.%s.%s.ece_em" % (s, v, c))
                ea = held[a][1] if a in held else grid.get(a)
                eb_ = held[b][1] if b in held else grid.get(b)
                pc.require(ea is not None and eb_ is not None, "ECE cells %s / %s missing" % (a, b))
                vals[v] = (ea["value"], eb_["value"])
            table[(s, c)] = vals
    flips, ties, ncmp = ece_flips(table, FLIP_VARIANTS)
    pc.require(ncmp == 3 * len(FLIP_CELLS) * 15, "flip comparisons %d" % ncmp)
    desc = lambda f: "%s %s: %s vs %s (ece %.4f vs %.4f, ece_em %.4f vs %.4f)" % (  # noqa: E731
        f[0], f[1], f[2], f[3], table[f[:2]][f[2]][0], table[f[:2]][f[3]][0], table[f[:2]][f[2]][1],
        table[f[:2]][f[3]][1])
    add("bench.ece_flip.n_pairs", len(flips), "%s: variant pairs whose order flips between the equal-width and the "
        "equal-mass ECE" % BENCH, "bench.<s>.<v>.<cell>.ece and .ece_em (grids and numbers files)",
        "for each structure, cell (f0, f4, f8, f16, f30, pool016) and pair of the variants direct, 1-Temp, Head A, "
        "Head D, KL-LoRA, matched Head D: sign(ece_a - ece_b) != sign(ece_em_a - ece_em_b), both nonzero",
        "post hoc", n=ncmp, source="out/bench_tables_grid.json, out/bench_checks_grid.json, out/*_numbers.json",
        note="flips: %s; ties (not counted): %s" % ("; ".join(desc(f) for f in flips) or "none",
                                                  "; ".join(desc(f) for f in ties) or "none"))
    lines.append("ECE flip: %d of %d pairs flip (%s); %d ties" % (len(flips), ncmp, "; ".join(desc(f) for f in flips),
                                                                 len(ties)))
    fl_ids = []
    for s, c, a, b in flips:
        fl_ids += ["bench.%s.%s.%s.%s" % (s, v, c, m) for v in (a, b) for m in ("ece", "ece_em")]
    fl_ids = list(dict.fromkeys(fl_ids))
    fprom, flines = pc.promote(fl_ids, grid, held)
    E += fprom
    lines += ["flip cells: " + x for x in flines]
    for x in lines:
        pc.log(x)
    for w in pc.write_all(NUMBERS, E, figdata=[("span_hist.json", span_fig)]):
        pc.log("wrote %s" % vc.rel(w))
    pc.log("dataset_audit: %d entries (%d promoted)" % (len(E), len(ts) + len(fprom)))


if __name__ == "__main__":
    pc.run_main(main)
