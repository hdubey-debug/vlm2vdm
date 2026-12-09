"""Data of Experiment 2 (SPEC_EXP2 §1): the E2 split of the NExT-QA val videos, the Choice/Noul items of every val
question, and the role files (training pools, validation panel, step-3 rows, final-evaluation rows, caption videos).

  /usr/bin/python3 build_items_exp2.py [--overwrite]

Everything is read from disk: NExT-QA val.csv, the item files and data/skipped.jsonl of ../vcdm_typed (imported
read-only, never edited). No frame is decoded: every item points at an existing 16-frame cache, checked here.

Rules (no RNG state anywhere; u, h and c are functions of an id alone):
  split      u(video) = int(sha256("exp2|val|<video_id>").hexdigest()[:16], 16) / 2^64 over the 570 val videos;
             E2-train if u < 0.70, else E2-holdout. data/split_exp2.json maps video -> side.
  items      Choice: every question of val.csv, item_id nextqa_choice_<video>_<qid>, built with build_items'
             own constructors (choice_item: display permutation build_items.display_perm(item_id, 5)). Noul: from
             every question 1 true + 1 false claim (_true/_false, prompt_kind qa; false option =
             build_items.distractor_index with salt "vcdm1"). Frames: the question video's existing cache
             (decode_frames.cache_path("nextqa", video)). Wherever an item exists in Experiment 1
             (items_{choice,noul}_nextqa_val.jsonl) the line built here is byte-identical to Experiment 1's.
             Items of build_items.EXCLUDED_VIDEOS and of vcdm_typed data/skipped.jsonl are dropped everywhere.
  roles      h(item_id) = int(sha256("exp2|role|<item_id>").hexdigest()[:16], 16) / 2^64.
             train   (E2-train) Choice = every question on an E2-train video; Noul = their claims; Score =
                     pool "lsvq" (items_score_lsvq_train) and pool "nextqa" (items_score_nextqa_train + the
                     items_score_nextqa_val items on E2-train videos). Views: the 10 grid views.
             step3   (E2-holdout) Choice and Noul = the Experiment 1 val items on E2-holdout videos; Score = LSVQ
                     val items with h < 0.5 + NExT-QA val counts on E2-holdout videos with h < 0.5; 10 grid views.
             panel   (E2-holdout) Choice = the 200 lowest-h Choice items of E2-holdout questions that are not
                     Experiment 1 val items; Noul = the 200 lowest-h claims of those questions; Score = LSVQ val
                     items with h >= 0.5 + NExT-QA val counts on E2-holdout videos with h >= 0.5. Within a type,
                     rank r = 0, 1, ... by (h, item_id); the item of rank r gets the grid views GRID[r mod 10],
                     GRID[(r+3) mod 10], GRID[(r+6) mod 10] (GRID = views_grid.GRID_VIEWS, SPEC §3 order).
             final   every test and transfer item of vcdm_typed x its 14 views (views_grid.item_views), then the
                     step-3 items x their 10 grid views. The only role that holds test/transfer items.
             caption the 100 E2-holdout videos with the lowest c(video) = int(sha256("exp2|caption|<video_id>")
                     .hexdigest()[:16], 16) / 2^64, captioned at full_d by the drift monitor (SPEC_EXP2 §4 says
                     "100 E2-holdout videos" without naming them; this hash rule is this builder's choice).
Outputs (data/, written atomically; a different existing file is not replaced without --overwrite):
  split_exp2.json, items_exp2_choice_nextqa_val.jsonl, items_exp2_noul_nextqa_val.jsonl,
  role_{train,panel,step3,final}_exp2.jsonl (one line per item: role, type, dataset, pool, item_id, items_file,
  views, h, rank, part, and the full SPEC §1 item), role_caption_exp2.json, manifest_exp2.json.
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import sys
import time

sys.dont_write_bytecode = True          # never write bytecode into ../vcdm_typed or ../vlm2vcdm
PKG_DIR = os.path.dirname(os.path.abspath(__file__))
SEMESTER_DIR = os.path.dirname(PKG_DIR)
TYPED_DIR = os.path.join(SEMESTER_DIR, "vcdm_typed")
if TYPED_DIR not in sys.path:
    sys.path.append(TYPED_DIR)
import build_items as bi  # noqa: E402  (vcdm_typed, read-only)
import decode_frames as df  # noqa: E402
import views_grid  # noqa: E402

DATA_DIR = os.path.join(PKG_DIR, "data")
TYPED_DATA = os.path.join(TYPED_DIR, "data")
VAL_CSV = bi.TRAIN_ROOT + "/nextqa_train/annotations/val.csv"
TEST_CSV = bi.TRAIN_ROOT + "/nextqa_train/annotations/test.csv"
SPEC_PATH = os.path.join(PKG_DIR, "SPEC_EXP2.md")
TRAIN_SHARE = 0.70
PANEL_N = {"choice": 200, "noul": 200}
SCORE_STEP3_H = 0.5
N_CAPTION_VIDEOS = 100
GRID = tuple(v for v, _, _ in views_grid.GRID_VIEWS)
GRID_NAMES = list(GRID)
SIDES = ("train", "holdout")
ROLES = ("train", "panel", "step3", "final")
# Experiment 1 item files read here (stem -> role in this experiment)
TYPED_SCORE_TRAIN = ("items_score_lsvq_train", "items_score_nextqa_train")
TYPED_SCORE_VAL = ("items_score_lsvq_val", "items_score_nextqa_val")
TYPED_VAL_QA = ("items_choice_nextqa_val", "items_noul_nextqa_val")
TYPED_FINAL = ("items_choice_nextqa_test", "items_choice_perception_test_transfer", "items_noul_nextqa_test",
               "items_noul_videocon_transfer", "items_score_lsvq_test", "items_score_nextqa_test",
               "items_score_perception_test_test")
NEW_CHOICE = "items_exp2_choice_nextqa_val"
NEW_NOUL = "items_exp2_noul_nextqa_val"


# ---------------------------------------------------------------- hashes

def unit_hash(text):
    """int(sha256(text).hexdigest()[:16], 16) / 2^64, in [0, 1)."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16) / float(2 ** 64)


def side_of(video_id):
    return "train" if unit_hash("exp2|val|%s" % video_id) < TRAIN_SHARE else "holdout"


def role_h(item_id):
    return unit_hash("exp2|role|%s" % item_id)


def caption_c(video_id):
    return unit_hash("exp2|caption|%s" % video_id)


def panel_views(rank):
    """SPEC_EXP2 §1: the item of rank r gets GRID[r mod 10], GRID[(r+3) mod 10], GRID[(r+6) mod 10]."""
    return [GRID[(rank + d) % len(GRID)] for d in (0, 3, 6)]


# ---------------------------------------------------------------- reading

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def typed_items(stem):
    return read_jsonl(os.path.join(TYPED_DATA, stem + ".jsonl"))


def read_val_rows(path=VAL_CSV):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    pool, dup = bi.unambiguous(rows)
    if dup:
        raise ValueError("val.csv names %s twice" % dup[:3])
    return pool


def test_videos(path=TEST_CSV):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["video"] for r in csv.DictReader(f)}


def dropped_ids_and_keys():
    """(item ids listed in vcdm_typed data/skipped.jsonl, video keys of build_items.EXCLUDED_VIDEOS)."""
    skipped = read_jsonl(os.path.join(TYPED_DATA, "skipped.jsonl"))
    return {s["item_id"] for s in skipped}, set(bi.EXCLUDED_VIDEOS)


# ---------------------------------------------------------------- items (build_items rules)

def question_items(r, split="val"):
    """(Choice item, [true claim, false claim]) of one NExT-QA question, exactly as build_items.build_all's
    question_items builds them (same constructors, arguments and source fields)."""
    sid, v = bi.nextqa_sid(r), r["video"]
    opts, answer = [r["a%d" % k] for k in range(bi.N_NEXTQA_OPTIONS)], int(r["answer"])
    fp = df.cache_path("nextqa", v)
    ch = bi.choice_item("nextqa_choice_" + sid, "nextqa", split, v, fp, r["question"], opts, answer,
                        {"qtype": r["type"], "qid": int(r["qid"])})
    k_no = bi.distractor_index(sid, opts, answer, salt=bi.SALT)
    claims = [bi.noul_qa_item("nextqa_noul_%s_%s" % (sid, sfx), "nextqa", split, v, fp, r["question"], opts[k], label,
                              {"answer_orig": answer, "option_index": k, "qtype": r["type"], "qid": int(r["qid"])})
              for k, label, sfx in ((answer, 1, "true"), (k_no, 0, "false"))]
    for it in [ch] + claims:
        bi.validate_item(it)
    return ch, claims


def keep_item(it, dropped_ids, excluded_keys):
    return it["item_id"] not in dropped_ids and "%s/%s" % (it["dataset"], it["video_id"]) not in excluded_keys


def check_caches(items):
    missing = sorted({it["frames_path"] for it in items
                      if not (os.path.exists(it["frames_path"]) and os.path.exists(df.meta_path(it["frames_path"])))})
    if missing:
        raise RuntimeError("%d frame cache(s) missing (no new decoding in Experiment 2), e.g. %s" % (
            len(missing), missing[0]))


# ---------------------------------------------------------------- build

def role_line(role, it, items_file, views, h=None, rank=None, pool=None, part=None):
    return {"role": role, "type": it["type"], "dataset": it["dataset"], "pool": pool, "item_id": it["item_id"],
            "items_file": items_file, "views": list(views), "h": h, "rank": rank, "part": part, "item": it}


def build():
    """Everything in memory: (split, {new stem: items}, {role: lines}, caption videos, report)."""
    dropped_ids, excluded_keys = dropped_ids_and_keys()
    keep = lambda it: keep_item(it, dropped_ids, excluded_keys)  # noqa: E731
    rows = read_val_rows()
    videos = sorted({r["video"] for r in rows})
    split = {v: side_of(v) for v in videos}

    choice, noul = [], []
    for r in rows:
        ch, claims = question_items(r)
        choice.append(ch)
        noul.extend(claims)
    choice = sorted((it for it in choice if keep(it)), key=lambda it: it["item_id"])
    noul = sorted((it for it in noul if keep(it)), key=lambda it: it["item_id"])
    new_files = {NEW_CHOICE: choice, NEW_NOUL: noul}
    new_rel = {stem: "vcdm_lora/data/%s.jsonl" % stem for stem in new_files}
    typed_rel = lambda stem: "vcdm_typed/data/%s.jsonl" % stem  # noqa: E731

    exp1_val = {stem: [it for it in typed_items(stem) if keep(it)] for stem in TYPED_VAL_QA}
    exp1_ids = {it["item_id"] for items in exp1_val.values() for it in items}
    exp1_qid = {(it["video_id"], it["source"]["qid"]) for it in exp1_val["items_choice_nextqa_val"]}

    roles = {r: [] for r in ROLES}
    # train
    for stem, items in ((NEW_CHOICE, choice), (NEW_NOUL, noul)):
        for it in items:
            if split[it["video_id"]] == "train":
                roles["train"].append(role_line("train", it, new_rel[stem], GRID, pool=it["type"]))
    for stem in TYPED_SCORE_TRAIN:
        for it in typed_items(stem):
            if keep(it):
                roles["train"].append(role_line("train", it, typed_rel(stem), GRID, pool=it["dataset"]))
    score_val = {stem: [it for it in typed_items(stem) if keep(it)] for stem in TYPED_SCORE_VAL}
    for it in score_val["items_score_nextqa_val"]:
        if split[it["video_id"]] == "train":
            roles["train"].append(role_line("train", it, typed_rel("items_score_nextqa_val"), GRID, pool="nextqa"))

    # step 3 (E2-holdout)
    for stem in TYPED_VAL_QA:
        for it in exp1_val[stem]:
            if split[it["video_id"]] == "holdout":
                roles["step3"].append(role_line("step3", it, typed_rel(stem), GRID))
    score_holdout = [(stem, it) for stem in TYPED_SCORE_VAL for it in score_val[stem]
                     if it["dataset"] == "lsvq" or split[it["video_id"]] == "holdout"]
    for stem, it in score_holdout:
        hh = role_h(it["item_id"])
        if hh < SCORE_STEP3_H:
            roles["step3"].append(role_line("step3", it, typed_rel(stem), GRID, h=hh))

    # panel (E2-holdout, not Experiment 1 val items)
    cand = {"choice": [], "noul": [], "score": []}
    for stem, items in ((NEW_CHOICE, choice), (NEW_NOUL, noul)):
        for it in items:
            if split[it["video_id"]] == "holdout" and (it["video_id"], it["source"]["qid"]) not in exp1_qid:
                if it["item_id"] in exp1_ids:
                    raise RuntimeError("%s is an Experiment 1 val item but its question is not" % it["item_id"])
                cand[it["type"]].append((role_h(it["item_id"]), it["item_id"], stem, it))
    for stem, it in score_holdout:
        hh = role_h(it["item_id"])
        if hh >= SCORE_STEP3_H:
            cand["score"].append((hh, it["item_id"], stem, it))
    for typ in ("noul", "choice", "score"):
        ranked = sorted(cand[typ], key=lambda x: (x[0], x[1]))
        if typ in PANEL_N:
            if len(ranked) < PANEL_N[typ]:
                raise RuntimeError("only %d %s panel candidates" % (len(ranked), typ))
            ranked = ranked[:PANEL_N[typ]]
        for rank, (hh, _, stem, it) in enumerate(ranked):
            rel = new_rel[stem] if stem in new_rel else typed_rel(stem)
            roles["panel"].append(role_line("panel", it, rel, panel_views(rank), h=hh, rank=rank))

    # final evaluation rows: test/transfer x 14 views, then step-3 x 10 views
    for stem in TYPED_FINAL:
        for it in typed_items(stem):
            if keep(it):
                if it["split"] not in views_grid.TEST_SPLITS:
                    raise RuntimeError("%s in %s has split %r" % (it["item_id"], stem, it["split"]))
                roles["final"].append(role_line("final", it, typed_rel(stem), [v["view"] for v in views_grid.item_views(it)],
                                                part="test"))
    for line in roles["step3"]:
        roles["final"].append(role_line("final", line["item"], line["items_file"],
                                        [v["view"] for v in views_grid.item_views(line["item"])], h=line["h"],
                                        part="step3"))

    holdout_videos = sorted((v for v in videos if split[v] == "holdout"), key=lambda v: (caption_c(v), v))
    captions = [{"video_id": v, "frames_path": df.cache_path("nextqa", v), "c": caption_c(v)}
                for v in holdout_videos[:N_CAPTION_VIDEOS]]

    for r in ROLES:
        roles[r].sort(key=lambda x: (x["type"], x["dataset"], x["item_id"]) if r != "panel"
                      else (x["type"], x["rank"]))
        ids = collections.Counter(x["item_id"] for x in roles[r])
        dup = [i for i, n in ids.items() if n > 1]
        if dup:
            raise RuntimeError("role %s lists %s twice" % (r, dup[:3]))
    check_caches([x["item"] for r in ROLES for x in roles[r]] + [{"frames_path": c["frames_path"]} for c in captions])
    report = counts(split, new_files, roles, captions, exp1_ids)
    return split, new_files, roles, captions, report


def counts(split, new_files, roles, captions, exp1_ids):
    side_items = collections.defaultdict(collections.Counter)
    for stem, items in new_files.items():
        for it in items:
            side_items[it["type"]][split[it["video_id"]]] += 1
    role_counts = {}
    for r in ROLES:
        c = collections.Counter("%s/%s" % (x["type"], x["dataset"]) for x in roles[r])
        rows = collections.Counter("%s/%s" % (x["type"], x["dataset"]) for x in roles[r] for _ in x["views"])
        role_counts[r] = {"items": dict(sorted(c.items())), "rows": dict(sorted(rows.items())),
                          "total_items": sum(c.values()), "total_rows": sum(rows.values())}
    role_counts["train"]["score_pools"] = dict(sorted(collections.Counter(
        x["pool"] for x in roles["train"] if x["type"] == "score").items()))
    role_counts["final"]["parts"] = dict(sorted(collections.Counter(x["part"] for x in roles["final"]).items()))
    return {"videos": dict(collections.Counter(split.values())), "val_videos": len(split),
            "questions": {s: sum(1 for it in new_files[NEW_CHOICE] if split[it["video_id"]] == s) for s in SIDES},
            "new_items_per_type_side": {t: dict(c) for t, c in sorted(side_items.items())},
            "exp1_val_items": len(exp1_ids), "roles": role_counts, "caption_videos": len(captions)}


# ---------------------------------------------------------------- output

def jsonl_bytes(rows):
    return "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8")


def json_bytes(obj):
    return (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode("utf-8")


def outputs(split, new_files, roles, captions, report):
    """{file name: bytes} of every output except the manifest."""
    out = {"split_exp2.json": json_bytes({
        "rule": "u = int(sha256('exp2|val|<video_id>').hexdigest()[:16], 16) / 2^64; E2-train if u < 0.70 else "
                "E2-holdout (SPEC_EXP2 §1)", "counts": dict(sorted(collections.Counter(split.values()).items())),
        "videos": dict(sorted(split.items()))})}
    for stem, items in new_files.items():
        out[stem + ".jsonl"] = jsonl_bytes(items)
    for r in ROLES:
        out["role_%s_exp2.jsonl" % r] = jsonl_bytes(roles[r])
    out["role_caption_exp2.json"] = json_bytes({
        "rule": "the %d E2-holdout videos with the lowest c = int(sha256('exp2|caption|<video_id>').hexdigest()[:16], "
                "16) / 2^64 (builder's choice; SPEC_EXP2 §4 names no videos); view full_d" % N_CAPTION_VIDEOS,
        "videos": captions})
    return out


def write_guarded(path, data, overwrite):
    if os.path.exists(path):
        with open(path, "rb") as f:
            if f.read() == data:
                return "unchanged"
        if not overwrite:
            raise SystemExit("%s exists with different content; rerun with --overwrite if that is intended" % path)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return "written"


def print_counts(report):
    print("videos per side (of %d NExT-QA val videos): %s" % (report["val_videos"], report["videos"]))
    print("questions per side: %s" % report["questions"])
    print("new Choice/Noul items per type and side: %s" % report["new_items_per_type_side"])
    for r in ROLES:
        rc = report["roles"][r]
        print("role %-6s items %6d rows %7d" % (r, rc["total_items"], rc["total_rows"]))
        for k in rc["items"]:
            print("    %-24s items %6d rows %7d" % (k, rc["items"][k], rc["rows"][k]))
    print("train Score pools: %s" % report["roles"]["train"]["score_pools"])
    print("final parts (items): %s" % report["roles"]["final"]["parts"])
    print("caption videos: %d" % report["caption_videos"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    split, new_files, roles, captions, report = build()
    print_counts(report)
    os.makedirs(DATA_DIR, exist_ok=True)
    files = outputs(split, new_files, roles, captions, report)
    for name in sorted(files):
        print("data/%s: %s" % (name, write_guarded(os.path.join(DATA_DIR, name), files[name], args.overwrite)))
    inputs = [VAL_CSV, TEST_CSV, os.path.join(TYPED_DATA, "skipped.jsonl")] + [
        os.path.join(TYPED_DATA, s + ".jsonl") for s in TYPED_VAL_QA + TYPED_SCORE_TRAIN + TYPED_SCORE_VAL + TYPED_FINAL]
    manifest = {"builder": "build_items_exp2.py", "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "spec_sha256": bi.file_sha256(SPEC_PATH), "rules": __doc__, "counts": report,
                "inputs": {os.path.relpath(p, SEMESTER_DIR) if p.startswith(SEMESTER_DIR) else p: bi.file_sha256(p)
                           for p in inputs},
                "outputs": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())}}
    with open(os.path.join(DATA_DIR, "manifest_exp2.json.tmp"), "w") as f:
        json.dump(manifest, f, indent=1)
    os.replace(os.path.join(DATA_DIR, "manifest_exp2.json.tmp"), os.path.join(DATA_DIR, "manifest_exp2.json"))
    print("data/manifest_exp2.json written")


if __name__ == "__main__":
    main()
