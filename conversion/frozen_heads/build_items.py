"""Item files of SPEC §1 for vcdm_typed (with errata E1, E2 and E5; E3 is in decode_frames.py).

  /usr/bin/python3 build_items.py plan    select every item, print the raw-count histograms, write
                                           data/decode_list.jsonl (every video to decode; NExT-QA test videos keep the
                                           Milestone 2 cache)
  bash ops/launch_decode.sh                decode (see decode_frames.py)
  /usr/bin/python3 build_items.py final   select again (deterministic), drop the items of EXCLUDED_VIDEOS (errata E5,
                                           no reselection), keep the items whose cache exists, drop the items of videos
                                           that failed or have fewer than 16 frames, list every dropped item with its
                                           reason in data/skipped.jsonl, write data/items_<type>_<dataset>_<split>.jsonl
                                           and data/items_manifest.json. Refuses while any listed video has neither a
                                           cache nor a failure record.

Every choice is the integer value of SHA-256("vcdm1|<role>|<id>") (sha_int): no RNG state, no dependence on the
order of rows in the files. Annotations are read with csv and json only. The rules are in RULES (copied into the
manifest). Item files, the decode list and the manifest are written atomically; an existing item file or decode
list with different content is not replaced without --overwrite.
"""
import argparse
import bisect
import collections
import csv
import hashlib
import itertools
import json
import os
import sys
import time

sys.dont_write_bytecode = True
import decode_frames as df  # noqa: E402

PKG_DIR = df.PKG_DIR
DATA_DIR = os.path.join(PKG_DIR, "data")
SEMESTER_DIR = df.SEMESTER_DIR
TRAIN_ROOT = df.DATA_ROOT + "/vlm2vcdm_train"
SPEC_PATH = os.path.join(PKG_DIR, "SPEC.md")
ERRATA_PATH = os.path.join(PKG_DIR, "SPEC_ERRATA.md")
MANIFEST = os.path.join(DATA_DIR, "items_manifest.json")
SKIPPED = os.path.join(DATA_DIR, "skipped.jsonl")
SALT = "vcdm1"
sha_int = df.sha_int

TYPES = ("noul", "choice", "score")
DATASETS = df.DATASETS
SPLITS = ("train", "val", "test", "transfer")
TYPE_DATASETS = {"noul": ("nextqa", "videocon"), "choice": ("nextqa", "perception_test"),
                 "score": ("nextqa", "perception_test", "lsvq")}
TRANSFER = (("noul", "videocon"), ("choice", "perception_test"))
FIELDS = ("item_id", "type", "dataset", "split", "video_id", "group", "frames_path", "prompt_kind", "question",
          "proposed", "claim", "options", "rubric", "scale", "candidates", "label", "source")
LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H"]
NOUL_CANDIDATES = ["No", "Yes"]
COUNT_SCALE = ["0", "1", "2", "3", "4"]
COUNT_RUBRIC_SUFFIX = "\nScale: 0, 1, 2, 3, 4 (4 means four or more)."
LSVQ_SCALE = ["1", "2", "3", "4", "5"]
LSVQ_RUBRIC = "Rate the visual quality of this video.\nScale: 1 = bad, 2 = poor, 3 = fair, 4 = good, 5 = excellent."
N_NEXTQA_OPTIONS = 5
N_TRAIN_CHOICE, N_TRAIN_NOUL = 3000, 2000
# Videos whose items are dropped at the final stage, after selection (no reselection): video key -> reason.
EXCLUDED_VIDEOS = {
    "nextqa/7001183247": "errata E5: the mirror file is truncated (178 frames, 5.94 s, 640x360; train.csv: 2,697 frames, "
                         "640x480), so the question may concern content the file lacks; dropped at the final stage, "
                         "no reselection",
}
DECODE_DROP_REASON = {"short": "fewer than 16 decodable frames (SPEC §2)", "failed": "decoding failed (SPEC §2)"}
N_PTEST_CHOICE, N_VIDEOCON = 600, 600
N_LSVQ_TRAIN, N_LSVQ_VAL, N_LSVQ_TEST = 2000, 600, 1000
PTEST_VAL_PERCENT = 40
NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
NUMBER_WORDS.update({w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())})

RULES = {
    "hash": "sha_int(*parts) = int(SHA-256('|'.join(parts)).hexdigest(), 16) with parts ('vcdm1', role, id); "
            "'first n by hash' = the n smallest values",
    "nextqa_test": "the 600 questions behind ../vlm2vcdm/data/claims_nextqa_fresh.jsonl. Choice = those questions with "
                   "their test.csv options. Noul = the 1,200 Milestone 2 claims unchanged (question, proposed, label, "
                   "video, frames_path); item_id nextqa_noul_<video>_<qid>_true|_false; the Milestone 2 claim id in "
                   "source.claim_id, the only items that carry one (errata E2: seed_id = source.claim_id or item_id). "
                   "Frames: the existing 06-datasets/nextqa/frames16 cache",
    "nextqa_train": "pool = train.csv rows whose (video, qid) names one question (the pair 3617262562/2 names two "
                    "different questions; both rows are dropped). Quotas = 3,000 x each type's share of the pool, largest "
                    "remainder (ties by type name). One pass over the pool in order of sha_int('vcdm1','question',"
                    "'<video>_<qid>'): a question is taken if its video is still unused and its type's quota is not full; "
                    "exactly 3,000 questions, every quota met -> Choice. Noul = the first 2,000 of them by "
                    "sha_int('vcdm1','noul','<video>_<qid>'), 1 true + 1 false claim each",
    "nextqa_val": "errata E1: every val video, one question each, the one with the smallest sha_int('vcdm1','question',"
                  "'<video>_<qid>') -> 570 Choice + 1,140 Noul",
    "nextqa_noul_false_option": "rule of make_claims_nextqa_fresh.py with salt 'vcdm1': wrong = the options other than the "
                                "answer whose text (case and outer space ignored) differs from the answer's; false "
                                "option = wrong[sha_int('vcdm1','distractor','<video>_<qid>') mod len(wrong)]",
    "choice_display": "perm = itertools.permutations(range(K)) (lexicographic) at index sha_int('vcdm1','perm',item_id) "
                      "mod K!; options[j] = original option perm[j]; label = perm.index(answer_orig); candidates = the "
                      "first K letters; source = {answer_orig, perm, ...}",
    "count_items": "NExT-QA: type DC and all five options numbers; Perception Test: question text starting with 'How many' "
                   "(case-insensitive) and all options numbers. A number = ASCII digits or one English number word "
                   "(zero..nineteen, twenty..ninety by tens), case and outer space ignored; any other option (twice, "
                   "thrice, kitchen, 'less than 2', '4 or more', ...) makes the question ineligible. label = min(count, 4), "
                   "source.count = the raw count; rubric = question + '\\nScale: 0, 1, 2, 3, 4 (4 means four or more).'; "
                   "question = null. Splits: NExT-QA by its csv; Perception Test train -> train, valid -> "
                   "ptest_valid_part(video)",
    "ptest_valid_split": "ptest_valid_part(video_id) = 'val' if sha_int('vcdm1','ptest_split',video_id) mod 100 < 40 "
                         "else 'test'; a function of the video id alone, used by the count items and the Choice transfer",
    "ptest_choice_transfer": "questions of valid videos in the 'test' part that are not count items, ordered by "
                             "sha_int('vcdm1','ptest_choice','<video>_<id>'); the first 600; options as given (3), "
                             "display permutation as in choice_display",
    "lsvq": "rows ordered by sha_int('vcdm1','lsvq',name); train = the first 2,000 with is_test FALSE; val = the first 600 "
            "with is_test TRUE, test = the next 1,000. Levels: 5 equal-width MOS intervals between the min and max MOS "
            "of ALL is_test FALSE rows; level = 1 + the number of inner edges <= MOS (a MOS on an edge goes to the upper "
            "level; outside the range clipped to 1 or 5); label = level - 1; video_id = name with / replaced by __",
    "videocon": "rows (0-based data row index in videocon_llm_entailment.csv) with split == 'train', source in "
                "{msr-vtt, vatex} and the video file present, ordered by sha_int('vcdm1','videocon',row); the first 600; "
                "claim = caption (label 1) and neg_caption (label 0); source keeps misalignment",
    "perception_test_cut": "cut map value -1 = no cut; otherwise only frames [0, cut) are sampled; cache meta per errata E3",
    "text": "question, option and caption texts are kept exactly as in the source files (some NExT-QA texts have outer "
            "spaces, as in Milestone 2)",
    "exclusions": "errata E5: at the final stage every item of a video in EXCLUDED_VIDEOS is dropped (no reselection) and "
                  "recorded in data/skipped.jsonl with the reason: nextqa/7001183247 (truncated mirror file) -> "
                  "nextqa_choice_7001183247_4, nextqa_noul_7001183247_4_true, nextqa_noul_7001183247_4_false",
    "drops": "after decoding, items whose video failed or gave fewer than 16 frame indices are dropped (no back-fill); "
             "data/skipped.jsonl has one line per dropped item with its status (excluded, short, failed) and reason",
}


# ---------------------------------------------------------------- rules

def parse_count(text):
    """ASCII digits or one English number word (case and outer space ignored) -> int; anything else -> None."""
    t = str(text).strip().lower()
    if t.isdigit() and t.isascii():
        return int(t)
    return NUMBER_WORDS.get(t)


def nextqa_count_value(row):
    if row["type"] != "DC":
        return None
    values = [parse_count(row["a%d" % k]) for k in range(N_NEXTQA_OPTIONS)]
    return None if None in values else values[int(row["answer"])]


def ptest_count_value(q):
    if not q["question"].lower().startswith("how many"):
        return None
    values = [parse_count(o) for o in q["options"]]
    return None if None in values else values[q["answer_id"]]


def display_perm(item_id, k):
    perms = list(itertools.permutations(range(k)))
    return list(perms[sha_int(SALT, "perm", item_id) % len(perms)])


def ptest_valid_part(video_id):
    return "val" if sha_int(SALT, "ptest_split", video_id) % 100 < PTEST_VAL_PERCENT else "test"


def lsvq_edges(train_mos):
    lo, hi = min(train_mos), max(train_mos)
    width = (hi - lo) / 5.0
    return [lo + i * width for i in range(5)] + [hi]


def lsvq_level(mos, edges):
    return bisect.bisect_right(edges[1:5], mos) + 1


def largest_remainder(counts, total):
    n = sum(counts.values())
    quotas = {t: total * c // n for t, c in counts.items()}
    by_remainder = sorted(counts, key=lambda t: (-(total * counts[t] % n), t))
    for t in by_remainder[:total - sum(quotas.values())]:
        quotas[t] += 1
    return quotas


def _norm(text):
    return str(text).strip().lower()


def distractor_index(sid, options, answer, salt=SALT):
    """The wrong-option rule of make_claims_nextqa_fresh.py (with that script, salt = 'nextqa_fresh_v1')."""
    wrong = [k for k in range(len(options)) if k != answer and _norm(options[k]) != _norm(options[answer])]
    if not wrong:
        raise ValueError("%s: every option has the answer's text; no wrong option" % sid)
    return wrong[sha_int(salt, "distractor", sid) % len(wrong)]


# ---------------------------------------------------------------- items

def file_stem(typ, dataset, split):
    return "items_%s_%s_%s" % (typ, dataset, split)


def _item(item_id, typ, dataset, split, video_id, frames_path, prompt_kind, candidates, label, source,
          question=None, proposed=None, claim=None, options=None, rubric=None, scale=None):
    return {"item_id": item_id, "type": typ, "dataset": dataset, "split": split, "video_id": str(video_id),
            "group": str(video_id), "frames_path": frames_path, "prompt_kind": prompt_kind, "question": question,
            "proposed": proposed, "claim": claim, "options": options, "rubric": rubric, "scale": scale,
            "candidates": candidates, "label": label, "source": source}


def choice_item(item_id, dataset, split, video_id, frames_path, question, options, answer, extra):
    if not 0 <= answer < len(options):
        raise ValueError("%s: answer %r outside 0..%d" % (item_id, answer, len(options) - 1))
    perm = display_perm(item_id, len(options))
    source = {"answer_orig": answer, "perm": perm}
    source.update(extra)
    return _item(item_id, "choice", dataset, split, video_id, frames_path, "choice", LETTERS[:len(options)],
                 perm.index(answer), source, question=question, options=[options[p] for p in perm])


def count_item(item_id, dataset, split, video_id, frames_path, question, count, extra):
    source = {"count": count}
    source.update(extra)
    return _item(item_id, "score", dataset, split, video_id, frames_path, "score", list(COUNT_SCALE), min(count, 4),
                 source, rubric=question + COUNT_RUBRIC_SUFFIX, scale=list(COUNT_SCALE))


def noul_qa_item(item_id, dataset, split, video_id, frames_path, question, proposed, label, source):
    return _item(item_id, "noul", dataset, split, video_id, frames_path, "qa", list(NOUL_CANDIDATES), label, source,
                 question=question, proposed=proposed)


def noul_claim_item(item_id, dataset, split, video_id, frames_path, claim, label, source):
    return _item(item_id, "noul", dataset, split, video_id, frames_path, "claim", list(NOUL_CANDIDATES), label,
                 source, claim=claim)


def lsvq_item(item_id, split, video_id, frames_path, mos, edges, name):
    return _item(item_id, "score", "lsvq", split, video_id, frames_path, "score", list(LSVQ_SCALE),
                 lsvq_level(mos, edges) - 1, {"mos": mos, "name": name}, rubric=LSVQ_RUBRIC, scale=list(LSVQ_SCALE))


def validate_item(it):
    """Raise ValueError unless the item has exactly the §1 fields, filled consistently for its type."""
    iid = it.get("item_id", "?") if isinstance(it, dict) else "?"

    def bad(msg):
        raise ValueError("%s: %s" % (iid, msg))

    if not isinstance(it, dict) or list(it) != list(FIELDS):
        bad("fields must be exactly %s, in that order" % (FIELDS,))
    for k in ("item_id", "video_id", "frames_path"):
        if not isinstance(it[k], str) or not it[k]:
            bad("%s must be a non-empty string" % k)
    t, ds, split, pk = it["type"], it["dataset"], it["split"], it["prompt_kind"]
    if t not in TYPES or ds not in TYPE_DATASETS[t] or split not in SPLITS:
        bad("type/dataset/split %r/%r/%r not allowed" % (t, ds, split))
    if (split == "transfer") != ((t, ds) in TRANSFER):
        bad("split 'transfer' belongs exactly to %s" % (TRANSFER,))
    if it["group"] != it["video_id"]:
        bad("group must equal video_id")
    if not os.path.isabs(it["frames_path"]) or not it["frames_path"].endswith(".npy"):
        bad("frames_path must be an absolute .npy path")
    if not isinstance(it["source"], dict):
        bad("source must be a dict")
    cands, label = it["candidates"], it["label"]
    if not isinstance(cands, list) or not cands or not all(isinstance(c, str) and c for c in cands):
        bad("candidates must be a list of non-empty strings")
    if type(label) is not int or not 0 <= label < len(cands):
        bad("label must be an int index into candidates, got %r" % (label,))
    if t == "noul":
        if cands != NOUL_CANDIDATES:
            bad("Noul candidates are %s" % NOUL_CANDIDATES)
        if pk == "qa":
            need, unused = ("question", "proposed"), ("claim", "options", "rubric", "scale")
        elif pk == "claim":
            need, unused = ("claim",), ("question", "proposed", "options", "rubric", "scale")
        else:
            bad("Noul prompt_kind is qa or claim, got %r" % (pk,))
    elif t == "choice":
        if pk != "choice":
            bad("Choice prompt_kind is choice")
        need, unused = ("question",), ("proposed", "claim", "rubric", "scale")
        opts = it["options"]
        if not isinstance(opts, list) or len(opts) < 2 or not all(isinstance(o, str) and o.strip() for o in opts):
            bad("options must list at least 2 non-empty strings")
        if cands != LETTERS[:len(opts)]:
            bad("Choice candidates are the first %d letters" % len(opts))
        perm, ans = it["source"].get("perm"), it["source"].get("answer_orig")
        if not isinstance(perm, list) or sorted(perm) != list(range(len(opts))) or type(ans) is not int \
                or perm[label] != ans:
            bad("source.perm must be a permutation with perm[label] == source.answer_orig")
    else:
        if pk != "score":
            bad("Score prompt_kind is score")
        need, unused = ("rubric",), ("question", "proposed", "claim", "options")
        if not isinstance(it["scale"], list) or it["scale"] != cands:
            bad("Score candidates must equal scale")
        if "count" not in it["source"] and "mos" not in it["source"]:
            bad("Score source needs count or mos")
    for k in need:
        if not isinstance(it[k], str) or not it[k].strip():
            bad("%s must be a non-empty string" % k)
    for k in unused:
        if it[k] is not None:
            bad("%s must be null for a %s item with prompt_kind %s" % (k, t, pk))


# ---------------------------------------------------------------- sources

def default_paths():
    return {
        "nextqa_ann": TRAIN_ROOT + "/nextqa_train/annotations",
        "nextqa_train_videos": TRAIN_ROOT + "/nextqa_train/videos/NExTVideo",
        "nextqa_valtest_videos": df.DATA_ROOT + "/nextqa/videos/NExTVideo",
        "fresh_claims": os.path.join(SEMESTER_DIR, "vlm2vcdm", "data", "claims_nextqa_fresh.jsonl"),
        "ptest_ann": TRAIN_ROOT + "/perception_test/annotations",
        "ptest_videos": TRAIN_ROOT + "/perception_test/videos",
        "lsvq_labels": TRAIN_ROOT + "/lsvq/labels/labels_train_test.csv",
        "lsvq_videos": TRAIN_ROOT + "/lsvq/videos",
        "videocon_csv": TRAIN_ROOT + "/videocon/annotations/videocon_llm_entailment.csv",
        "msrvtt_videos": TRAIN_ROOT + "/videocon/msrvtt/videos/MSR-VTT/train_val_videos/TrainValVideo",
        "vatex_videos": TRAIN_ROOT + "/videocon/vatex/videos",
    }


def input_files(paths):
    a, p = paths["nextqa_ann"], paths["ptest_ann"]
    return [a + "/train.csv", a + "/val.csv", a + "/test.csv", a + "/map_vid_vidorID.json", paths["fresh_claims"],
            p + "/mc_question_train.json", p + "/mc_question_valid.json", p + "/cut_frame_mapping_train.json",
            p + "/cut_frame_mapping_valid.json", paths["lsvq_labels"], paths["videocon_csv"]]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_sources(paths):
    a, p = paths["nextqa_ann"], paths["ptest_ann"]
    videocon = read_csv(paths["videocon_csv"])
    for i, r in enumerate(videocon):
        r["_row"] = i
    with open(paths["fresh_claims"]) as f:
        fresh = [json.loads(line) for line in f if line.strip()]
    return {
        "paths": dict(paths),
        "nextqa": {"train": read_csv(a + "/train.csv"), "val": read_csv(a + "/val.csv"),
                   "test": read_csv(a + "/test.csv"), "map": read_json(a + "/map_vid_vidorID.json")},
        "fresh_claims": fresh,
        "ptest": {"train": read_json(p + "/mc_question_train.json"), "valid": read_json(p + "/mc_question_valid.json"),
                  "cut_train": read_json(p + "/cut_frame_mapping_train.json"),
                  "cut_valid": read_json(p + "/cut_frame_mapping_valid.json")},
        "lsvq": read_csv(paths["lsvq_labels"]),
        "videocon": videocon,
        "videocon_present": {"msr-vtt": set(os.listdir(paths["msrvtt_videos"])),
                             "vatex": set(os.listdir(paths["vatex_videos"]))},
    }


# ---------------------------------------------------------------- selection

def nextqa_sid(row):
    return "%s_%s" % (row["video"], row["qid"])


def unambiguous(rows):
    """Rows whose (video, qid) names one question, and the sorted pairs that name more than one."""
    c = collections.Counter((r["video"], r["qid"]) for r in rows)
    return [r for r in rows if c[(r["video"], r["qid"])] == 1], sorted(k for k, n in c.items() if n > 1)


def question_order(rows):
    return sorted(rows, key=lambda r: (sha_int(SALT, "question", nextqa_sid(r)), nextqa_sid(r)))


def select_nextqa_train(rows, n_total=N_TRAIN_CHOICE):
    pool, dup = unambiguous(rows)
    share = collections.Counter(r["type"] for r in pool)
    quotas = largest_remainder(share, n_total)
    chosen, used, taken = [], set(), collections.Counter()
    for r in question_order(pool):
        if len(chosen) == n_total:
            break
        if r["video"] in used or taken[r["type"]] >= quotas[r["type"]]:
            continue
        chosen.append(r)
        used.add(r["video"])
        taken[r["type"]] += 1
    if len(chosen) != n_total or any(taken[t] != q for t, q in quotas.items()):
        raise RuntimeError("NExT-QA train: %d questions, quotas %s, taken %s" % (len(chosen), quotas, dict(taken)))
    return chosen, {"pool_questions": len(pool), "ambiguous_pairs_dropped": [list(k) for k in dup],
                    "type_share_of_pool": dict(sorted(share.items())), "quotas": dict(sorted(quotas.items())),
                    "videos": len(used)}


def select_nextqa_val(rows):
    pool, dup = unambiguous(rows)
    first = {}
    for r in question_order(pool):
        first.setdefault(r["video"], r)
    if dup or len(first) != len({r["video"] for r in rows}):
        raise RuntimeError("NExT-QA val: errata E1 needs one question for every val video")
    return sorted(first.values(), key=nextqa_sid), {"videos": len(first), "questions": len(first)}


def _hist(counter):
    return {str(k): n for k, n in sorted(counter.items())}


def build_all(src, frames_root=df.FRAMES_ROOT):
    """Every item of §1 in memory: ({file stem: items sorted by item_id}, {video key: decode entry}, report)."""
    paths, nq, pt = src["paths"], src["nextqa"], src["ptest"]
    files, videos = collections.defaultdict(list), {}
    report = {"counts": {"raw_hist": {"nextqa": {}, "perception_test": {}}, "label_hist": {"nextqa": {},
              "perception_test": {}}, "ineligible_questions": {}, "ineligible_option_strings": {}}}

    def add(item):
        files[file_stem(item["type"], item["dataset"], item["split"])].append(item)

    def video(dataset, video_id, path, cut=None):
        key = "%s/%s" % (dataset, video_id)
        e = {"key": key, "dataset": dataset, "video_id": video_id, "src": path, "cut": cut,
             "npy": df.cache_path(dataset, video_id, frames_root)}
        if videos.setdefault(key, e) != e:
            raise ValueError("%s: two different sources %r and %r" % (key, videos[key], e))
        return e["npy"]

    def nq_frames(split, v):
        if split == "test":
            return os.path.join(df.NEXTQA_TEST_FRAMES, v + ".npy")
        if split == "train":
            return video("nextqa", v, os.path.join(paths["nextqa_train_videos"], nq["map"][v] + ".mp4"))
        return video("nextqa", v, os.path.join(paths["nextqa_valtest_videos"], v + ".mp4"))

    def question_items(r, split, with_noul):
        sid, v = nextqa_sid(r), r["video"]
        opts, answer = [r["a%d" % k] for k in range(N_NEXTQA_OPTIONS)], int(r["answer"])
        fp = nq_frames(split, v)
        add(choice_item("nextqa_choice_" + sid, "nextqa", split, v, fp, r["question"], opts, answer,
                        {"qtype": r["type"], "qid": int(r["qid"])}))
        if with_noul:
            k_no = distractor_index(sid, opts, answer, salt=SALT)
            for k, label, sfx in ((answer, 1, "true"), (k_no, 0, "false")):
                add(noul_qa_item("nextqa_noul_%s_%s" % (sid, sfx), "nextqa", split, v, fp, r["question"], opts[k],
                                 label, {"answer_orig": answer, "option_index": k, "qtype": r["type"],
                                         "qid": int(r["qid"])}))

    # NExT-QA test: the Milestone 2 fresh claims (errata E2) and their 600 questions
    test_pool, test_dup = unambiguous(nq["test"])
    if test_dup:
        raise ValueError("test.csv names %s twice" % test_dup)
    test_rows = {(r["video"], r["qid"]): r for r in test_pool}
    by_question = collections.defaultdict(list)
    for c in src["fresh_claims"]:
        by_question[c["source_id"]].append(c)
    for sid in sorted(by_question):
        v, q = sid.rsplit("_", 1)
        r = test_rows[(v, q)]
        opts, answer = [r["a%d" % k] for k in range(N_NEXTQA_OPTIONS)], int(r["answer"])
        fp = nq_frames("test", v)
        claims = sorted(by_question[sid], key=lambda c: -c["label"])
        if [c["label"] for c in claims] != [1, 0]:
            raise ValueError("%s: expected one true and one false Milestone 2 claim" % sid)
        for c in claims:
            if (c["video_id"], c["question"], c["proposed"], c["frames_path"], c["qtype"]) != (
                    v, r["question"], opts[c["option_index"]], fp, r["type"]) or \
                    (c["label"] == 1) != (c["option_index"] == answer):
                raise ValueError("Milestone 2 claim %s disagrees with test.csv" % c["claim_id"])
            add(noul_qa_item("nextqa_noul_%s_%s" % (sid, "true" if c["label"] == 1 else "false"), "nextqa", "test",
                             v, fp, c["question"], c["proposed"], c["label"],
                             {"claim_id": c["claim_id"], "answer_orig": answer, "option_index": c["option_index"],
                              "qtype": r["type"], "qid": int(q)}))
        add(choice_item("nextqa_choice_" + sid, "nextqa", "test", v, fp, r["question"], opts, answer,
                        {"qtype": r["type"], "qid": int(q)}))
    report["nextqa_test"] = {"questions": len(by_question), "claims": len(src["fresh_claims"])}

    # NExT-QA train and val
    chosen, report["nextqa_train"] = select_nextqa_train(nq["train"])
    noul_sids = set(sorted((nextqa_sid(r) for r in chosen), key=lambda s: (sha_int(SALT, "noul", s), s))[:N_TRAIN_NOUL])
    for r in chosen:
        question_items(r, "train", nextqa_sid(r) in noul_sids)
    val_chosen, report["nextqa_val"] = select_nextqa_val(nq["val"])
    for r in val_chosen:
        question_items(r, "val", True)

    # Score, counts
    counts = report["counts"]
    for split in ("train", "val", "test"):
        hist, ineligible, bad_strings = collections.Counter(), 0, collections.Counter()
        for r in unambiguous(nq[split])[0]:
            if r["type"] != "DC":
                continue
            n = nextqa_count_value(r)
            if n is None:
                ineligible += 1
                bad_strings.update(_norm(r["a%d" % k]) for k in range(N_NEXTQA_OPTIONS)
                                   if parse_count(r["a%d" % k]) is None)
                continue
            hist[n] += 1
            add(count_item("nextqa_count_" + nextqa_sid(r), "nextqa", split, r["video"], nq_frames(split, r["video"]),
                           r["question"], n, {"qtype": "DC", "qid": int(r["qid"])}))
        counts["raw_hist"]["nextqa"][split] = _hist(hist)
        counts["ineligible_questions"]["nextqa_%s" % split] = ineligible
        counts["ineligible_option_strings"]["nextqa_%s" % split] = dict(sorted(bad_strings.items()))

    def pt_frames(split_dir, vid):
        cut = df.normalize_cut((pt["cut_train"] if split_dir == "train" else pt["cut_valid"]).get(vid, -1))
        return video("perception_test", vid, os.path.join(paths["ptest_videos"], split_dir, "videos", vid + ".mp4"),
                     cut)

    def pt_extra(q):
        extra = {k: q[k] for k in ("area", "reasoning", "tag") if k in q}
        extra["qid"] = q["id"]
        return extra

    pt_hist = {"train": collections.Counter(), "val": collections.Counter(), "test": collections.Counter()}
    for split_dir in ("train", "valid"):
        ineligible, bad_strings = 0, collections.Counter()
        for vid in sorted(pt[split_dir]):
            for q in pt[split_dir][vid]["mc_question"]:
                n = ptest_count_value(q)
                if n is None:
                    if q["question"].lower().startswith("how many"):
                        ineligible += 1
                        bad_strings.update(_norm(o) for o in q["options"] if parse_count(o) is None)
                    continue
                split = "train" if split_dir == "train" else ptest_valid_part(vid)
                pt_hist[split][n] += 1
                add(count_item("ptest_count_%s_%d" % (vid, q["id"]), "perception_test", split, vid,
                               pt_frames(split_dir, vid), q["question"], n, pt_extra(q)))
        counts["ineligible_questions"]["perception_test_%s" % split_dir] = ineligible
        counts["ineligible_option_strings"]["perception_test_%s" % split_dir] = dict(sorted(bad_strings.items()))
    for split in ("train", "val", "test"):
        counts["raw_hist"]["perception_test"][split] = _hist(pt_hist[split])
    for ds in ("nextqa", "perception_test"):
        for split in ("train", "val", "test"):
            lab = collections.Counter(it["label"] for it in files[file_stem("score", ds, split)])
            counts["label_hist"][ds][split] = _hist(lab)
    parts = collections.Counter(ptest_valid_part(v) for v in pt["valid"])
    report["ptest_valid_split"] = {"valid_videos": len(pt["valid"]), "val_videos": parts["val"],
                                   "test_videos": parts["test"], "val_share": round(parts["val"] / float(len(pt["valid"])), 4),
                                   "cut_videos": {d: sum(1 for v in pt[d] if (pt["cut_" + d].get(v, -1)) != -1)
                                                  for d in ("train", "valid")}}

    # Perception Test Choice (transfer)
    eligible = [(vid, q) for vid in pt["valid"] if ptest_valid_part(vid) == "test"
                for q in pt["valid"][vid]["mc_question"] if ptest_count_value(q) is None]
    eligible.sort(key=lambda vq: (sha_int(SALT, "ptest_choice", "%s_%d" % (vq[0], vq[1]["id"])), vq[0], vq[1]["id"]))
    for vid, q in eligible[:N_PTEST_CHOICE]:
        add(choice_item("ptest_choice_%s_%d" % (vid, q["id"]), "perception_test", "transfer", vid,
                        pt_frames("valid", vid), q["question"], list(q["options"]), q["answer_id"], pt_extra(q)))
    report["ptest_choice_transfer"] = {"eligible_questions": len(eligible),
                                       "videos": len({vid for vid, _ in eligible[:N_PTEST_CHOICE]})}

    # Score, LSVQ
    flags = collections.Counter(r["is_test"] for r in src["lsvq"])
    if set(flags) - {"TRUE", "FALSE"}:
        raise ValueError("LSVQ is_test values %s" % dict(flags))
    lsvq_rows = {flag: sorted((r for r in src["lsvq"] if r["is_test"] == flag),
                              key=lambda r: (sha_int(SALT, "lsvq", r["name"]), r["name"])) for flag in ("FALSE", "TRUE")}
    edges = lsvq_edges([float(r["mos"]) for r in lsvq_rows["FALSE"]])
    selected = {"train": lsvq_rows["FALSE"][:N_LSVQ_TRAIN], "val": lsvq_rows["TRUE"][:N_LSVQ_VAL],
                "test": lsvq_rows["TRUE"][N_LSVQ_VAL:N_LSVQ_VAL + N_LSVQ_TEST]}
    on_edge = 0
    for split, rows in selected.items():
        for r in rows:
            vid, mos = r["name"].replace("/", "__"), float(r["mos"])
            on_edge += mos in edges[1:5]
            fp = video("lsvq", vid, os.path.join(paths["lsvq_videos"], r["name"] + ".mp4"))
            add(lsvq_item("lsvq_" + vid, split, vid, fp, mos, edges, r["name"]))
    report["lsvq"] = {"train_rows_for_edges": len(lsvq_rows["FALSE"]), "edges": edges, "selected_on_an_inner_edge": on_edge,
                      "label_hist": {s: _hist(collections.Counter(it["label"] for it in files[file_stem("score", "lsvq", s)]))
                                     for s in selected}}

    # VideoCon (transfer, Noul)
    present, dirs = src["videocon_present"], {"msr-vtt": paths["msrvtt_videos"], "vatex": paths["vatex_videos"]}
    vc = [r for r in src["videocon"] if r["split"] == "train" and r["source"] in dirs
          and os.path.basename(r["videopath"]) in present[r["source"]]]
    vc.sort(key=lambda r: (sha_int(SALT, "videocon", r["_row"]), r["_row"]))
    for r in vc[:N_VIDEOCON]:
        base = os.path.basename(r["videopath"])
        vid = os.path.splitext(base)[0]
        fp = video("videocon", vid, os.path.join(dirs[r["source"]], base))
        for claim, label, sfx in ((r["caption"], 1, "true"), (r["neg_caption"], 0, "false")):
            add(noul_claim_item("videocon_%d_%s" % (r["_row"], sfx), "videocon", "transfer", vid, fp, claim, label,
                                {"misalignment": r["misalignment"], "video_source": r["source"], "row": r["_row"],
                                 "videopath": r["videopath"], "youtube_key": r["youtube_key"]}))
    report["videocon"] = {"eligible_rows": len(vc), "videos": len({os.path.basename(r["videopath"]) for r in vc[:N_VIDEOCON]}),
                          "misalignment": dict(sorted(collections.Counter(r["misalignment"] for r in vc[:N_VIDEOCON]).items())),
                          "video_source": dict(sorted(collections.Counter(r["source"] for r in vc[:N_VIDEOCON]).items()))}

    out = {stem: sorted(items, key=lambda it: it["item_id"]) for stem, items in sorted(files.items())}
    ids = collections.Counter(it["item_id"] for items in out.values() for it in items)
    dup_ids = [i for i, n in ids.items() if n > 1]
    if dup_ids:
        raise ValueError("duplicate item ids: %s" % dup_ids[:5])
    for items in out.values():
        for it in items:
            validate_item(it)
    return out, dict(sorted(videos.items())), report


# ---------------------------------------------------------------- after decoding

def skip_record(it, video, status, reason, event=None):
    """One data/skipped.jsonl line: a dropped item and why."""
    event = event or {}
    return {"item_id": it["item_id"], "type": it["type"], "dataset": it["dataset"], "split": it["split"],
            "video_id": it["video_id"], "key": "%s/%s" % (it["dataset"], it["video_id"]), "status": status,
            "reason": reason, "src": video["src"] if video else None, "cut": video["cut"] if video else None,
            "n_frames_sampled": event.get("n_frames_sampled"), "error": event.get("error")}


def apply_exclusions(files, videos, excluded):
    """Drop every item of an excluded video (errata E5): ({stem: kept items}, skip records). No reselection.

    An exclusion that matches no item raises ValueError (a mistyped key must not pass silently)."""
    kept, skipped, used = {}, [], set()
    for stem in sorted(files):
        keep = []
        for it in files[stem]:
            key = "%s/%s" % (it["dataset"], it["video_id"])
            if key in excluded:
                used.add(key)
                skipped.append(skip_record(it, videos.get(key), "excluded", excluded[key]))
            else:
                keep.append(it)
        kept[stem] = keep
    stale = sorted(set(excluded) - used)
    if stale:
        raise ValueError("exclusions that match no item: %s" % stale)
    return kept, skipped


def finalize(files, videos, log_dir, excluded=None):
    """Drop the items of excluded videos (EXCLUDED_VIDEOS by default), then keep the items whose 16-frame cache
    exists and drop the items of videos logged as short or failed.

    Raises RuntimeError if any referenced video has neither a cache nor a failure record (decoding incomplete) or
    if a cache is broken. Returns ({stem: kept items}, skipped: one record per dropped item, with its reason)."""
    files, skipped = apply_exclusions(files, videos, EXCLUDED_VIDEOS if excluded is None else excluded)
    events = df.load_events(log_dir)
    by_npy = {v["npy"]: v for v in videos.values()}
    state, undecoded, dropped = {}, [], []
    kept = {}
    for stem in sorted(files):
        keep = []
        for it in files[stem]:
            fp = it["frames_path"]
            if fp not in state:
                v = by_npy.get(fp)
                if df.cache_complete(fp):
                    problem = df.check_cache(fp)
                    if problem:
                        raise RuntimeError("broken cache %s: %s" % (fp, problem))
                    state[fp] = "ok"
                elif v is None:
                    raise RuntimeError("missing cache %s, which nothing decodes" % fp)
                elif events.get(v["key"], {}).get("status") in df.FAILED:
                    state[fp] = events[v["key"]]
                else:
                    state[fp] = "undecoded"
                    undecoded.append(v["key"])
            if state[fp] == "ok":
                keep.append(it)
            elif state[fp] != "undecoded":
                dropped.append(it)
        kept[stem] = keep
    if undecoded:
        raise RuntimeError("%d video(s) neither cached nor logged as failed (decoding incomplete), e.g. %s" % (
            len(undecoded), undecoded[:5]))
    for it in dropped:
        ev = state[it["frames_path"]]
        skipped.append(skip_record(it, by_npy[it["frames_path"]], ev["status"], DECODE_DROP_REASON[ev["status"]], ev))
    return kept, sorted(skipped, key=lambda s: (s["key"], s["item_id"]))


# ---------------------------------------------------------------- output

def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _jsonl_bytes(rows):
    return "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8")


def write_guarded(path, data, overwrite):
    """Write bytes atomically; refuse to replace a different existing file unless overwrite."""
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


def print_histograms(report):
    print("raw-count histograms per source and split (before clipping at 4; counts above 4 are expected):")
    for ds in ("nextqa", "perception_test"):
        for split in ("train", "val", "test"):
            h = report["counts"]["raw_hist"][ds][split]
            n, above = sum(h.values()), sum(c for k, c in h.items() if int(k) > 4)
            print("  %-15s %-5s n=%5d  >4: %4d   %s" % (ds, split, n, above,
                                                       "  ".join("%s:%d" % (k, c) for k, c in h.items())))
    print("ineligible count questions (an option is not a number): %s" % report["counts"]["ineligible_questions"])


def print_files(files, videos):
    print("items per file:")
    for stem in sorted(files):
        print("  %-45s %6d items  %5d videos" % (stem, len(files[stem]), len({it["video_id"] for it in files[stem]})))
    by_ds = collections.Counter(v["dataset"] for v in videos.values())
    print("videos to decode: %d %s (NExT-QA test reuses the Milestone 2 cache)" % (len(videos), dict(sorted(by_ds.items()))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("plan", "final"))
    ap.add_argument("--log_dir", default=df.LOG_DIR, help="decode event logs (decode_frames.py run)")
    ap.add_argument("--decode_list", default=df.DECODE_LIST)
    ap.add_argument("--overwrite", action="store_true", help="replace item files or a decode list that differ")
    args = ap.parse_args()
    paths = default_paths()
    files, videos, report = build_all(load_sources(paths))
    print_files(files, videos)
    os.makedirs(DATA_DIR, exist_ok=True)
    decode_bytes = _jsonl_bytes(videos[k] for k in sorted(videos))
    if args.stage == "plan":
        print_histograms(report)
        print("%s: %s" % (args.decode_list, write_guarded(args.decode_list, decode_bytes, args.overwrite)))
        return
    listed = b""
    if os.path.exists(args.decode_list):
        with open(args.decode_list, "rb") as f:
            listed = f.read()
    if listed != decode_bytes:
        raise SystemExit("%s is missing or differs from this selection; run the plan stage and decode first"
                         % args.decode_list)
    kept, skipped = finalize(files, videos, args.log_dir)
    for ds in ("nextqa", "perception_test"):         # the same histograms over the items actually written
        report["counts"].setdefault("raw_hist_written", {})[ds] = {
            split: _hist(collections.Counter(it["source"]["count"] for it in kept.get(file_stem("score", ds, split), [])))
            for split in ("train", "val", "test")}
    print_histograms(report)
    manifest_files = {}
    for stem in sorted(kept):
        path = os.path.join(DATA_DIR, stem + ".jsonl")
        print("%s: %s" % (os.path.relpath(path, PKG_DIR), write_guarded(path, _jsonl_bytes(kept[stem]), args.overwrite)))
        items = kept[stem]
        manifest_files[stem + ".jsonl"] = {
            "items": len(items), "planned": len(files[stem]), "dropped": len(files[stem]) - len(items),
            "videos": len({it["video_id"] for it in items}), "sha256": file_sha256(path),
            "label_hist": _hist(collections.Counter(it["label"] for it in items))}
    skipped_videos = len({s["key"] for s in skipped})
    print("%s: %s (%d items of %d videos dropped: %s)" % (
        os.path.relpath(SKIPPED, PKG_DIR), write_guarded(SKIPPED, _jsonl_bytes(skipped), True), len(skipped),
        skipped_videos, dict(collections.Counter(s["status"] for s in skipped))))
    manifest = {
        "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "builder": "build_items.py final",
        "spec_sha256": file_sha256(SPEC_PATH), "errata_sha256": file_sha256(ERRATA_PATH),
        "errata_applied": {"E1": "NExT-QA val = 570 questions, one per video", "E2": "Milestone 2 claim id in "
                           "source.claim_id of NExT-QA test Noul items", "E3": "cut-video cache meta (decode_frames.py)",
                           "E5": "the 3 items of NExT-QA train video 7001183247 (truncated mirror file) dropped at the "
                                 "final stage, no reselection"},
        "excluded_videos": EXCLUDED_VIDEOS,
        "selection_rules": RULES,
        "inputs": {p: file_sha256(p) for p in input_files(paths)},
        "frames_root": df.FRAMES_ROOT, "nextqa_test_frames": df.NEXTQA_TEST_FRAMES,
        "decode_list": {"path": args.decode_list, "sha256": file_sha256(args.decode_list), "videos": len(videos),
                        "by_dataset": dict(sorted(collections.Counter(v["dataset"] for v in videos.values()).items()))},
        "files": manifest_files,
        "totals": {"items": sum(f["items"] for f in manifest_files.values()),
                   "planned": sum(f["planned"] for f in manifest_files.values())},
        "count_histograms": report["counts"],
        "skipped": {"file": SKIPPED, "sha256": file_sha256(SKIPPED), "videos": skipped_videos, "items": len(skipped),
                    "by_status": dict(collections.Counter(s["status"] for s in skipped))},
        "selection_report": {k: v for k, v in report.items() if k != "counts"},
    }
    with open(MANIFEST + ".tmp", "w") as f:
        json.dump(manifest, f, indent=1)
    os.replace(MANIFEST + ".tmp", MANIFEST)
    print("%s written; %d items in %d files" % (os.path.relpath(MANIFEST, PKG_DIR), manifest["totals"]["items"],
                                                 len(manifest_files)))


if __name__ == "__main__":
    main()
