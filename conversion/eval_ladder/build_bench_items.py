"""film15 items for the vcdm_typed readout (INTERFACE.md §1): data/items_<type>_film15_bench.jsonl + manifest.

  cd film15_eval && PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 build_bench_items.py [--overwrite]

Source (read only): benchmark/release/film15/data/items.jsonl and clips.jsonl. Their sha256 must equal the values in
the release's metadata.json and start with the prefixes INTERFACE.md §1 states.

Rows: the vcdm_typed SPEC §1 schema, built by vcdm_typed/build_items.py's own constructors (imported, never edited),
followed by one extra key "bench":
  item_id      the release item_id, unchanged (c001-N01); dataset "film15"; split "bench";
  video_id     = group = clip_id (the frame-cache key); frames_path = frames/n16/film15/<clip_id>.npy, the 16-frame
               cache (SPEC §1); the 30-frame cache has the same name under frames/n30/film15/;
  Noul         build_items.noul_claim_item: prompt_kind claim, claim = prompt_text, label 1 = yes (Yes), 0 = no;
  Choice       build_items._item exactly as build_items.choice_item calls it, without the hashed display order:
               options in the release order A, B, C, D; label = index of the release answer letter; source
               {answer, answer_orig = label, perm [0, 1, 2, 3]}. The release already balanced the letters;
  Score        build_items.count_item: rubric = prompt_text + build_items.COUNT_RUBRIC_SUFFIX (the Exp 1 count
               template; the item's own rubric words are not used), scale and candidates "0".."4", label = answer,
               source {count = answer, answer}. The E9 "Answer: " prefill follows from prompt_kind score
               (readout_typed.assistant_prefill), as in Exp 1;
  bench        item_id, clip_id, youtube_id, start_s, primitive, scope, operator, evidence_span, key_times, pair_id,
               brief_version, copied from the release item.
Files are sorted by item_id (as vcdm_typed writes its item files).

Checks; nothing is written unless all pass, and the written files are read back and checked again:
  - every row passes vcdm_typed's two item validators (build_items.validate_item, run_typed.validate_item) on a copy
    with dataset/split set to an Exp 1 pair (nextqa/test) and "bench" removed: both validators predate film15 and
    refuse dataset "film15", split "bench" and any extra key; every other rule applies as written;
  - readout_typed.build_prompt builds every row's prompt; the Score prefill is "Answer: " and Noul/Choice have none;
  - counts are noul 1,914, choice 1,507, score 839 (the release's); every label names the release answer; every
    Choice row lists the release options in the order A-D.
Item files are written atomically (build_items.write_guarded): an existing file with different content is replaced
only with --overwrite. The manifest (counts, source and code sha256, output sha256) is rewritten on every run.
"""
import argparse
import collections
import json
import os
import sys
import time

sys.dont_write_bytecode = True          # never write bytecode into vcdm_typed or vlm2vcdm (read only)


def canon(path):
    """Absolute path as seen from the login node (compute nodes may mount the same storage under another prefix:
    set VLM2VDM_COMPUTE_PREFIX and VLM2VDM_LOGIN_PREFIX to map one onto the other); the same rule
    as benchmark/tools/decode_frames.canon, so the item files do not depend on the host that wrote them."""
    a = os.path.abspath(path)
    cn, ln = os.environ.get("VLM2VDM_COMPUTE_PREFIX", ""), os.environ.get("VLM2VDM_LOGIN_PREFIX", "")
    return ln + a[len(cn):] if cn and a.startswith(cn) else a


PKG_DIR = canon(os.path.dirname(os.path.abspath(__file__)))
SEMESTER_DIR = os.path.dirname(PKG_DIR)
VCDM_TYPED_DIR = os.path.join(SEMESTER_DIR, "vcdm_typed")
if VCDM_TYPED_DIR not in sys.path:
    sys.path.insert(0, VCDM_TYPED_DIR)
import build_items as bi  # noqa: E402       vcdm_typed: SPEC §1 item constructors and validator
import readout_typed  # noqa: E402           vcdm_typed: SPEC §4 prompts, E9 prefill
import run_typed  # noqa: E402               vcdm_typed: the Exp 1 runner's item validator

RELEASE_DIR = os.path.join(SEMESTER_DIR, "benchmark", "release", "film15", "data")
SOURCES = ("items.jsonl", "clips.jsonl")
SOURCE_SHA_PREFIX = {"items.jsonl": "8380c269", "clips.jsonl": "986a289e"}         # INTERFACE.md §1
DATA_DIR = os.path.join(PKG_DIR, "data")
FRAMES16_DIR = os.path.join(PKG_DIR, "frames", "n16", "film15")
MANIFEST = os.path.join(DATA_DIR, "items_manifest.json")
DATASET, SPLIT = "film15", "bench"
TYPES = ("noul", "choice", "score")
EXPECTED = {"noul": 1914, "choice": 1507, "score": 839}                              # INTERFACE.md §1
BENCH_KEYS = ("item_id", "clip_id", "youtube_id", "start_s", "primitive", "scope", "operator", "evidence_span",
              "key_times", "pair_id", "brief_version")                                # INTERFACE.md §1
CHOICE_LETTERS = ("A", "B", "C", "D")
NOUL_LABEL = {"no": bi.NOUL_CANDIDATES.index("No"), "yes": bi.NOUL_CANDIDATES.index("Yes")}
SHADOW = {"dataset": "nextqa", "split": "test"}        # an Exp 1 dataset/split pair every type accepts
CODE_FILES = (os.path.join(VCDM_TYPED_DIR, "build_items.py"), os.path.join(VCDM_TYPED_DIR, "readout_typed.py"),
              os.path.join(VCDM_TYPED_DIR, "run_typed.py"))
RULES = {
    "rows": "vcdm_typed SPEC §1 fields in SPEC order (build_items.FIELDS), then 'bench'; dataset film15, split bench; "
            "item_id = release item_id; video_id = group = clip_id; frames_path = frames/n16/film15/<clip_id>.npy",
    "noul": "build_items.noul_claim_item: prompt_kind claim, claim = prompt_text, candidates [No, Yes], label 1 = yes; "
            "source {answer}",
    "choice": "build_items._item as build_items.choice_item calls it, without the hashed display permutation: options "
              "= release options A, B, C, D in that order, candidates A-D, label = index of the release answer letter; "
              "source {answer, answer_orig = label, perm [0, 1, 2, 3]}",
    "score": "build_items.count_item: rubric = prompt_text + COUNT_RUBRIC_SUFFIX (Exp 1 count template; the item's own "
             "rubric words unused), question null, scale = candidates 0-4, label = answer; source {count = answer, "
             "answer}; E9 prefill 'Answer: ' from prompt_kind score (readout_typed.assistant_prefill)",
    "bench": "release fields %s" % (", ".join(BENCH_KEYS),),
    "order": "each file sorted by item_id",
    "validation": "build_items.validate_item and run_typed.validate_item on a copy with dataset nextqa, split test and "
                  "no 'bench' key (their allow-lists predate film15); readout_typed.build_prompt on every row",
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_sources():
    """{name: {path, sha256, lines}} of the release files; refuses files whose sha256 is not the release's."""
    with open(os.path.join(RELEASE_DIR, "metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    out = {}
    for name in SOURCES:
        path = os.path.join(RELEASE_DIR, name)
        digest = bi.file_sha256(path)
        if digest != meta["files"][name]["sha256"] or not digest.startswith(SOURCE_SHA_PREFIX[name]):
            raise SystemExit("%s: sha256 %s is not the release's (metadata %s, INTERFACE prefix %s)" % (
                path, digest, meta["files"][name]["sha256"], SOURCE_SHA_PREFIX[name]))
        out[name] = {"path": path, "sha256": digest, "lines": len(read_jsonl(path))}
    return out


def frames_path(clip_id):
    return os.path.join(FRAMES16_DIR, clip_id + ".npy")


def bench_row(rel):
    """One SPEC §1 row (+ "bench") from one release item."""
    p, iid, cid = rel["primitive"], rel["item_id"], rel["clip_id"]
    fp = frames_path(cid)
    if p == "noul":
        it = bi.noul_claim_item(iid, DATASET, SPLIT, cid, fp, rel["prompt_text"], NOUL_LABEL[rel["answer"]],
                                {"answer": rel["answer"]})
    elif p == "choice":
        label = CHOICE_LETTERS.index(rel["answer"])
        it = bi._item(iid, "choice", DATASET, SPLIT, cid, fp, "choice", bi.LETTERS[:len(CHOICE_LETTERS)], label,
                      {"answer": rel["answer"], "answer_orig": label, "perm": list(range(len(CHOICE_LETTERS)))},
                      question=rel["prompt_text"], options=[rel["options"][k] for k in CHOICE_LETTERS])
    elif p == "score":
        if type(rel["answer"]) is not int or not 0 <= rel["answer"] <= 4:
            raise ValueError("%s: a Score answer must be an integer 0-4 (count template), got %r" % (iid, rel["answer"]))
        it = bi.count_item(iid, DATASET, SPLIT, cid, fp, rel["prompt_text"], rel["answer"], {"answer": rel["answer"]})
    else:
        raise ValueError("%s: unknown primitive %r" % (iid, p))
    it["bench"] = {k: rel[k] for k in BENCH_KEYS}
    return it


def build(release_items):
    """{type: rows sorted by item_id}."""
    files = {t: [] for t in TYPES}
    for rel in release_items:
        files[rel["primitive"]].append(bench_row(rel))
    return {t: sorted(rows, key=lambda it: it["item_id"]) for t, rows in files.items()}


def answer_of(it):
    """The release answer a row's label names (yes/no, a letter, an integer level)."""
    c = it["candidates"][it["label"]]
    if it["type"] == "noul":
        return c.lower()
    return int(c) if it["type"] == "score" else c


def check_rows(files, release_items):
    """Raise ValueError on any rule broken; returns a summary of what was checked."""
    rel = {r["item_id"]: r for r in release_items}
    want = collections.Counter(r["primitive"] for r in release_items)
    if dict(want) != EXPECTED:
        raise ValueError("release counts %s, INTERFACE.md §1 says %s" % (dict(want), EXPECTED))
    seen = set()
    for typ in TYPES:
        rows = files[typ]
        if len(rows) != EXPECTED[typ]:
            raise ValueError("%s: %d rows, expected %d" % (typ, len(rows), EXPECTED[typ]))
        for it in rows:
            iid = it["item_id"]
            if iid in seen or iid not in rel or rel[iid]["primitive"] != typ or it["type"] != typ:
                raise ValueError("%s: duplicate, unknown or of the wrong type" % iid)
            seen.add(iid)
            if list(it) != list(bi.FIELDS) + ["bench"] or (it["dataset"], it["split"]) != (DATASET, SPLIT):
                raise ValueError("%s: fields, dataset or split differ from INTERFACE.md §1" % iid)
            shadow = {k: v for k, v in it.items() if k != "bench"}
            shadow.update(SHADOW)
            bi.validate_item(shadow)
            run_typed.validate_item(shadow, iid)
            readout_typed.build_prompt(it)
            if readout_typed.assistant_prefill(it) != (readout_typed.SCORE_PREFILL if typ == "score" else None):
                raise ValueError("%s: assistant prefill differs from Exp 1 (SPEC_ERRATA E9)" % iid)
            if answer_of(it) != rel[iid]["answer"]:
                raise ValueError("%s: label names %r, the release answer is %r" % (iid, answer_of(it), rel[iid]["answer"]))
            if typ == "choice" and it["options"] != [rel[iid]["options"][k] for k in CHOICE_LETTERS]:
                raise ValueError("%s: options are not the release's in the order A-D" % iid)
            if typ == "score" and it["rubric"] != rel[iid]["prompt_text"] + bi.COUNT_RUBRIC_SUFFIX:
                raise ValueError("%s: rubric is not prompt_text + COUNT_RUBRIC_SUFFIX" % iid)
            if it["video_id"] != rel[iid]["clip_id"] or it["frames_path"] != frames_path(rel[iid]["clip_id"]):
                raise ValueError("%s: video_id or frames_path is not the clip's" % iid)
    if seen != set(rel):
        raise ValueError("%d release items have no row" % len(set(rel) - seen))
    return {"rows": len(seen), "release_items": len(rel), "label_names_release_answer": True,
            "exp1_validators_on_shadow_copy": True, "prompts_built": True}


def label_hist(rows):
    return {str(k): n for k, n in sorted(collections.Counter(it["label"] for it in rows).items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true", help="replace item files whose content differs")
    args = ap.parse_args()
    sources = check_sources()
    release_items = read_jsonl(sources["items.jsonl"]["path"])
    clip_ids = {c["clip_id"] for c in read_jsonl(sources["clips.jsonl"]["path"])}
    if {r["clip_id"] for r in release_items} != clip_ids:
        raise SystemExit("items.jsonl and clips.jsonl name different clips")
    files = build(release_items)
    check_rows(files, release_items)
    os.makedirs(DATA_DIR, exist_ok=True)
    written = {}
    for typ in TYPES:
        name = "items_%s_film15_bench.jsonl" % typ
        path = os.path.join(DATA_DIR, name)
        status = bi.write_guarded(path, bi._jsonl_bytes(files[typ]), args.overwrite)
        print("%s: %s (%d rows)" % (os.path.relpath(path, PKG_DIR), status, len(files[typ])), flush=True)
        written[typ] = path
    reread = {typ: read_jsonl(path) for typ, path in written.items()}
    checked = check_rows(reread, release_items)
    manifest = {
        "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "builder": "film15_eval/build_bench_items.py",
        "interface": {"path": os.path.join(PKG_DIR, "INTERFACE.md"),
                      "sha256": bi.file_sha256(os.path.join(PKG_DIR, "INTERFACE.md"))},
        "sources": sources,
        "code": {p: bi.file_sha256(p) for p in CODE_FILES},
        "rules": RULES,
        "counts": {typ: len(reread[typ]) for typ in TYPES},
        "total": sum(len(reread[typ]) for typ in TYPES),
        "files": {os.path.basename(written[typ]): {
            "path": written[typ], "items": len(reread[typ]), "clips": len({it["video_id"] for it in reread[typ]}),
            "sha256": bi.file_sha256(written[typ]), "label_hist": label_hist(reread[typ]),
            "operator_hist": dict(sorted(collections.Counter(it["bench"]["operator"] for it in reread[typ]).items())),
            "scope_hist": dict(sorted(collections.Counter(it["bench"]["scope"] for it in reread[typ]).items()))}
            for typ in TYPES},
        "checks_after_reread": checked,
    }
    with open(MANIFEST + ".tmp", "w") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")
    os.replace(MANIFEST + ".tmp", MANIFEST)
    print("%s written: %s, total %d" % (os.path.relpath(MANIFEST, PKG_DIR), manifest["counts"], manifest["total"]))


if __name__ == "__main__":
    main()
