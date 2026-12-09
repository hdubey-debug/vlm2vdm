"""The data files (clips.jsonl, items.jsonl, metadata.json), their fields, and a consistency check.

The field lists below are the public format; the maintainers' build step writes exactly these fields and runs
check_dataset() before it writes anything, so the rest of the package can rely on them.
"""
import json
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CLIPS_FILE = "clips.jsonl"
ITEMS_FILE = "items.jsonl"
METADATA_FILE = "metadata.json"

CLIP_FIELDS = ("clip_id", "youtube_id", "start_s", "end_s", "film_title", "video_title", "url")
ITEM_FIELDS = ("item_id", "clip_id", "youtube_id", "start_s", "end_s", "primitive", "scope", "operator",
               "prompt_text", "options", "answer", "evidence_span", "key_times", "pair_id", "falsification",
               "annotator_comments", "annotator", "brief_version", "schema_version")
PRIMITIVES = ("noul", "choice", "score")
SCOPES = ("local", "global")
OPERATORS = ("order", "role", "transition", "causal", "count")
NOUL_ANSWERS = ("yes", "no")
CHOICE_LETTERS = ("A", "B", "C", "D")
SCORE_LEVELS = (0, 1, 2, 3, 4)

CLIP_SECONDS = 15
FRAME_STEP = 0.5                                   # 2 frames per second
FRAME_TIMES = tuple(i * FRAME_STEP for i in range(30))   # 0.0, 0.5, ..., 14.5 s from the clip start


def frame_name(t):
    """File name of the frame displayed at clip time t (seconds from the clip start): frame_07.5s.jpg."""
    return "frame_%04.1fs.jpg" % t


FRAME_NAMES = tuple(frame_name(t) for t in FRAME_TIMES)


class DataError(Exception):
    """A data file is missing or unreadable."""


def youtube_url(youtube_id, start_s):
    return "https://www.youtube.com/watch?v=%s&t=%ds" % (youtube_id, start_s)


def answer_space(item):
    """The answers allowed for an item, in a fixed order: yes/no, the letters A-D, or the levels 0-4 (integers)."""
    p = item["primitive"]
    if p == "noul":
        return list(NOUL_ANSWERS)
    if p == "choice":
        return list(CHOICE_LETTERS)
    if p == "score":
        return list(SCORE_LEVELS)
    raise ValueError("unknown primitive %r" % (p,))


def data_dir_path(data_dir=None):
    return os.path.abspath(data_dir) if data_dir else DATA_DIR


def _file(data_dir, name):
    path = os.path.join(data_dir_path(data_dir), name)
    if not os.path.isfile(path):
        raise DataError("data file not found: %s (point --data-dir / data_dir= at a folder with %s, %s and %s)"
                        % (path, CLIPS_FILE, ITEMS_FILE, METADATA_FILE))
    return path


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError as e:
                raise DataError("%s, line %d: not valid JSON (%s)" % (path, n, e))
    return rows


def load_clips(data_dir=None):
    return read_jsonl(_file(data_dir, CLIPS_FILE))


def load_items(data_dir=None):
    return read_jsonl(_file(data_dir, ITEMS_FILE))


def load_metadata(data_dir=None):
    path = _file(data_dir, METADATA_FILE)
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except ValueError as e:
        raise DataError("%s: not valid JSON (%s)" % (path, e))


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_text(v):
    return isinstance(v, str) and bool(v.strip())


def _item_errors(it, clip):
    """Problems with one item (a dict with exactly ITEM_FIELDS) given its clip."""
    errs = []
    for k in ("youtube_id", "start_s", "end_s"):
        if it[k] != clip[k]:
            errs.append("%s is %r but the clip has %r" % (k, it[k], clip[k]))
    p = it["primitive"]
    if p not in PRIMITIVES:
        return errs + ["primitive %r is not one of %s" % (p, ", ".join(PRIMITIVES))]
    if it["scope"] not in SCOPES:
        errs.append("scope %r is not one of %s" % (it["scope"], ", ".join(SCOPES)))
    if it["operator"] not in OPERATORS:
        errs.append("operator %r is not one of %s" % (it["operator"], ", ".join(OPERATORS)))
    if not _is_text(it["prompt_text"]):
        errs.append("prompt_text is empty")
    if not _is_text(it["brief_version"]):
        errs.append("brief_version is empty")
    opts, ans = it["options"], it["answer"]
    if p == "noul":
        if opts is not None:
            errs.append("a noul item has options")
        if ans not in NOUL_ANSWERS:
            errs.append("answer %r is not yes or no" % (ans,))
        if not _is_text(it["pair_id"]):
            errs.append("a noul item needs a pair_id")
    else:
        keys = CHOICE_LETTERS if p == "choice" else tuple(str(k) for k in SCORE_LEVELS)
        if not isinstance(opts, dict) or sorted(opts) != sorted(keys) or not all(_is_text(v) for v in opts.values()):
            errs.append("options must map %s to non-empty texts" % ", ".join(keys))
        if p == "choice" and ans not in CHOICE_LETTERS:
            errs.append("answer %r is not a letter A-D" % (ans,))
        if p == "score" and not (isinstance(ans, int) and not isinstance(ans, bool) and ans in SCORE_LEVELS):
            errs.append("answer %r is not an integer 0-4" % (ans,))
        if it["pair_id"] is not None:
            errs.append("only noul items have a pair_id")
    span = it["evidence_span"]
    if not (isinstance(span, list) and len(span) == 2 and all(_is_number(t) for t in span)
            and 0 <= span[0] <= span[1] <= CLIP_SECONDS):
        errs.append("evidence_span must be [t0, t1] with 0 <= t0 <= t1 <= %d" % CLIP_SECONDS)
    kt = it["key_times"]
    if not (isinstance(kt, list) and all(_is_number(t) and 0 <= t <= CLIP_SECONDS for t in kt)):
        errs.append("key_times must be a list of times from 0 to %d" % CLIP_SECONDS)
    return errs


def check_dataset(clips, items):
    """Consistency of a clips list and an items list; returns a list of problems (empty when consistent)."""
    errors = []
    by_clip = {}
    for i, c in enumerate(clips):
        where = "clip %d" % (i + 1)
        if not isinstance(c, dict) or tuple(sorted(c)) != tuple(sorted(CLIP_FIELDS)):
            errors.append("%s: fields must be exactly %s" % (where, ", ".join(CLIP_FIELDS)))
            continue
        cid = c["clip_id"]
        where = "clip %s" % (cid,)
        if not _is_text(cid) or cid in by_clip:
            errors.append("%s: clip_id missing or repeated" % where)
            continue
        by_clip[cid] = c
        if not _is_text(c["youtube_id"]):
            errors.append("%s: youtube_id is empty" % where)
        if not (_is_number(c["start_s"]) and _is_number(c["end_s"]) and c["start_s"] >= 0
                and c["start_s"] == int(c["start_s"]) and c["end_s"] - c["start_s"] == CLIP_SECONDS):
            errors.append("%s: start_s must be a whole second and end_s = start_s + %d" % (where, CLIP_SECONDS))
        elif c["url"] != youtube_url(c["youtube_id"], c["start_s"]):
            errors.append("%s: url does not match youtube_id and start_s" % where)
    seen, pairs, used = set(), {}, set()
    for i, it in enumerate(items):
        if not isinstance(it, dict) or tuple(sorted(it)) != tuple(sorted(ITEM_FIELDS)):
            errors.append("item %d: fields must be exactly %s" % (i + 1, ", ".join(ITEM_FIELDS)))
            continue
        iid = it["item_id"]
        if not _is_text(iid) or iid in seen:
            errors.append("item %d: item_id missing or repeated (%r)" % (i + 1, iid))
            continue
        seen.add(iid)
        clip = by_clip.get(it["clip_id"])
        if clip is None:
            errors.append("item %s: clip %r is not in the clips" % (iid, it["clip_id"]))
            continue
        used.add(it["clip_id"])
        errors.extend("item %s: %s" % (iid, e) for e in _item_errors(it, clip))
        if it["primitive"] == "noul" and _is_text(it["pair_id"]):
            pairs.setdefault(it["pair_id"], []).append(it)
    for pid, members in pairs.items():
        if len(members) != 2 or sorted(m["answer"] for m in members) != ["no", "yes"] or \
                len({m["clip_id"] for m in members}) != 1:
            errors.append("pair %s: needs exactly two claims of one clip, one true (yes) and one false (no)" % pid)
    for cid in by_clip:
        if cid not in used:
            errors.append("clip %s has no items" % cid)
    return errors
