"""Command line: info, export, fetch, validate, evaluate. Run with --help for the options of each command.

Exit codes: 0 success; 1 invalid predictions (validate, evaluate) or clips left incomplete (fetch); 2 usage errors,
unreadable files, or programs missing for fetch.
"""
import argparse
import collections
import json
import sys

from . import NAME, __version__
from . import data as D
from .metrics import evaluate, format_report, validate_predictions
from .prompts import export_rows

MAX_ERRORS_SHOWN = 50


def read_predictions(path):
    """-> (predictions, their line labels, JSON errors). Blank lines are skipped."""
    rows, where, errors = [], [], []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
                where.append("line %d" % n)
            except ValueError as e:
                errors.append("line %d: not valid JSON (%s)" % (n, e))
    return rows, where, errors


def _checked_predictions(args, items):
    """Predictions of args.predictions, or None after printing the problems."""
    rows, where, errors = read_predictions(args.predictions)
    errors += validate_predictions(rows, items, where)
    if errors:
        print("INVALID: %d problem(s) in %s" % (len(errors), args.predictions))
        for e in errors[:MAX_ERRORS_SHOWN]:
            print("  " + e)
        if len(errors) > MAX_ERRORS_SHOWN:
            print("  ... and %d more" % (len(errors) - MAX_ERRORS_SHOWN))
        return None
    return rows


def _counts(items, key):
    c = collections.Counter(it[key] for it in items)
    order = {"primitive": D.PRIMITIVES, "scope": D.SCOPES, "operator": D.OPERATORS}[key]
    return " | ".join("%s %d" % (v, c[v]) for v in order if c[v])


def cmd_info(args):
    clips, items, meta = D.load_clips(args.data_dir), D.load_items(args.data_dir), D.load_metadata(args.data_dir)
    status = "validated" if meta.get("validated") else "DRAFT: annotations not yet validated"
    print("%s %s  %s  (built %s)" % (meta.get("name", NAME), meta.get("version"), status, meta.get("build_utc")))
    print("data folder: %s" % D.data_dir_path(args.data_dir))
    pairs = len({it["pair_id"] for it in items if it["primitive"] == "noul"})
    print("clips %d | items %d | noul pairs %d" % (len(clips), len(items), pairs))
    print("")
    for key in ("primitive", "scope", "operator"):
        print("%-10s %s" % (key, _counts(items, key)))
    parts = []
    for prim in D.PRIMITIVES:
        c = collections.Counter(it["answer"] for it in items if it["primitive"] == prim)
        if c:
            space = D.answer_space({"primitive": prim})
            parts.append("%s: %s" % (prim, ", ".join("%s %d" % (a, c[a]) for a in space)))
    print("%-10s %s" % ("answers", " | ".join(parts)))
    return 0


def cmd_export(args):
    items = D.load_items(args.data_dir)
    out = open(args.out, "w", encoding="utf-8") if args.out != "-" else sys.stdout
    try:
        n = 0
        for row in export_rows(items):
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    finally:
        if out is not sys.stdout:
            out.close()
    sys.stderr.write("wrote %d prompts to %s\n" % (n, "stdout" if args.out == "-" else args.out))
    return 0


def cmd_validate(args):
    items = D.load_items(args.data_dir)
    rows = _checked_predictions(args, items)
    if rows is None:
        return 1
    n_probs = sum(1 for p in rows if p.get("probs") is not None)
    print("OK: %d predictions for %d items (coverage %.3f); %d with probs"
          % (len(rows), len(items), len(rows) / float(len(items)) if items else 0.0, n_probs))
    return 0


def cmd_evaluate(args):
    items = D.load_items(args.data_dir)
    rows = _checked_predictions(args, items)
    if rows is None:
        return 1
    report = evaluate(rows, data_dir=args.data_dir)
    print(format_report(report))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
            f.write("\n")
        print("\nwrote %s" % args.out)
    return 0


def cmd_fetch(args):
    from .fetch import fetch
    clips = D.load_clips(args.data_dir)
    if args.clips:
        wanted = [c for arg in args.clips for c in arg.split(",") if c]
        known = {c["clip_id"] for c in clips}
        unknown = [c for c in wanted if c not in known]
        if unknown:
            print("error: unknown clip ids: %s" % ", ".join(unknown), file=sys.stderr)
            return 2
        clips = [c for c in clips if c["clip_id"] in set(wanted)]
    code, _ = fetch(clips, args.out, frames=args.frames, jobs=args.jobs)
    return code


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", help="folder with clips.jsonl, items.jsonl and metadata.json "
                                           "(default: the data bundled with the package)")
    ap = argparse.ArgumentParser(prog=NAME, description="Questions about what happens over time in 15-second "
                                                        "film clips: data, prompts, video fetching and scoring.")
    ap.add_argument("--version", action="version", version="%s %s" % (NAME, __version__))
    sub = ap.add_subparsers(dest="command", metavar="command")
    sub.required = True

    p = sub.add_parser("info", parents=[common], help="counts of clips and items")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("export", parents=[common], help="one model-ready prompt per item (JSONL)")
    p.add_argument("--out", default="-", help="output file (default: standard output)")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("fetch", parents=[common], help="download and cut the clips (needs yt-dlp and ffmpeg)")
    p.add_argument("--out", required=True, help="output folder (clips/, frames/, fetch_report.json)")
    p.add_argument("--frames", action="store_true", help="also write the 30 frames at 2 fps of each clip")
    p.add_argument("--jobs", type=int, default=2, help="videos fetched in parallel (default 2)")
    p.add_argument("--clips", nargs="+", metavar="ID", help="only these clip ids (space- or comma-separated)")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("validate", parents=[common], help="check a predictions file")
    p.add_argument("predictions", help="JSONL: one {\"item_id\", \"answer\", optional \"probs\"} per line")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("evaluate", parents=[common], help="score a predictions file")
    p.add_argument("predictions", help="JSONL: one {\"item_id\", \"answer\", optional \"probs\"} per line")
    p.add_argument("--out", help="also write the full report as JSON here")
    p.set_defaults(func=cmd_evaluate)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (D.DataError, OSError) as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
