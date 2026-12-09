#!/usr/bin/env python3
"""Merge every coder's number file into the paper's single source of truth (INTERFACE.md sections 1, 5 and 6).

  cd <project root>
  /usr/bin/python3 -B paper/verify/build_verified_numbers.py

Reads   paper/verify/out/*_numbers.json (each a JSON list of INTERFACE section 1 entries)
Writes  paper/verify/out/VERIFIED_NUMBERS.json  {"meta": ..., "entries": [entry + display, display_class, match]}
        paper/VERIFIED_NUMBERS.md               header, changed and unsourced lists, one table per paper section
Refuses (exit 1, nothing written): a duplicate id across or within files, an entry that breaks the schema, a banned
string in an id or paper term. Expected files that are absent (another coder still running) are listed, not fatal.

Display (INTERFACE section 5; the class is inferred because the schema has no field for it):
  string        a string value, shown as is
  count         an integer value, thousands separators ("2,949")
  temperature   last id token T: 2 decimals
  signed        an id token starting with "diff", a last token bias / d_conf / d_acc / drift / gain, or a tree value
                printed with a sign: sign and 3 decimals ("+0.016")
  share         k and n given and (last token a rate or share, or a tree value printed as a percent): percent with
                1 decimal plus the count ("53.1 % (256/482)")
  metric        any other number: 3 decimals ("0.808")
  A display never shows fewer decimals than the tree printed for the same number.
Match: the value (exact k/n when the entry gives both, else the shortest repr of the float) is rounded half up to the
tree's printed precision ("62%" compares the percent); equal -> match, else changed; no tree value -> new; a coder's
"unsourced" -> unsourced; a tree value that is not one number (e.g. "0.83 -> 0.98") -> manual.
"""
import glob
import json
import os
import re
import sys
import time
from decimal import Decimal, ROUND_HALF_UP, localcontext
from fractions import Fraction

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vn_common as vc  # noqa: E402

EXPECTED = ("public_numbers.json", "config_numbers.json", "selection_numbers.json", "bench_numbers.json",
            "fullclip_temp_numbers.json")
SECTION_ORDER = ("§1.6", "§3.4", "§4.2", "§4.3", "§4.4", "§5.1", "Table 1", "§5.2/Table 2", "§5.3/Table 3", "§5.4",
                 "§6", "S2", "S3", "S4 checks", "Other")
SIGNED_LAST = ("bias", "d_conf", "d_acc", "drift", "gain", "delta", "shift")
SHARE_LAST = ("rate", "share", "reject_rate", "yes_rate", "pct", "frac", "fraction")
GLOSSARY = (("raw / Route 1 / readout", "direct readout"), ("T_global", "1-Temp"), ("T_view", "per-view temperature"),
            ("A_s3", "Head A (sampling-aware)"), ("D_s3", "Head D (state-aware)"), ("E2_s3 / LoRA", "KL-LoRA"),
            ("ctrl_D_s3 / control D_s3", "matched Head D"), ("readout+T / control temperature", "matched 1-Temp"),
            ("ctrl_T_view", "matched per-view temperature"), ("step 3", "held-out validation rescaling"),
            ("Noul", "Yes/No"), ("full_d", "16-frame full view (16f)"), ("full_m", "8f"), ("full_s", "4f"),
            ("none", "0f"), ("v30", "30f"), ("left_d / right_d", "left / right half, dense"),
            ("win4", "4-frame hit/miss windows"), ("LODO-S3", "leave-one-dataset-out (Perception Test held out)"),
            ("Exp 1", "frozen post-hoc heads"), ("Exp 2", "KL-LoRA"), ("film15", "the 500-clip benchmark"))


class MergeError(Exception):
    pass


# ---------------------------------------------------------------------------------------------------- numbers

TREE_NUM = re.compile(r"^([+-]?)(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?$")


def parse_tree(tv):
    """{'approx', 'percent', 'signed', 'decimals', 'value': Decimal} of a printed tree number, or None."""
    s = tv.strip()
    approx = s.startswith("~")
    s = s.lstrip("~").strip()
    percent = s.endswith("%")
    s = s.rstrip("%").strip()
    m = TREE_NUM.match(s)
    if not m:
        return None
    sign, whole, frac = m.groups()
    num = Decimal(sign + whole.replace(",", "") + ("." + frac if frac else ""))
    return {"approx": approx, "percent": percent, "signed": bool(sign), "decimals": len(frac or ""), "value": num}


def exact_value(e):
    """The value as an exact Decimal: k/n when the entry gives both and they equal the value, else repr(float)."""
    v = e["value"]
    if isinstance(v, int) and not isinstance(v, bool):
        return Decimal(v)
    k, n = e.get("k"), e.get("n")
    if k is not None and n and abs(k / n - float(v)) < 1e-12:
        f = Fraction(k, n)
        with localcontext() as ctx:
            ctx.prec = 60
            return Decimal(f.numerator) / Decimal(f.denominator)
    return Decimal(repr(float(v)))


def round_half_up(d, decimals):
    return d.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)


def _tokens(eid):
    return eid.split(".")


def display_class(e):
    v = e["value"]
    if v is None:
        return "none"
    if isinstance(v, str):
        return "string"
    if isinstance(v, int) and not isinstance(v, bool):
        return "count"
    toks = _tokens(e["id"])
    tree = parse_tree(e["tree_value"]) if isinstance(e.get("tree_value"), str) else None
    if toks[-1] in ("T", "temperature"):
        return "temperature"
    if e.get("k") is not None and e.get("n") and (toks[-1] in SHARE_LAST or (tree and tree["percent"])):
        return "share"
    if any(t.startswith("diff") for t in toks) or toks[-1] in SIGNED_LAST or (tree and tree["signed"]):
        return "signed"
    return "metric"


def _fmt_num(d, decimals, signed=False):
    q = round_half_up(d, decimals)
    if q == 0:
        q = abs(q)                        # never print "-0.000"
    s = "{:,.{}f}".format(q, decimals)
    if signed and q >= 0:
        s = "+" + s
    return s


def fmt_count(x):
    return "{:,}".format(int(x))


def format_value(e, cls=None, value=None):
    """Display string of a number (value defaults to the entry's value; used for interval ends too)."""
    cls = cls or display_class(e)
    if value is None:
        value = e["value"]
    if value is None:
        return ""
    if cls == "string":
        return str(value)
    if cls == "count":
        return fmt_count(value)
    tree = parse_tree(e["tree_value"]) if isinstance(e.get("tree_value"), str) else None
    ex = exact_value(dict(e, value=value)) if value is e["value"] else Decimal(repr(float(value)))
    if cls == "share":
        dec = max(1, tree["decimals"] if (tree and tree["percent"]) else 1)
        s = _fmt_num(ex * 100, dec) + " %"
        if value is e["value"]:
            s += " (%s/%s)" % (fmt_count(e["k"]), fmt_count(e["n"]))
        return s
    base = {"temperature": 2, "signed": 3, "metric": 3}[cls]
    dec = max(base, tree["decimals"] if (tree and not tree["percent"]) else 0)
    return _fmt_num(ex, dec, signed=(cls == "signed"))


def compute_match(e):
    if e.get("match") == "unsourced":
        return "unsourced"
    tv = e.get("tree_value")
    if tv is None:
        return "new"
    v = e["value"]
    if isinstance(v, str):
        return "match" if v.strip() == tv.strip() else "changed"
    tree = parse_tree(tv)
    if tree is None:
        return "manual"
    ex = exact_value(e)
    if tree["percent"]:
        ex = ex * 100
    return "match" if round_half_up(ex, tree["decimals"]) == tree["value"] else "changed"


def annotate(e):
    out = dict(e)
    cls = display_class(e)
    out["display_class"] = cls
    out["display"] = format_value(e, cls)
    out["match"] = compute_match(e)
    if e.get("ci95") is not None and cls not in ("string", "none"):
        ci_cls = "metric" if cls == "count" else cls
        out["display_ci"] = "[%s, %s]" % tuple(format_value(e, ci_cls, x) for x in e["ci95"])
    else:
        out["display_ci"] = ""
    return out


# ---------------------------------------------------------------------------------------------------- merge

def merge(paths):
    """(annotated entries sorted by id, {file: {'sha256', 'n_entries'}}); MergeError lists every problem."""
    problems, seen, entries, inputs = [], {}, [], {}
    for p in sorted(paths):
        name = os.path.basename(p)
        try:
            with open(p) as f:
                data = json.load(f)
        except (OSError, ValueError) as exc:
            problems.append("%s: not readable JSON (%s)" % (name, exc))
            continue
        if not isinstance(data, list):
            problems.append("%s: not a JSON list of entries" % name)
            continue
        inputs[name] = {"sha256": vc.sha256_file(p), "n_entries": len(data)}
        for e in data:
            try:
                vc.check_entry(e)
            except ValueError as exc:
                problems.append("%s: %s" % (name, exc))
                continue
            if e["id"] in seen:
                problems.append("duplicate id %s in %s and %s" % (e["id"], seen[e["id"]], name))
                continue
            seen[e["id"]] = name
            entries.append(dict(e, input_file=name))
    if problems:
        raise MergeError("\n".join(problems))
    return sorted((annotate(e) for e in entries), key=lambda e: e["id"]), inputs


def section_group(sec):
    s = (sec or "").strip()
    if s in ("§5.2", "Table 2", "§5.2/Table 2"):
        return "§5.2/Table 2"
    if s in ("§5.3", "Table 3", "§5.3/Table 3"):
        return "§5.3/Table 3"
    if s.startswith("S4"):
        return "S4 checks"
    return s if s in SECTION_ORDER else "Other"


# ---------------------------------------------------------------------------------------------------- markdown

def cell(x):
    return ("" if x is None else str(x)).replace("|", "\\|").replace("\n", " ")


def n_text(e):
    if e.get("k") is not None:
        return "%s/%s" % (fmt_count(e["k"]), fmt_count(e["n"]))
    return fmt_count(e["n"]) if e.get("n") is not None else ""


def render_md(entries, inputs, missing, command):
    L = ["# VERIFIED_NUMBERS: the paper's single source of truth", "",
         "Generated by `paper/verify/build_verified_numbers.py` at %s." % time.strftime("%Y-%m-%d %H:%M:%S %Z"),
         "Command: `%s`. Do not edit by hand: change the producing script and re-run `paper/verify/run_all.sh`." %
         command, "",
         "- **Inputs:** " + "; ".join("`%s` (%d entries, sha256 %s...)" % (k, v["n_entries"], v["sha256"][:12])
                                       for k, v in sorted(inputs.items())) + ".",
         "- **Missing inputs (not yet written):** " + (", ".join("`%s`" % m for m in missing) if missing else "none")
         + ".",
         "- **ECE, one definition everywhere:** top-label ECE with 10 equal-width bins on [0, 1] (bin k = [k/10, "
         "(k+1)/10), 1.0 in the last bin): sum over bins of (bin share) x |accuracy - mean confidence| "
         "(`vcdm_typed/eval_typed.ece`). The benchmark's equal-mass ECE appears only under ids ending `ece_em`.",
         "- **Rounding:** half up, from the exact value (k/n as a fraction when an entry gives both; otherwise the "
         "shortest decimal of the stored float). Display: metrics 3 decimals; signed differences with sign and 3 "
         "decimals; shares as percent with 1 decimal plus the count; counts with thousands separators; temperatures "
         "2 decimals; never fewer decimals than the tree printed for the same number.",
         "- **Match:** the value rounded to the tree's printed precision (a percent in the tree compares the percent): "
         "`match` or `changed`; `new` = no tree value; `unsourced` = no artifact holds the number; `manual` = the "
         "tree's text is not one number (compare by hand).",
         "- **Status:** `pre-registered` = fixed in advance by a frozen SPEC or EXPECTATIONS file; `measured` = the "
         "outcome of an analysis fixed in advance; `post hoc` = computed after seeing results (all new checks, "
         "diagnostics, the leave-one-dataset-out addendum, the constant guess); `config` = a design or configuration "
         "fact.",
         "- **Code alias -> paper term** (aliases may appear only in the source, keys, recipe and note columns): " +
         "; ".join("%s -> %s" % kv for kv in GLOSSARY) + ".", ""]
    counts = {}
    for e in entries:
        counts[e["match"]] = counts.get(e["match"], 0) + 1
    L.append("Entries: %d (%s)." % (len(entries), ", ".join("%s %d" % kv for kv in sorted(counts.items()))))
    L += ["", "## Changed vs. the locked tree", ""]
    ch = [e for e in entries if e["match"] == "changed"]
    if ch:
        L += ["| id | paper term | tree -> verified | source | note |", "|---|---|---|---|---|"]
        for e in ch:
            L.append("| %s | %s | %s -> %s | %s | %s |" % (cell(e["id"]), cell(e["paper_term"]),
                                                           cell(e["tree_value"]), cell(e["display"]),
                                                           cell(e["source"]), cell(e["note"])))
    else:
        L.append("None.")
    man = [e for e in entries if e["match"] == "manual"]
    if man:
        L += ["", "Tree values that are not one number (compare by hand):", ""]
        L += ["- %s: tree `%s`, verified %s" % (e["id"], e["tree_value"], e["display"]) for e in man]
    L += ["", "## Unsourced", ""]
    un = [e for e in entries if e["match"] == "unsourced"]
    if un:
        L += ["| id | paper term | tree value | where we looked |", "|---|---|---|---|"]
        for e in un:
            L.append("| %s | %s | %s | %s |" % (cell(e["id"]), cell(e["paper_term"]), cell(e["tree_value"]),
                                                cell(e["note"])))
    else:
        L.append("None.")
    groups = {}
    for e in entries:
        groups.setdefault(section_group(e["section"]), []).append(e)
    for sec in SECTION_ORDER:
        rows = groups.get(sec)
        if not rows:
            continue
        L += ["", "## %s" % sec, "",
              "| id | paper term | value | n (k/n) | 95 % CI (unit) | status | tree value | match | source :: keys | "
              "recipe |", "|---|---|---|---|---|---|---|---|---|---|"]
        for e in rows:
            ci = ("%s (%s)" % (e["display_ci"], e["ci_unit"])) if e["display_ci"] else ""
            L.append("| %s |" % " | ".join(cell(x) for x in (
                e["id"], e["paper_term"], e["display"], n_text(e), ci, e["status"], e["tree_value"], e["match"],
                "%s :: %s" % (e["source"], e["source_keys"]), e["recipe"] + (" Note: " + e["note"] if e["note"]
                                                                              else ""))))
    return "\n".join(L) + "\n"


def main(argv=None):
    out_dir = vc.OUT
    paths = sorted(glob.glob(os.path.join(out_dir, "*_numbers.json")))
    missing = [m for m in EXPECTED if not os.path.exists(os.path.join(out_dir, m))]
    for m in missing:
        print("missing input (not fatal): out/%s" % m, file=sys.stderr)
    try:
        entries, inputs = merge(paths)
    except MergeError as exc:
        print("MERGE REFUSED:\n" + str(exc), file=sys.stderr)
        return 1
    command = "/usr/bin/python3 -B paper/verify/build_verified_numbers.py"
    meta = {"generated": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "script": "paper/verify/build_verified_numbers.py",
            "inputs": inputs, "missing_inputs": missing, "n_entries": len(entries)}
    vc.write_json(os.path.join(out_dir, "VERIFIED_NUMBERS.json"), {"meta": meta, "entries": entries})
    vc.write_text(os.path.join(vc.PAPER, "VERIFIED_NUMBERS.md"), render_md(entries, inputs, missing, command))
    counts = {}
    for e in entries:
        counts[e["match"]] = counts.get(e["match"], 0) + 1
    print("merged %d entries from %d files: %s" % (len(entries), len(paths), counts))
    for e in entries:
        if e["match"] in ("changed", "unsourced", "manual"):
            print("  %-9s %s: tree %s -> %s" % (e["match"], e["id"], e["tree_value"], e["display"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
