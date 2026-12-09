"""Checking predictions and computing the metrics. The definitions are in the README ("Metrics"); in short:

- accuracy over ALL items of a group: a missing prediction counts as wrong; coverage = answered / items;
- noul pair accuracy: a pair counts only when both of its claims are answered correctly;
- score: exact accuracy and within-one accuracy over all score items (missing = wrong); MAE over answered items;
- with "probs" (a probability for each answer): log loss (natural log, the probability of the true answer floored
  at 1e-15), Brier score (sum over the answer space, 0-2), ECE (10 equal-width bins (0, 0.1], ..., (0.9, 1.0] on the
  top-label confidence; the top label is the most probable answer in probs, the first in answer order on ties), and
  for score the ranked probability score (RPS, divided by 4 so that it lies in 0-1). These are computed over the
  items that carry probs, and their number is reported.
"""
import math

from .data import OPERATORS, PRIMITIVES, SCOPES, answer_space, load_items, load_metadata

PROB_TOLERANCE = 1e-6
LOG_FLOOR = 1e-15
ECE_BINS = 10


class InvalidPredictions(ValueError):
    def __init__(self, errors):
        ValueError.__init__(self, "%d problem(s) in the predictions; first: %s" % (len(errors), errors[0]))
        self.errors = errors


def _answer_ok(item, answer):
    if item["primitive"] == "score":
        return isinstance(answer, int) and not isinstance(answer, bool) and answer in answer_space(item)
    return isinstance(answer, str) and answer in answer_space(item)


def _probs_errors(item, probs):
    if not isinstance(probs, dict):
        return ["probs must be an object mapping answers to probabilities"]
    keys = [str(a) for a in answer_space(item)]
    errs = []
    for k, v in probs.items():
        if k not in keys:
            errs.append("probs key %r is not an answer of this item (use %s)" % (k, ", ".join(keys)))
        elif not (isinstance(v, (int, float)) and not isinstance(v, bool)) or math.isnan(v) or math.isinf(v) or v < 0:
            errs.append("probs[%r] = %r is not a probability" % (k, v))
    if not errs:
        total = math.fsum(float(v) for v in probs.values())
        if abs(total - 1.0) > PROB_TOLERANCE:
            errs.append("probs sum to %.9g, not 1 (tolerance %g)" % (total, PROB_TOLERANCE))
    return errs


def validate_predictions(predictions, items, where=None):
    """Problems in a list of predictions (empty list = valid). `where[i]` names prediction i in messages (for
    example "line 7"); by default "prediction 1", "prediction 2", ..."""
    by_id = {it["item_id"]: it for it in items}
    errors, seen = [], set()
    for i, pred in enumerate(predictions):
        label = where[i] if where else "prediction %d" % (i + 1)
        if not isinstance(pred, dict):
            errors.append("%s: must be a JSON object" % label)
            continue
        iid = pred.get("item_id")
        if not isinstance(iid, str) or iid not in by_id:
            errors.append("%s: item_id %r is not an item of the benchmark" % (label, iid))
            continue
        if iid in seen:
            errors.append("%s: item_id %s is predicted more than once" % (label, iid))
            continue
        seen.add(iid)
        item = by_id[iid]
        label = "%s (%s)" % (label, iid)
        if "answer" not in pred:
            errors.append("%s: answer is missing" % label)
        elif not _answer_ok(item, pred["answer"]):
            errors.append("%s: answer %s is not valid for a %s item; use one of: %s"
                          % (label, _show(pred["answer"]), item["primitive"],
                             ", ".join(_show(a) for a in answer_space(item))))
        if pred.get("probs") is not None:
            errors.extend("%s: %s" % (label, e) for e in _probs_errors(item, pred["probs"]))
    return errors


def _show(v):
    return '"%s"' % v if isinstance(v, str) else repr(v)


# ---------------------------------------------------------------- metrics

def _ratio(a, b):
    return a / float(b) if b else None


def _accuracy(rows):
    """rows: [(item, prediction or None)] -> counts and accuracy (missing = wrong)."""
    answered = sum(1 for _, p in rows if p is not None)
    correct = sum(1 for it, p in rows if p is not None and p["answer"] == it["answer"])
    return {"n": len(rows), "answered": answered, "correct": correct, "accuracy": _ratio(correct, len(rows)),
            "coverage": _ratio(answered, len(rows))}


def _distribution(item, probs):
    """(probabilities in answer order, index of the true answer); answers missing from probs have probability 0."""
    space = answer_space(item)
    return [float(probs.get(str(a), 0.0)) for a in space], space.index(item["answer"])


def _ece(conf_correct):
    counts = [0] * ECE_BINS
    conf_sum = [0.0] * ECE_BINS
    hits = [0] * ECE_BINS
    for conf, correct in conf_correct:
        b = next((i for i in range(ECE_BINS) if conf <= (i + 1) / float(ECE_BINS)), ECE_BINS - 1)
        counts[b] += 1
        conf_sum[b] += conf
        hits[b] += 1 if correct else 0
    n = float(len(conf_correct))
    return sum(counts[b] / n * abs(hits[b] / float(counts[b]) - conf_sum[b] / counts[b])
               for b in range(ECE_BINS) if counts[b])


def _rps(dist, truth):
    cum, total = 0.0, 0.0
    for k in range(len(dist) - 1):
        cum += dist[k]
        total += (cum - (1.0 if truth <= k else 0.0)) ** 2
    return total / (len(dist) - 1)


def _probability_metrics(rows, n_group, with_rps=False):
    """rows: [(distribution, true index)] of the items with probs; n_group = items in the group."""
    out = {"n": len(rows), "coverage": _ratio(len(rows), n_group), "log_loss": None, "brier": None, "ece": None}
    if with_rps:
        out["rps"] = None
    if not rows:
        return out
    n = float(len(rows))
    out["log_loss"] = sum(-math.log(max(d[t], LOG_FLOOR)) for d, t in rows) / n
    out["brier"] = sum(sum((p - (1.0 if k == t else 0.0)) ** 2 for k, p in enumerate(d)) for d, t in rows) / n
    out["ece"] = _ece([(max(d), d.index(max(d)) == t) for d, t in rows])
    if with_rps:
        out["rps"] = sum(_rps(d, t) for d, t in rows) / n
    return out


def evaluate(predictions, data_dir=None, items=None):
    """Metrics for `predictions` (an iterable of {"item_id", "answer", optional "probs"} dicts) against the items of
    the benchmark (`items`, or the data in data_dir, default: the bundled data). Raises InvalidPredictions (a
    ValueError with .errors) when the predictions are not valid. Returns a dict; see format_report()."""
    dataset = None
    if items is None:
        items = load_items(data_dir)
        meta = load_metadata(data_dir)
        dataset = {k: meta.get(k) for k in ("name", "version", "validated")}
        dataset["items_sha256"] = meta.get("files", {}).get("items.jsonl", {}).get("sha256")
    predictions = list(predictions)
    errors = validate_predictions(predictions, items)
    if errors:
        raise InvalidPredictions(errors)
    by_id = {p["item_id"]: p for p in predictions}
    rows = [(it, by_id.get(it["item_id"])) for it in items]

    acc = {"overall": _accuracy(rows)}
    for field, values in (("primitive", PRIMITIVES), ("scope", SCOPES), ("operator", OPERATORS)):
        acc[field] = {v: _accuracy([r for r in rows if r[0][field] == v]) for v in values
                      if any(r[0][field] == v for r in rows)}

    pairs = {}
    for it, p in rows:
        if it["primitive"] == "noul":
            pairs.setdefault(it["pair_id"], []).append(p is not None and p["answer"] == it["answer"])
    pair_correct = sum(1 for ok in pairs.values() if all(ok))

    score_rows = [(it, p) for it, p in rows if it["primitive"] == "score"]
    answered = [(it, p) for it, p in score_rows if p is not None]
    score = {"n": len(score_rows), "answered": len(answered),
             "exact_accuracy": _ratio(sum(1 for it, p in answered if p["answer"] == it["answer"]), len(score_rows)),
             "within_one_accuracy": _ratio(sum(1 for it, p in answered if abs(p["answer"] - it["answer"]) <= 1),
                                           len(score_rows)),
             "mae": _ratio(sum(abs(p["answer"] - it["answer"]) for it, p in answered), len(answered))}

    with_probs = [(it, _distribution(it, p["probs"])) for it, p in rows
                  if p is not None and p.get("probs") is not None]
    probabilities = None
    if with_probs:
        probabilities = {"overall": _probability_metrics([d for _, d in with_probs], len(rows)), "primitive": {}}
        for prim in PRIMITIVES:
            n_group = sum(1 for it, _ in rows if it["primitive"] == prim)
            if n_group:
                probabilities["primitive"][prim] = _probability_metrics(
                    [d for it, d in with_probs if it["primitive"] == prim], n_group, with_rps=prim == "score")

    return {"dataset": dataset, "n_items": len(rows), "n_predicted": len(by_id),
            "coverage": _ratio(len(by_id), len(rows)), "accuracy": acc,
            "noul_pairs": {"n": len(pairs), "correct": pair_correct, "accuracy": _ratio(pair_correct, len(pairs))},
            "score": score, "probabilities": probabilities}


# ---------------------------------------------------------------- text table

def _f(v, digits=3):
    return "-" if v is None else "%.*f" % (digits, v)


def format_report(report):
    lines = []
    ds = report.get("dataset")
    if ds:
        lines.append("%s %s%s" % (ds.get("name"), ds.get("version"),
                                  "" if ds.get("validated") else "  (draft: annotations not yet validated)"))
    lines.append("predictions for %d of %d items (coverage %s)"
                 % (report["n_predicted"], report["n_items"], _f(report["coverage"])))
    lines.append("")
    lines.append("Accuracy (a missing prediction counts as wrong)")
    lines.append("%-24s %7s %9s %8s %9s" % ("", "items", "answered", "correct", "accuracy"))

    def acc_line(name, a):
        lines.append("%-24s %7d %9d %8d %9s" % (name, a["n"], a["answered"], a["correct"], _f(a["accuracy"])))

    acc = report["accuracy"]
    acc_line("overall", acc["overall"])
    for field in ("primitive", "scope", "operator"):
        for v, a in acc[field].items():
            acc_line("%s = %s" % (field, v), a)
    pr = report["noul_pairs"]
    lines.append("%-24s %7d %9s %8d %9s" % ("noul pairs (both right)", pr["n"], "", pr["correct"], _f(pr["accuracy"])))
    sc = report["score"]
    lines.append("")
    lines.append("Score items: %d (answered %d) | exact %s | within one %s | MAE %s (over answered)"
                 % (sc["n"], sc["answered"], _f(sc["exact_accuracy"]), _f(sc["within_one_accuracy"]),
                    _f(sc["mae"])))
    prob = report["probabilities"]
    lines.append("")
    if prob is None:
        lines.append("Probabilities: none given (add \"probs\" to the predictions for log loss, Brier, ECE, RPS)")
    else:
        lines.append("Probabilities (over the items that carry probs)")
        lines.append("%-24s %7s %9s %8s %8s %8s %8s" % ("", "n", "coverage", "log loss", "Brier", "ECE", "RPS"))
        groups = [("overall", prob["overall"])] + [("primitive = %s" % k, v) for k, v in prob["primitive"].items()]
        for name, m in groups:
            lines.append("%-24s %7d %9s %8s %8s %8s %8s" % (name, m["n"], _f(m["coverage"]), _f(m["log_loss"], 4),
                                                            _f(m["brier"], 4), _f(m["ece"], 4),
                                                            _f(m.get("rps"), 4)))
    return "\n".join(lines)
