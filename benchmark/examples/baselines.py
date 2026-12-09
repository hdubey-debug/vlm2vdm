"""Chance levels: two baselines that never look at a video, scored with the package's evaluate().

    python examples/baselines.py [--data-dir DIR] [--seed 0] [--out-dir DIR]

random    a uniformly random answer for each item, with uniform probabilities over its answer space.
majority  for each kind of item (noul, choice, score), its most frequent true answer (the first in answer order on
          ties), with probabilities equal to that kind's answer frequencies. It reads the answers of the data, so it
          is a reference point, not a model.

With --out-dir the predictions are also written as JSONL, ready for `film15 evaluate`.
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # works without installing

import random  # noqa: E402

import film15  # noqa: E402
from film15.data import answer_space  # noqa: E402
from film15.metrics import format_report  # noqa: E402


def random_baseline(items, seed=0):
    rng = random.Random(seed)
    preds = []
    for it in items:
        space = answer_space(it)
        preds.append({"item_id": it["item_id"], "answer": rng.choice(space),
                      "probs": {str(a): 1.0 / len(space) for a in space}})
    return preds


def majority_baseline(items):
    freq = collections.defaultdict(collections.Counter)
    for it in items:
        freq[it["primitive"]][it["answer"]] += 1
    preds = []
    for it in items:
        space, counts = answer_space(it), freq[it["primitive"]]
        total = float(sum(counts.values()))
        top = max(space, key=lambda a: (counts[a], -space.index(a)))
        preds.append({"item_id": it["item_id"], "answer": top, "probs": {str(a): counts[a] / total for a in space}})
    return preds


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", help="data folder (default: the bundled data)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random baseline")
    ap.add_argument("--out-dir", help="also write the predictions here as JSONL")
    args = ap.parse_args(argv)
    items = film15.load_items(args.data_dir)
    for name, preds in (("random", random_baseline(items, args.seed)), ("majority", majority_baseline(items))):
        if args.out_dir:
            os.makedirs(args.out_dir, exist_ok=True)
            path = os.path.join(args.out_dir, name + ".jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.writelines(json.dumps(p) + "\n" for p in preds)
            print("wrote %s" % path)
        print("=" * 30 + " %s baseline " % name + "=" * 30)
        print(format_report(film15.evaluate(preds, data_dir=args.data_dir)))
        print("")
    return 0


if __name__ == "__main__":
    sys.exit(main())
