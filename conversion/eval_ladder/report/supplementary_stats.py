#!/usr/bin/env python3
"""Supplementary statistics for the report (main session; NOT part of the frozen evaluation, nothing is fitted).

From results/preds_<type>.npz (the frozen variants' per-row probabilities):
  (a) 30f - 16f paired differences (same items) in accuracy and log loss, per variant;
  (b) hit - miss (4f) and local - global (8f, 4f) differences in accuracy and mean confidence, per variant;
  (c) 0f (no frames) accuracy and the share of items answered correctly at 0f with confidence >= 0.9 (raw).
From runs/run_a rows: (d) kept mass (probability on the candidate tokens) per type x rung.
95 % CIs: 1,000 clip resamples (seed 0), every statistic recomputed on each resample's rows; same decision rule as
the evaluation (most probable candidate, a tie to the later one).
  python3 report/supplementary_stats.py --results results --run_a runs/run_a > report/supplementary_stats.md
"""
import argparse
import glob
import json
import os

import numpy as np

B, SEED = 1000, 0


def dec(p, n):
    return n - 1 - np.argmax(p[:, :n][:, ::-1], axis=1)


def per_row(p, lab, n):
    d = dec(p, n)
    conf = p[np.arange(len(p)), d]
    return (d == lab).astype(float), conf, -np.log(np.clip(p[np.arange(len(p)), lab], 1e-12, None))


def boot_weights(clips):
    u, inv = np.unique(clips, return_inverse=True)
    rng = np.random.default_rng(SEED)
    W = np.zeros((B, len(clips)))
    for b in range(B):
        cnt = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))
        W[b] = cnt[inv]
    return W


def wmean(x, w):
    s = w.sum(axis=-1)
    return (w * x).sum(axis=-1) / np.where(s > 0, s, np.nan)


def fmt(point, draws):
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    s = lambda v: ("+" if v >= 0 else "−") + "%.3f" % abs(v)
    return "%s [%s, %s]%s" % (s(point), s(lo), s(hi), "" if lo <= 0 <= hi else " *")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--run_a", default="runs/run_a")
    a = ap.parse_args()
    R = json.load(open(os.path.join(a.results, "results.json")))
    print("# Supplementary statistics (main session; not part of the frozen evaluation)\n")
    print("`*` = 95 % CI excludes 0; 1,000 clip resamples, seed 0.\n")
    for ty in ("noul", "choice", "score"):
        z = np.load(os.path.join(a.results, "preds_%s.npz" % ty))
        V = R["types"][ty]["variants"]
        flagged = set(R["types"][ty].get("flagged_at_v30") or [])
        view, lab, n = z["view"], z["label"], int(z["n_cand"].max())
        print("## %s\n" % ty)
        # (a) 30f - 16f, paired by item
        i30, i16 = np.where(view == "v30")[0], np.where(view == "full_d")[0]
        o30, o16 = np.argsort(z["item_id"][i30]), np.argsort(z["item_id"][i16])
        i30, i16 = i30[o30], i16[o16]
        assert (z["item_id"][i30] == z["item_id"][i16]).all()
        W = boot_weights(z["video_id"][i16])
        rows = []
        for v in V:
            if np.isnan(z["p__" + v][i30]).any():
                continue
            c30, _, l30 = per_row(z["p__" + v][i30], lab[i30], n)
            c16, _, l16 = per_row(z["p__" + v][i16], lab[i16], n)
            da, dl = c30 - c16, l30 - l16
            rows.append("| %s%s | %s | %s |" % (v, "†" if v in flagged else "", fmt(da.mean(), wmean(da, W)),
                                                fmt(dl.mean(), wmean(dl, W))))
        print("### (a) 30f − 16f, same items (n = %d)\n" % len(i16))
        print("| variant | accuracy | log loss |\n|---|---|---|")
        print("\n".join(rows) + "\n")
        # (b) evidence differences
        if (z["scope"] == "local").any():
            print("### (b) evidence differences: accuracy / mean confidence\n")
            hdr = ["hit − miss, 4f", "local − global, 8f", "local − global, 4f"]
            print("| variant | " + " | ".join("%s: acc" % h + " | " + "%s: conf" % h for h in hdr) + " |")
            print("|---|" + "---|" * (2 * len(hdr)))
            specs = [("full_s", "hit"), ("full_m", "scope"), ("full_s", "scope")]
            cache = {}
            for vw, _ in specs:
                if vw not in cache:
                    idx = np.where(view == vw)[0]
                    cache[vw] = (idx, boot_weights(z["video_id"][idx]))
            ns = []
            for v in V:
                cells = []
                for vw, kind in specs:
                    idx, Wv = cache[vw]
                    corr, conf, _ = per_row(z["p__" + v][idx], lab[idx], n)
                    sc = z["scope"][idx]
                    if kind == "hit":
                        g1 = (sc == "local") & (z["hit"][idx] == 1)
                        g0 = (sc == "local") & (z["hit"][idx] == 0)
                    else:
                        g1, g0 = sc == "local", sc == "global"
                    if v == V[0]:
                        ns.append("%s %s: %d vs %d rows" % (vw, kind, g1.sum(), g0.sum()))
                    for x in (corr, conf):
                        pt = x[g1].mean() - x[g0].mean()
                        d1 = (Wv * (x * g1)).sum(1) / (Wv * g1).sum(1)
                        d0 = (Wv * (x * g0)).sum(1) / (Wv * g0).sum(1)
                        cells.append(fmt(pt, d1 - d0))
                print("| %s | %s |" % (v, " | ".join(cells)))
            print("\nCell sizes: " + "; ".join(ns) + "\n")
        # (c) 0f accuracy and confident blind answers (raw)
        i0 = np.where(view == "none")[0]
        corr, conf, _ = per_row(z["p__raw"][i0], lab[i0], n)
        print("### (c) no frames (0f), raw: accuracy %.3f; correct with confidence >= 0.9: %d of %d items (%.1f %%)\n"
              % (corr.mean(), int(((corr == 1) & (conf >= 0.9)).sum()), len(i0),
                 100 * ((corr == 1) & (conf >= 0.9)).mean()))
    # (d) kept mass
    km = {}
    for f in sorted(glob.glob(os.path.join(a.run_a, "typed_shard*of*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            km.setdefault((r["type"], r["view"]), []).append(r["kept_mass"])
    print("## (d) kept mass = probability on the candidate tokens (run A): median / share < 0.9 / share < 0.5\n")
    views = ("v30", "full_d", "full_m", "full_s", "none")
    print("| type | " + " | ".join(views) + " |\n|---|" + "---|" * len(views))
    for ty in ("noul", "choice", "score"):
        cells = []
        for vw in views:
            x = np.array(km[(ty, vw)])
            cells.append("%.3f / %.3f / %.3f" % (np.median(x), (x < 0.9).mean(), (x < 0.5).mean()))
        print("| %s | %s |" % (ty, " | ".join(cells)))


if __name__ == "__main__" and not os.environ.get("VS_BEST_ONLY"):
    main()


def vs_best(results="results"):
    """(e) trained-rung pool: every variant minus the variant with the lowest log loss, paired by row (log loss and
    accuracy), 1,000 clip resamples (seed 0)."""
    R = json.load(open(os.path.join(results, "results.json")))
    print("\n## (e) trained rungs pooled: each variant − the lowest-log-loss variant (paired rows)\n")
    for ty in ("noul", "choice", "score"):
        z = np.load(os.path.join(results, "preds_%s.npz" % ty))
        V = R["types"][ty]["variants"]
        idx = np.where(np.isin(z["view"], ("full_d", "full_m", "full_s", "none")))[0]
        lab, n = z["label"][idx], int(z["n_cand"].max())
        W = boot_weights(z["video_id"][idx])
        per = {v: per_row(z["p__" + v][idx], lab, n) for v in V}
        best = min(V, key=lambda v: per[v][2].mean())
        print("### %s: lowest log loss = %s (%.3f)\n" % (ty, best, per[best][2].mean()))
        print("| variant | log loss − best | accuracy − best |\n|---|---|---|")
        for v in V:
            if v == best:
                continue
            dl = per[v][2] - per[best][2]
            da = per[v][0] - per[best][0]
            print("| %s | %s | %s |" % (v, fmt(dl.mean(), wmean(dl, W)), fmt(da.mean(), wmean(da, W))))
        print()


if __name__ == "__main__":
    vs_best()


def e2_pairs(results="results"):
    """(f) post-hoc paired comparisons of E2 with Exp 1 head D and with one temperature (log loss, accuracy), per rung
    and on the trained pool; same resampling as above. Different training data: descriptive, not pre-registered."""
    R = json.load(open(os.path.join(results, "results.json")))
    print("\n## (f) E2 − Exp 1 head D and E2 − T_global, paired rows (post hoc)\n")
    cells = [("30f", ("v30",)), ("16f", ("full_d",)), ("8f", ("full_m",)), ("4f", ("full_s",)), ("0f", ("none",)),
             ("trained 4", ("full_d", "full_m", "full_s", "none"))]
    for ty in ("noul", "choice", "score"):
        z = np.load(os.path.join(results, "preds_%s.npz" % ty))
        n = int(z["n_cand"].max())
        print("### %s\n" % ty)
        print("| comparison | " + " | ".join(c for c, _ in cells) + " |\n|---|" + "---|" * len(cells))
        for other in ("D_s3", "T_global"):
            for k, j in (("log loss", 2), ("accuracy", 0)):
                row = []
                for _, views in cells:
                    idx = np.where(np.isin(z["view"], views))[0]
                    W = boot_weights(z["video_id"][idx])
                    a = per_row(z["p__E2_s3"][idx], z["label"][idx], n)[j]
                    b = per_row(z["p__" + other][idx], z["label"][idx], n)[j]
                    d = a - b
                    row.append(fmt(d.mean(), wmean(d, W)))
                print("| E2 − %s: %s | %s |" % (other, k, " | ".join(row)))
        print()


if __name__ == "__main__":
    e2_pairs()
