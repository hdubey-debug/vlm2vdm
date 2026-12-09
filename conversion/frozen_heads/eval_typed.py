"""SPEC §8 evaluation of the typed heads (CPU only).

Metrics (one row = one item under one view; p = probabilities over the candidates or levels, rows sum to 1):
  decision        the most probable candidate; a tie goes to the later candidate, so Noul says yes at p(yes) = .5
                  (the Milestone 2 rule)
  accuracy        share of rows whose decision is the label
  log loss        -log p(label), p clipped at 1e-12 (analyze.py)
  Brier           Noul: (p(yes) - y)^2 (Milestone 2); Choice, Score: sum over candidates of (p_i - 1[i = label])^2
  ECE             top-label confidence max_i p_i, 10 equal-width bins on [0, 1] (analyze.ece: bin k = [k/10,
                  (k+1)/10), 1.0 in the last bin): sum over bins of (bin share) |accuracy - mean confidence|
  AUROC           Noul: ranking of p(yes) against the label (ties count half)
  Score only      expected level sum_l l p(l) (levels 0-based) and its Spearman correlation with the raw label
                  (count or MOS); ranked probability score sum_{k=1}^{L-1} (F_k - O_k)^2 (F, O cumulative over the
                  levels; for L = 2 the binary Brier); exact-level accuracy = most probable level is the label (the
                  same number as accuracy)
Bootstrap: 1,000 resamples of videos (analyze.video_counts, seed 0); in a resample a statistic is the mean over the
drawn videos' rows (with multiplicity); 95 % percentile intervals. Head differences use per-row differences.
Evidence tests (NExT-QA test; Noul and Choice): (a) halves: items whose NExT-GQA evidence lies wholly in one half
of the 16-frame grid (boundary halfway between frames 7 and 8; gemini_ablation_v2.py's rule): the view of that half
= hit, the other half's view of the same density = miss; (b) win4: an item's two 4-frame windows, hit = a frame time
inside a span, miss = every span outside the window's time range, other windows unused (evidence_window_check.py);
pairs = items with one hit and one miss window. Paired changes hit - miss of accuracy and confidence, by video.
Fixed-family check: grid (trained) views against never-trained views: metrics per group, and the overconfidence
(mean confidence - accuracy) per group and its change never - grid, video bootstrap.
"""
import json
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
PKG_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PKG_DIR)
import heads_typed as ht  # noqa: E402  (puts ../vlm2vcdm on the path)
import analyze  # noqa: E402

EPS = 1e-12
N_BINS = 10
N_BOOT, BOOT_SEED = 1000, 0
SERIES = "#2a78d6"                      # dataviz reference palette, categorical slot 1 (validated, light)
INK, INK2, RULE = "#0b0b0b", "#52514e", "#c9c8c3"


# ---------------------------------------------------------------- metrics

def decisions(p):
    """Index of the most probable candidate; ties go to the later candidate."""
    p = np.asarray(p, dtype=np.float64)
    return p.shape[1] - 1 - np.argmax(p[:, ::-1], axis=1)


def row_scores(p, label, type_):
    """Per-row correct (0/1), top-label confidence, log loss and Brier score."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(label, dtype=int)
    rows = np.arange(len(y))
    onehot = np.zeros_like(p)
    onehot[rows, y] = 1.0
    brier = (p[:, 1] - y) ** 2 if type_ == "noul" else np.sum((p - onehot) ** 2, axis=1)
    return {"correct": (decisions(p) == y).astype(float), "conf": p.max(axis=1),
            "log_loss": -np.log(np.clip(p[rows, y], EPS, 1.0)), "brier": brier}


def ece(conf, correct, n_bins=N_BINS):
    return analyze.ece(conf, correct, None, n_bins)


def auroc(score, y):
    """Area under the ROC curve from ranks (ties get average ranks, i.e. count half)."""
    from scipy.stats import rankdata
    score = np.asarray(score, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if not n1 or not n0:
        return None
    r = rankdata(score)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b)[0])


def expected_level(p):
    p = np.asarray(p, dtype=np.float64)
    return p @ np.arange(p.shape[1])


def rps(p, label):
    """Per-row ranked probability score sum_{k=1}^{L-1} (F_k - O_k)^2 (unnormalised)."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(label, dtype=int)
    F = np.cumsum(p, axis=1)[:, :-1]
    O = (np.arange(p.shape[1] - 1)[None, :] >= y[:, None]).astype(float)
    return np.sum((F - O) ** 2, axis=1)


def metrics(p, label, type_, raw_label=None, n_bins=N_BINS):
    """SPEC §8 metrics of one set of rows (see the module docstring)."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(label, dtype=int)
    if not len(y):
        return {"n": 0}
    rs = row_scores(p, y, type_)
    out = {"n": int(len(y)), "accuracy": float(rs["correct"].mean()), "log_loss": float(rs["log_loss"].mean()),
           "brier": float(rs["brier"].mean()), "ece": ece(rs["conf"], rs["correct"], n_bins),
           "mean_conf": float(rs["conf"].mean())}
    if type_ == "noul":
        out["auroc"] = auroc(p[:, 1], y)
    if type_ == "score":
        out["rps"] = float(rps(p, y).mean())
        out["exact_level_accuracy"] = out["accuracy"]
        out["mean_expected_level"] = float(expected_level(p).mean())
        if raw_label is not None:
            raw = np.asarray(raw_label, dtype=np.float64)
            ok = np.isfinite(raw)
            out["spearman"] = spearman(expected_level(p)[ok], raw[ok]) if ok.sum() > 2 else None
    return out


# ---------------------------------------------------------------- bootstrap over videos

def boot_counts(video_id, n_boot=N_BOOT, seed=BOOT_SEED):
    """(row -> video index, [n_boot, n_videos] draw counts): analyze.video_counts over the sorted videos."""
    vids = sorted(set(np.asarray(video_id).tolist()))
    pos = {v: i for i, v in enumerate(vids)}
    vidx = np.array([pos[v] for v in np.asarray(video_id).tolist()], dtype=int)
    return vidx, analyze.video_counts(len(vids), n_boot, seed)


def _interval(draws):
    draws = np.asarray(draws, dtype=np.float64)
    draws = draws[np.isfinite(draws)]
    if not len(draws):
        return [None, None]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def _draws(values, m, vidx, counts):
    w = counts[:, vidx[m]]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w @ values[m]) / w.sum(axis=1)


def boot_diff(d, video_id, masks=None, n_boot=N_BOOT, seed=BOOT_SEED):
    """Mean of the per-row values d and its 95 % video-bootstrap interval for each (name, mask)."""
    d = np.asarray(d, dtype=np.float64)
    masks = [("pooled", np.ones(len(d), dtype=bool))] if masks is None else masks
    vidx, counts = boot_counts(video_id, n_boot, seed)
    out = {}
    for name, m in masks:
        m = np.asarray(m, dtype=bool)
        if not m.any():
            continue
        out[name] = {"point": float(d[m].mean()), "ci95": _interval(_draws(d, m, vidx, counts)), "n": int(m.sum())}
    return out


# ---------------------------------------------------------------- evidence tests

def frame_times(meta_path):
    """Times (s) of the 16 cached frames: frame_indices / fps of the cache's .json."""
    with open(meta_path) as f:
        m = json.load(f)
    return np.array(m["frame_indices"], dtype=np.float64) / float(m["fps"])


def half_with_evidence(spans, t16):
    """'left' / 'right' when every span lies in one half of the grid (boundary halfway between frames 7 and 8),
    None when the evidence straddles the boundary."""
    mid = (t16[7] + t16[8]) / 2.0
    lo, hi = min(b for b, _ in spans), max(e for _, e in spans)
    if hi <= mid:
        return "left"
    if lo >= mid:
        return "right"
    return None


def window_arm(spans, t):
    """'hit' if a shown frame's time lies inside a span, 'miss' if every span lies outside [min t, max t], else None."""
    t = np.asarray(t, dtype=np.float64)
    if any(b <= x <= e for x in t for b, e in spans):
        return "hit"
    if all(e < t.min() or b > t.max() for b, e in spans):
        return "miss"
    return None


def halves_pairs(item_id, view, spans_by_item, times_by_item, densities=("d", "m", "s")):
    """{density: [n_pairs, 2] (hit row, miss row)}: items whose evidence lies wholly in one half; hit = that half's
    view <half>_<density>, miss = the other half's view of the same density."""
    row = {(it, v): i for i, (it, v) in enumerate(zip(np.asarray(item_id).tolist(), np.asarray(view).tolist()))}
    out = {dn: [] for dn in densities}
    for it in sorted(set(np.asarray(item_id).tolist())):
        spans = spans_by_item.get(it)
        if not spans:
            continue
        side = half_with_evidence(spans, times_by_item[it])
        if side is None:
            continue
        other = "right" if side == "left" else "left"
        for dn in densities:
            h, m = row.get((it, "%s_%s" % (side, dn))), row.get((it, "%s_%s" % (other, dn)))
            if h is not None and m is not None:
                out[dn].append((h, m))
    return {dn: np.array(v, dtype=int).reshape(-1, 2) for dn, v in out.items()}


def win4_pairs(item_id, view, positions, spans_by_item, times_by_item, views=("win4_0", "win4_1")):
    """[n_pairs, 2] (hit row, miss row): items with one window holding evidence and one missing it."""
    arms = {}
    for i, (it, v) in enumerate(zip(np.asarray(item_id).tolist(), np.asarray(view).tolist())):
        if v not in views:
            continue
        spans = spans_by_item.get(it)
        if not spans:
            continue
        pos = np.asarray(positions[i], dtype=int)
        pos = pos[pos >= 0]
        arms.setdefault(it, {})[v] = (i, window_arm(spans, times_by_item[it][pos]))
    pairs = []
    for it in sorted(arms):
        if len(arms[it]) != len(views):
            continue
        hits = [r for r, a in arms[it].values() if a == "hit"]
        misses = [r for r, a in arms[it].values() if a == "miss"]
        if len(hits) == 1 and len(misses) == 1:
            pairs.append((hits[0], misses[0]))
    return np.array(pairs, dtype=int).reshape(-1, 2)


def paired_evidence(conf, correct, pairs, video_id, n_boot=N_BOOT, seed=BOOT_SEED):
    """Hit - miss changes of accuracy and confidence over the pairs, with video-bootstrap intervals."""
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    if not len(pairs):
        return {"n_pairs": 0, "n_videos": 0}
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    h, m = pairs[:, 0], pairs[:, 1]
    vid = np.asarray(video_id)[h]
    return {"n_pairs": int(len(pairs)), "n_videos": int(len(set(vid.tolist()))),
            "hit_accuracy": float(correct[h].mean()), "miss_accuracy": float(correct[m].mean()),
            "hit_confidence": float(conf[h].mean()), "miss_confidence": float(conf[m].mean()),
            "d_accuracy": boot_diff(correct[h] - correct[m], vid, n_boot=n_boot, seed=seed)["pooled"],
            "d_confidence": boot_diff(conf[h] - conf[m], vid, n_boot=n_boot, seed=seed)["pooled"]}


# ---------------------------------------------------------------- fixed-family check

def fixed_family(p, label, view, video_id, type_, grid_views=ht.GRID_VIEWS, never_views=ht.NEVER_TRAINED_VIEWS,
                 raw_label=None, n_boot=N_BOOT, seed=BOOT_SEED):
    """Metrics on the grid (trained) views and on the never-trained views; overconfidence = mean confidence -
    accuracy per group and never - grid, with video-bootstrap intervals (the same resamples for both groups)."""
    view = np.asarray(view)
    y = np.asarray(label, dtype=int)
    raw = None if raw_label is None else np.asarray(raw_label, dtype=np.float64)
    g, nv = np.isin(view, list(grid_views)), np.isin(view, list(never_views))
    sub = lambda m: metrics(p[m], y[m], type_, None if raw is None else raw[m])  # noqa: E731
    out = {"grid_views": [v for v in grid_views if (view == v).any()],
           "never_views": [v for v in never_views if (view == v).any()],
           "grid": sub(g) if g.any() else None, "never_trained": sub(nv) if nv.any() else None,
           "per_never_view": {v: sub(view == v) for v in never_views if (view == v).any()}}
    if not (g.any() and nv.any()):
        return out
    rs = row_scores(p, y, type_)
    over = rs["conf"] - rs["correct"]
    vidx, counts = boot_counts(video_id, n_boot, seed)
    dg, dn = _draws(over, g, vidx, counts), _draws(over, nv, vidx, counts)
    out["overconfidence"] = {"grid": {"point": float(over[g].mean()), "ci95": _interval(dg)},
                             "never": {"point": float(over[nv].mean()), "ci95": _interval(dn)},
                             "never_minus_grid": {"point": float(over[nv].mean() - over[g].mean()),
                                                  "ci95": _interval(dn - dg)}}
    return out


# ---------------------------------------------------------------- figures

def reliability_figure(stem, panels, title, n_bins=N_BINS):
    """Reliability diagrams, one column per (name, top-label confidence, correct): accuracy against mean confidence
    per bin (top) and the share of rows per bin (bottom). Writes <stem>.pdf and <stem>.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = len(panels)
    fig, axes = plt.subplots(2, k, figsize=(2.5 * k + 0.4, 3.9), squeeze=False, sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for j, (name, conf, corr) in enumerate(panels):
        conf = np.asarray(conf, dtype=np.float64)
        corr = np.asarray(corr, dtype=np.float64)
        b = analyze.bin_index(conf, n_bins)
        xs, ys = [], []
        share = np.bincount(b, minlength=n_bins) / max(len(conf), 1)
        for i in range(n_bins):
            m = b == i
            if m.any():
                xs.append(conf[m].mean())
                ys.append(corr[m].mean())
        top, bot = axes[0, j], axes[1, j]
        top.plot([0, 1], [0, 1], color=RULE, lw=1.0, ls="--", zorder=1)
        top.plot(xs, ys, color=SERIES, lw=2.0, marker="o", ms=4.5, zorder=3)
        top.set_xlim(0, 1)
        top.set_ylim(0, 1)
        top.set_title(name, fontsize=9, color=INK)
        top.text(0.04, 0.95, "ECE %.3f\nn %d" % (ece(conf, corr, n_bins), len(conf)), transform=top.transAxes,
                 ha="left", va="top", fontsize=7.5, color=INK2)
        bot.bar(edges[:-1], share, width=1.0 / n_bins, align="edge", color=INK2, alpha=0.55, edgecolor="white",
                linewidth=1.0)
        bot.set_ylim(0, max(0.05, float(share.max()) * 1.15))
        bot.set_xlabel("confidence", fontsize=8, color=INK2)
        for ax in (top, bot):
            ax.tick_params(labelsize=7, colors=INK2)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color(RULE)
            ax.grid(axis="y", color=RULE, lw=0.4, alpha=0.6)
        if j == 0:
            top.set_ylabel("accuracy", fontsize=8, color=INK2)
            bot.set_ylabel("share", fontsize=8, color=INK2)
    fig.suptitle(title, fontsize=9.5, color=INK)
    fig.tight_layout()
    paths = [stem + ".pdf", stem + ".png"]
    os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)
    fig.savefig(paths[0])
    fig.savefig(paths[1], dpi=150)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------- the driver for a SPEC §6 run

SPANS_TEST = (os.environ.get("VLM2VDM_ROOT", ".") + "/04-benchmarks-and-evaluation/research/"
              "video_judgment_first_principles_2026-11-12/data/nextgqa_spans/gsub_test.json")
SHIPPED = ("raw", "T_global", "T_view", "A_s3", "D_s3")


def load_items(items_dir):
    """{item_id: item} from every items_*.jsonl in items_dir (SPEC §1)."""
    import glob
    out = {}
    for p in sorted(glob.glob(os.path.join(items_dir, "items_*.jsonl"))):
        with open(p) as f:
            for line in f:
                if line.strip():
                    it = json.loads(line)
                    out[it["item_id"]] = it
    return out


def nextqa_video_qid(item_id):
    """(video, qid) of a NExT-QA Noul or Choice item id (SPEC §1 patterns), else None."""
    import re
    m = re.match(r"^nextqa_(?:noul|choice)_(\d+)_(\d+)(?:_(?:true|false))?$", item_id)
    return (m.group(1), m.group(2)) if m else None


def raw_labels(d, items):
    """Score: the raw label behind each row's level (source.count or source.mos), NaN when unknown."""
    out = np.full(len(d["label"]), np.nan)
    for i, it in enumerate(d["item_id"].tolist()):
        src = (items.get(it) or {}).get("source") or {}
        v = src.get("count", src.get("mos"))
        if v is not None:
            out[i] = float(v)
    return out


def attach_states(d, train, n_pca, option_end, n_pca_opt, standardise_e=True):
    """x = standardised PCA of the answer state fitted on the train rows; with option_end also e = PCA of the
    option-end states (fitted on the train rows' shown options; standardised unless told otherwise)."""
    sm = ht.fit_state_map(d["h"][train], n_pca)
    d["x"] = ht.project_state(d["h"], sm)
    info = {"n_pca": int(d["x"].shape[1]), "pca_explained_variance": float(sm["explained_variance"]),
            "fitted_on": "train rows of the type (%d), all views" % int(train.sum())}
    if option_end:
        valid = d["valid"]
        n, K = valid.shape
        oe = d["optend"][:, :K]
        em = ht.fit_state_map(oe[train][valid[train]], n_pca_opt)
        flat = oe.reshape(n * K, -1)
        proj = (ht.project_state(flat, em) if standardise_e else
                (np.asarray(flat, dtype=np.float64) - em["pca_mean"]) @ em["pca_components"])
        d["e"] = proj.reshape(n, K, -1)
        d["e"][~valid] = 0.0
        info["option_end"] = {"n_pca": int(d["e"].shape[2]), "standardised": bool(standardise_e),
                              "pca_explained_variance": float(em["explained_variance"])}
    return info, sm


def head_probs(form, logits):
    """{head: p} with NaN rows where a judge has no prediction (the per-view temperature on an unseen view)."""
    out = {}
    for h, lg in logits.items():
        width = lg.shape[1] if form == "choice" else lg.shape[1] + 1
        p = np.full((len(lg), width), np.nan)
        ok = ~np.isnan(lg).any(axis=1)
        if ok.any():
            p[ok] = ht.probs(form, lg[ok])
        out[h] = p
    return out


def part_masks(view):
    view = np.asarray(view)
    present = set(view.tolist())
    grid = [v for v in ht.GRID_VIEWS if v in present]
    never = [v for v in ht.NEVER_TRAINED_VIEWS if v in present]
    other = sorted(present - set(grid) - set(never))
    out = [("grid", np.isin(view, grid))] if grid else []
    if never:
        out.append(("never_trained", np.isin(view, never)))
    out.append(("all", np.ones(len(view), dtype=bool)))
    return out + [(v, view == v) for v in grid + never + other]


def comparisons(heads):
    c = [("D_s3", "A_s3"), ("D_s3", "T_view"), ("A_s3", "T_view"), ("D_s3", "T_global"), ("D_s3", "raw"),
         ("D_s3", "D"), ("A_s3", "A")]
    if "O_s3" in heads:
        c += [("O_s3", "D_s3"), ("O_s3", "O")]
    return [(a, b) for a, b in c if a in heads and b in heads]


def evaluate_rows(type_, models, d, use_raw, n_boot, seed, grid_parts=True):
    """Metrics of every judge per part (grid views, never-trained views, all, each view; without grid_parts: all
    and each view) and the bootstrap of per-row differences between judges, on the rows where both predict."""
    logits, info = ht.predict_type(models, d)
    p = head_probs(models["form"], logits)
    view = np.asarray(d["view"])
    parts = part_masks(view) if grid_parts else (
        [("all", np.ones(len(view), dtype=bool))] + [(v, view == v) for v in sorted(set(view.tolist()))])
    raw = d.get("raw_label") if use_raw else None
    met, rows = {}, {}
    for h in p:
        ok = np.isfinite(p[h]).all(axis=1)
        rows[h] = (ok, row_scores(np.where(ok[:, None], p[h], 1.0 / p[h].shape[1]), d["label"], type_))
        met[h] = {}
        for name, m in parts:
            mm = m & ok
            met[h][name] = metrics(p[h][mm], d["label"][mm], type_, None if raw is None else raw[mm])
    boot = {}
    for a, b in comparisons(list(p)):
        both = rows[a][0] & rows[b][0]
        for score in ("log_loss", "brier"):
            dlt = rows[a][1][score] - rows[b][1][score]
            boot["%s_minus_%s:%s" % (a, b, score)] = boot_diff(dlt, d["video_id"], [(n, m & both) for n, m in parts],
                                                               n_boot, seed)
    floor = {k: v for k, v in info.items() if k != "T_view_rules"}
    return {"n_rows": int(len(d["label"])), "n_videos": int(len(set(d["video_id"].tolist()))),
            "T_view_rules": info["T_view_rules"], "slope_info": floor, "metrics": met, "bootstrap": boot}, p, rows


def evidence_block(type_, d, rows, items, spans_path, n_boot, seed):
    """Both evidence tests on NExT-QA test rows of one type (d), every judge."""
    import views as m2views
    with open(spans_path) as f:
        G = json.load(f)
    spans, times, missing_meta = {}, {}, 0
    for it in sorted(set(d["item_id"].tolist())):
        vq = nextqa_video_qid(it)
        if vq is None:
            continue
        loc = G.get(vq[0], {}).get("location", {}).get(vq[1])
        fp = (items.get(it) or {}).get("frames_path")
        if not loc:
            continue
        if not fp or not os.path.exists(fp[:-4] + ".json"):
            missing_meta += 1
            continue
        spans[it], times[it] = loc, frame_times(fp[:-4] + ".json")
    positions = [p[p >= 0] for p in d["positions"]]
    checked = mism = 0
    for i, (it, v) in enumerate(zip(d["item_id"].tolist(), d["view"].tolist())):
        if v in ("win4_0", "win4_1") and it in items:
            seed_id = (items[it].get("source") or {}).get("claim_id") or it          # SPEC_ERRATA E2
            checked += 1
            mism += positions[i].tolist() != m2views.view_positions("win4", m2views.view_seed(seed_id, "win4",
                                                                                              int(v[-1])))
    halves = halves_pairs(d["item_id"], d["view"], spans, times)
    halves["pooled"] = np.concatenate([halves[k] for k in ("d", "m", "s")])
    win4 = win4_pairs(d["item_id"], d["view"], positions, spans, times)
    out = {"n_items_with_span": len(spans), "n_items_span_without_frame_meta": missing_meta,
           "win4_seed_check": {"checked": checked, "mismatches": int(mism),
                               "rule": "positions = views.view_positions('win4', view_seed(source.claim_id or "
                                       "item_id, 'win4', d)) (SPEC §3, SPEC_ERRATA E2)"},
           "halves": {k: {} for k in halves}, "win4": {}}
    for h, (ok, rs) in rows.items():
        for k, pr in list(halves.items()) + [("win4", win4)]:
            keep = pr[ok[pr[:, 0]] & ok[pr[:, 1]]] if len(pr) else pr
            res = paired_evidence(rs["conf"], rs["correct"], keep, d["video_id"], n_boot, seed)
            if k == "win4":
                out["win4"][h] = res
            else:
                out["halves"][k][h] = res
    return out


def fit_type_from_run(type_, d, args, log):
    train, val = d["split"] == "train", d["split"] == "val"
    if not train.any() or not val.any():
        raise SystemExit("type %s: the run has %d train and %d val rows; both are needed" % (
            type_, int(train.sum()), int(val.sum())))
    option_end = type_ == "choice" and args.variant_o
    states, sm = attach_states(d, train, args.n_pca, option_end, args.n_pca_opt, not args.unstandardised_e)
    dtr, dva = ht.subset(d, train), ht.subset(d, val)
    wtr, wva = ht.row_weights(dtr["weight"], dtr["dataset"]), ht.row_weights(dva["weight"], dva["dataset"])
    kinds = ("A", "D") + (("O",) if option_end else ())
    models = ht.fit_type(dtr, wtr, kinds=kinds, step3="val", d_val=dva, w_val=wva)
    clipped = [v for v in sorted(models["T_view"]) if models["T_view"][v]["clipped"]]          # SPEC_ERRATA E8
    fit = {"n_train_rows": int(train.sum()), "n_train_videos": int(len(set(dtr["video_id"].tolist()))),
           "n_val_rows": int(val.sum()), "states": states, "T_global": models["T_global"],
           "T_view": models["T_view"], "T_view_clipped": clipped, "n_T_view_clipped": len(clipped),
           "heads": models["heads"],
           "train_datasets": {ds: {"n_rows": int((dtr["dataset"] == ds).sum()),
                                   "total_weight": float(wtr[dtr["dataset"] == ds].sum())}
                              for ds in sorted(set(dtr["dataset"].tolist()))},
           "train_views": sorted(set(dtr["view"].tolist()))}
    log("%s: fitted on %d train rows (%d videos); D lambda %.4g; step 3 T %s; %s" % (
        type_, fit["n_train_rows"], fit["n_train_videos"], models["heads"]["D"]["lam"],
        ", ".join("%s %.3f" % (k, h["step3"]["T"]) for k, h in models["heads"].items()), ht.clip_summary(models)))
    return models, fit, sm


def m2_noul_sets(sm):
    """The stored Milestone 2 film and Test B Noul runs (SPEC §8) as data dicts, x projected with the new state
    map (same model, layer 28, answer position, the qa prompt)."""
    import eval_newset_v2
    import noul_stored
    out = {}
    for name in ("film", "testB"):
        run, claims, stem = noul_stored.RUNS[name]
        a, h, cov = eval_newset_v2.load_run(os.path.join(ht.VLM2VCDM, "results", run),
                                            os.path.join(ht.VLM2VCDM, "data", claims), layers=(28,), stem=stem)
        d = noul_stored.typed_from_m2(a, h[28], "m2_" + name)
        d["x"] = ht.project_state(d["h"], sm)
        out["m2/" + name] = d
    return out


def run_type(type_, args, items, log, figs):
    rows_, h, oe, cov = ht.load_run(args.run, types=(type_,), with_optend=(type_ == "choice" and args.variant_o),
                                    allow_partial=args.allow_partial)
    if not rows_:
        log("%s: no rows in the run" % type_)
        return None
    d = ht.typed_data(rows_, h, oe)
    if type_ == "score":
        d["raw_label"] = raw_labels(d, items)
    models, fit, sm = fit_type_from_run(type_, d, args, log)
    out = {"coverage": cov, "fit": fit, "sets": {}, "fixed_family": {}}
    groups = []
    for split in ("test", "transfer"):
        ms = d["split"] == split
        if not ms.any():
            continue
        dsets = sorted(set(d["dataset"][ms].tolist()))
        groups += [("%s/%s" % (split, ds), ht.subset(d, ms & (d["dataset"] == ds)), True, True) for ds in dsets]
        if len(dsets) > 1:
            groups.append(("%s/all" % split, ht.subset(d, ms), False, True))
    if type_ == "noul" and args.m2_sets:            # Milestone 2 view names: no grid / never-trained parts
        groups += [(name, sub, False, False) for name, sub in m2_noul_sets(sm).items()]
    for name, sub, per_ds, grid_parts in groups:
        res, p, rows = evaluate_rows(type_, models, sub, per_ds, args.n_boot, args.seed, grid_parts)
        out["sets"][name] = res
        heads = [x for x in SHIPPED + ("O_s3",) if x in p]
        if grid_parts:
            out["fixed_family"][name] = {}
        for hname in (heads if grid_parts else []):
            ok = rows[hname][0]
            out["fixed_family"][name][hname] = fixed_family(
                p[hname][ok], sub["label"][ok], sub["view"][ok], sub["video_id"][ok], type_,
                raw_label=None if not (per_ds and "raw_label" in sub) else sub["raw_label"][ok],
                n_boot=args.n_boot, seed=args.seed)
        g = np.isin(sub["view"], ht.GRID_VIEWS)
        where = "the grid views"
        if not grid_parts or not g.any():
            g, where = np.ones(len(g), dtype=bool), "all views"
        panels = [(x, rows[x][1]["conf"][g & rows[x][0]], rows[x][1]["correct"][g & rows[x][0]]) for x in heads]
        figs += reliability_figure(os.path.join(args.out, "reliability_%s_%s" % (type_, name.replace("/", "_"))),
                                   panels, "%s, %s: reliability on %s" % (type_, name, where))
        if type_ in ("noul", "choice") and name == "test/nextqa" and items:
            out["evidence"] = evidence_block(type_, sub, rows, items, args.spans, args.n_boot, args.seed)
        mm = res["metrics"]
        part = "grid" if "grid" in mm["raw"] else "all"
        log("%s %s: LL %s raw %.4f T_view %.4f A_s3 %.4f D_s3 %.4f" % (
            type_, name, part, *[mm[x][part]["log_loss"] if mm[x].get(part, {}).get("n") else float("nan")
                                 for x in ("raw", "T_view", "A_s3", "D_s3")]))
    return out


def text_tables(res):
    f3 = lambda x: "   -  " if x is None else "%6.3f" % x  # noqa: E731
    L = ["vcdm_typed evaluation (SPEC §8). Parts: grid = the 10 trained views pooled; never_trained = win4_*/rand_* "
         "pooled. ECE: top-label confidence, 10 equal-width bins on [0, 1]. Heads: raw = Route 1, T_global, T_view "
         "(a temperature per view name; 'not defined' on views it was not fitted on unless they show 16 frames), "
         "<head>_s3 = after step 3 (val rows).", ""]
    for typ, e in res["types"].items():
        if e is None:
            continue
        f = e["fit"]
        L.append("== %s: %d train rows, %d videos; datasets %s; D lambda %.4g; step 3 %s; T_global %.3f; %s" % (
            typ, f["n_train_rows"], f["n_train_videos"], ", ".join(f["train_datasets"]), f["heads"]["D"]["lam"],
            ", ".join("%s T %.3f c %+.3f" % (k, h["step3"]["T"], h["step3"]["c"]) for k, h in f["heads"].items()),
            f["T_global"]["T"], ht.clip_summary(f)))
        for name, s in e["sets"].items():
            L.append("-- %s (%d rows, %d videos)" % (name, s["n_rows"], s["n_videos"]))
            extra = {"noul": ["auroc"], "score": ["spearman", "rps"]}.get(typ, [])
            L.append("%-9s %-14s %6s %6s %6s %6s %6s %6s " % ("head", "part", "n", "LL", "ECE", "Brier", "acc", "conf")
                     + " ".join("%6s" % x for x in extra))
            shown = ("grid", "never_trained") if "grid" in s["metrics"]["raw"] else ("all",)
            for h, mh in s["metrics"].items():
                for part in shown:
                    m = mh.get(part)
                    if not m or not m.get("n"):
                        continue
                    L.append("%-9s %-14s %6d %s %s %s %s %s " % (h, part, m["n"], f3(m["log_loss"]), f3(m["ece"]),
                                                                f3(m["brier"]), f3(m["accuracy"]), f3(m["mean_conf"]))
                             + " ".join(f3(m.get(x)) for x in extra))
            for k, b in s["bootstrap"].items():
                if k.endswith(":log_loss") and shown[0] in b:
                    x = b[shown[0]]
                    L.append("   %-24s %s %+.4f [%+.4f, %+.4f]" % (k.split(":")[0].replace("_minus_", " - "),
                                                                  shown[0], x["point"], x["ci95"][0], x["ci95"][1]))
        ev = e.get("evidence")
        if ev:
            L.append("-- evidence tests (NExT-QA test): %d items with a span; win4 seed check %d/%d match" % (
                ev["n_items_with_span"], ev["win4_seed_check"]["checked"] - ev["win4_seed_check"]["mismatches"],
                ev["win4_seed_check"]["checked"]))
            for k in ("pooled", "d", "m", "s", "win4"):
                block = ev["win4"] if k == "win4" else ev["halves"][k]
                for h, x in block.items():
                    if not x.get("n_pairs"):
                        L.append("   %-6s %-9s no pairs" % (k, h))
                        continue
                    L.append("   %-6s %-9s pairs %4d  d accuracy %+.3f [%+.3f, %+.3f]  d confidence %+.3f [%+.3f, "
                             "%+.3f]" % (k, h, x["n_pairs"], x["d_accuracy"]["point"], *x["d_accuracy"]["ci95"],
                                         x["d_confidence"]["point"], *x["d_confidence"]["ci95"]))
        L.append("-- fixed-family check: overconfidence (mean confidence - accuracy), never-trained minus grid")
        for name, block in e["fixed_family"].items():
            for h, x in block.items():
                oc = x.get("overconfidence")
                if oc:
                    L.append("   %-22s %-9s grid %+.3f never %+.3f change %+.3f [%+.3f, %+.3f]" % (
                        name, h, oc["grid"]["point"], oc["never"]["point"], oc["never_minus_grid"]["point"],
                        *oc["never_minus_grid"]["ci95"]))
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None):
    import argparse
    import time
    ap = argparse.ArgumentParser(description="SPEC §7 heads and §8 evaluation on a SPEC §6 run (CPU).")
    ap.add_argument("--run", required=True, help="run folder with the SPEC §6 shards")
    ap.add_argument("--items", default=os.path.join(PKG_DIR, "data"), help="folder with items_*.jsonl (SPEC §1)")
    ap.add_argument("--spans", default=SPANS_TEST, help="NExT-GQA spans of the NExT-QA test videos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--types", default="noul,choice,score")
    ap.add_argument("--n_pca", type=int, default=ht.N_PCA)
    ap.add_argument("--n_pca_opt", type=int, default=ht.N_PCA_OPT)
    ap.add_argument("--variant_o", action="store_true", help="also fit Choice variant O (option-end states)")
    ap.add_argument("--unstandardised_e", action="store_true",
                    help="variant O: raw PCA-32 scores of the option-end states (default: standardised, like x)")
    ap.add_argument("--allow_partial", action="store_true")
    ap.add_argument("--no_m2_sets", dest="m2_sets", action="store_false",
                    help="skip the stored Milestone 2 film and Test B Noul sets (SPEC §8)")
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=BOOT_SEED)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    lines = []

    def log(msg):
        lines.append("[%6.1f s] %s" % (time.time() - t0, msg))
        print(lines[-1], flush=True)

    items = load_items(args.items) if os.path.isdir(args.items) else {}
    log("items: %d from %s" % (len(items), args.items))
    figs, res = [], {"settings": {"run": args.run, "items": args.items, "spans": args.spans, "n_pca": args.n_pca,
                                  "variant_o": args.variant_o, "n_pca_opt": args.n_pca_opt,
                                  "m2_noul_sets": bool(args.m2_sets),
                                  "option_end_standardised": not args.unstandardised_e,
                                  "lambda_grid": list(ht.LAMBDAS), "slope_floor": ht.SLOPE_FLOOR,
                                  "penalty": "SPEC §7 with SPEC_ERRATA E4: coefficients of the design columns "
                                             "scaled to unit sd (unweighted sds of the training rows of each fit)",
                                  "bootstrap": "%d video resamples, seed %d" % (args.n_boot, args.seed),
                                  "step3": "T, c by weighted NLL on the val rows of the type (SPEC §7); a fitted 1/T "
                                           "<= 0 makes it the identity, flagged (SPEC_ERRATA E8)",
                                  "temperature_baselines": "T_global and T_view fitted on the train rows; a fitted "
                                                           "1/T <= 0 is clipped to 0 = uniform over the candidates, "
                                                           "flagged with its fitted value (SPEC_ERRATA E8)",
                                  "weights": "view weight (SPEC §3) x per-dataset factor (equal totals) on train rows; "
                                             "the same rule on val rows for step 3"},
                     "types": {}}
    for typ in [t for t in args.types.split(",") if t]:
        res["types"][typ] = run_type(typ, args, items, log, figs)
    res["figures"] = [os.path.basename(p) for p in figs]
    res["runtime_s"] = round(time.time() - t0, 1)
    import ladder_v2
    ladder_v2.write_json(os.path.join(args.out, "results_typed.json"), res)
    with open(os.path.join(args.out, "tables_typed.txt"), "w") as f:
        f.write(text_tables(res))
    with open(os.path.join(args.out, "eval_typed.log"), "w") as f:
        f.write("\n".join(lines) + "\n")
    log("wrote %s" % args.out)
    return res


if __name__ == "__main__":
    main()
