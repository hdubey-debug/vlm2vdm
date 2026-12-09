"""Route 2 heads of SPEC §7 for the three decision types (Noul, Choice, Score); CPU only, numpy.

Forms (one row = one item under one view; x = standardised PCA-64 of the layer-28 answer-position state, fitted on
the TRAIN rows of the type, all views; r = view record of SPEC §3, route2.record_vector)
  ordered (Noul: levels No < Yes, L = 2; Score: L levels), thresholds k = 2..L:
      s_k = log P_raw(level >= k) - log P_raw(level < k)                  (Noul: s_2 = log p(Yes) - log p(No))
      u_k = slope * s_k + offset,   P(level >= k) = sigmoid(u_k),   p(l) = P(>= l) - P(>= l+1)
      head D: slope = a0 + v.x, offset = b0 + w.x;   head A: slope = a0 + a.r, offset = b0 + b.r
      At prediction the slope of heads A and D is floored at SLOPE_FLOOR (max(slope, 0.05)), so u_k falls with k
      and no level probability is negative; the share of floored rows is reported.
  choice (K options shown as letters A, B, ...):
      l_i = slope * z_i + c_pos(i) + d_pos(i) * (1 - n_frames/16),   p = softmax(l),   z_i = cand_logp_i
      head D: slope = a0 + v.x; head A: slope = a0 + a.r; c_pos(A) = d_pos(A) = 0 (softmax ignores a common shift).
      Variant O adds u.e_i, e_i = PCA-32 of the layer-28 state at the end of option i (one shared u).
  T (baselines): ordered u_k = s_k / T, choice l_i = z_i / T (no offset, no position terms, no floor). SPEC_ERRATA
      E8: a fitted 1/T <= 0 (a readout that points away from the label) does not raise; it is clipped to 0, i.e. the
      baseline predicts the uniform distribution over each row's candidates (uniform_logits; in the ordered form with
      L > 2 these are the cumulative scores of 1/L, since u_k = 0 for every k would put 1/2 on each end level), and the
      fitted value (tau_fitted) and the flag "clipped" are kept.
Loss: weighted mean over rows of -log p(right answer); for the ordered form the row loss is the sum over k of the
binary log loss of "level >= k" (for L = 2 the same thing); + lam/2 sum_j [(sigma_j v_j)^2 + (tau_j w_j)^2
(+ (rho_j u_j)^2)] (SPEC_ERRATA E4: the coefficients of the design columns scaled to unit sd; sigma_j = sd of the
column v_j multiplies, i.e. s_k * x_j over all (row, k) entries or z_i * x_j over the real options; tau_j = sd of x_j;
rho_j = sd of e_ij; unweighted sds of all the training rows of the fit, computed once before the inner CV). Only the
state weights are penalised (head A, the temperatures and step 3 are unpenalised). Row weight = view weight (SPEC §3)
x a per-dataset factor giving every dataset the same total weight (row_weights); rows with weight null (the test-only
views, SPEC_ERRATA E7) are loaded and scored but every fit refuses them. lam from LAMBDAS by 5-fold inner CV
grouped by video (folds: SHA-256 of "inner5|<video_id>", rank mod 5, ladder_v2's rule); CV criterion = weighted pooled
out-of-fold row loss of the floored predictions; warm starts from the largest lam down. Solver: Newton with step
halving (ladder_v2.fit_logistic's rule) with row weights, float64; exit max |gradient| <= 1e-6 asserted.
Step 3: one temperature T and bias c by weighted NLL on held-out predictions (SPEC: the val rows): ordered
u_k -> u_k / T + c, choice l_i -> l_i / T; a fitted 1/T <= 0 makes step 3 the identity (T = 1, c = 0), with the
fitted values (tau_fitted, c_fitted) and the flag "clipped" kept (SPEC_ERRATA E8).
Per-view temperature: a view name the baseline was not fitted on uses the temperature of the trained 16-frame view
when every row of it shows 16 frames (Milestone 2's V(full16) rule), else it has no prediction (rule "not defined").
"""
import glob
import json
import os
import sys

import numpy as np

sys.dont_write_bytecode = True          # never write .pyc files into ../vlm2vcdm
PKG_DIR = os.path.dirname(os.path.abspath(__file__))
VLM2VCDM = os.path.join(os.path.dirname(PKG_DIR), "vlm2vcdm")
if VLM2VCDM not in sys.path:
    sys.path.insert(0, VLM2VCDM)
import ladder_v2  # noqa: E402
import route2  # noqa: E402

VIEW_WEIGHTS = {"full_d": 1.0, "full_m": 1.0, "full_s": 1.0, "left_d": 0.5, "left_m": 0.5, "left_s": 0.5,
                "right_d": 0.5, "right_m": 0.5, "right_s": 0.5, "none": 1.0}
GRID_VIEWS = tuple(VIEW_WEIGHTS)
NEVER_TRAINED_VIEWS = ("win4_0", "win4_1", "rand_a", "rand_b")
TYPES = {"noul": "ordered", "score": "ordered", "choice": "choice"}
LAMBDAS = tuple(float(v) for v in np.logspace(-3, 1, 9))
SLOPE_FLOOR = 0.05
N_PCA, N_PCA_OPT = 64, 32
H_LAYERS = (21, 28)                     # SPEC §5: h store [n_rows, 2, 3584] = layers 21, 28
STATE_LAYER = 28
INNER_SALT, N_INNER = "inner5", 5
REC_NAMES = ("n_frames/16", "covered_share", "mean_gap_seconds", "is_none")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GRAD_EXIT = 1e-6
KINDS = {"ordered": ("T", "A", "D"), "choice": ("T", "A", "D", "O")}
_HEAD_FLOOR = object()


def sigmoid(z):
    return route2.sigmoid(z)


def log_sigmoid(z):
    return -np.logaddexp(0.0, -np.asarray(z, dtype=np.float64))


def subset(d, idx):
    """The data dict restricted to rows idx (mask or indices); non-array entries are kept."""
    return {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in d.items()}


def _n(d):
    return len(d["s"]) if "s" in d else len(d["z"])


# ---------------------------------------------------------------- weights and folds

NULL_WEIGHT = "rows with weight null (test-only views, SPEC_ERRATA E7) have no loss weight and cannot be fitted on"


def _check_fit_rows(d, w, n):
    """Every fit: no row with weight null (E7), and n finite non-negative row weights that are not all zero."""
    if "weight" in d and not np.isfinite(np.asarray(d["weight"], dtype=np.float64)).all():
        raise ValueError(NULL_WEIGHT)
    w = np.asarray(w, dtype=np.float64)
    if w.shape != (n,) or not np.isfinite(w).all() or (w < 0).any() or not w.sum() > 0:
        raise ValueError("row weights must be %d finite non-negative numbers, not all zero" % n)


def row_weights(view_weight, dataset):
    """SPEC §7 row weight: view weight x a per-dataset factor that gives every dataset the same total weight
    (each dataset's weights sum to 1; the loss is a weighted mean, so the overall scale does not matter)."""
    vw = np.asarray(view_weight, dtype=np.float64)
    ds = np.asarray(dataset)
    if not np.isfinite(vw).all():
        raise ValueError(NULL_WEIGHT)
    w = vw.copy()
    for name in np.unique(ds):
        m = ds == name
        total = vw[m].sum()
        if not total > 0:
            raise ValueError("dataset %r has no positive view weight" % name)
        w[m] = vw[m] / total
    return w


def inner_folds(video_id, k=N_INNER, salt=INNER_SALT):
    """Fold of each row: videos ranked by SHA-256 of "<salt>|<video_id>", fold = rank mod k (ladder_v2)."""
    return ladder_v2.row_folds(video_id, ladder_v2.video_folds(video_id, k, salt))


# ---------------------------------------------------------------- solvers

def _newton(fg, hess, theta, lam, pen, max_iter, gtol, what):
    """Minimise f(theta) + lam/2 sum(pen theta^2): Newton's method with step halving (ladder_v2.fit_logistic's
    rule). Raises unless the exit gradient is below GRAD_EXIT."""
    def full(th):
        f, g = fg(th)
        return f + 0.5 * lam * float(np.sum(pen * th * th)), g + lam * pen * th

    f, g = full(theta)
    it = 0
    for it in range(1, max_iter + 1):
        if np.max(np.abs(g)) < gtol:
            break
        H = hess(theta) + np.diag(lam * pen) + 1e-12 * np.eye(len(theta))
        step = np.linalg.solve(H, g)
        t = 1.0
        while True:
            th2 = theta - t * step
            f2, g2 = full(th2)
            if f2 <= f + 1e-15 or t < 1e-10:
                break
            t /= 2.0
        moved = t * float(np.max(np.abs(step)))
        theta, f, g = th2, f2, g2
        if moved < 1e-14:
            break
    gmax = float(np.max(np.abs(g)))
    if not np.isfinite(gmax) or gmax > GRAD_EXIT:
        raise RuntimeError("%s fit did not converge: max |gradient| %.3g after %d iterations" % (what, gmax, it))
    return theta, {"iterations": it, "max_abs_grad": gmax, "loss": f}


def fit_logistic_w(X, y, sw, lam=0.0, pen=None, off=None, w0=None, max_iter=200, gtol=1e-10):
    """argmin_theta sum_j sw_j * BCE(y_j, sigmoid(X_j theta + off_j)) + lam/2 sum(pen theta^2). With sw = 1/n this
    is ladder_v2.fit_logistic's objective; pass weights summing to 1 for a weighted mean."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    sw = np.asarray(sw, dtype=np.float64)
    n, p = X.shape
    off = np.zeros(n) if off is None else np.asarray(off, dtype=np.float64)
    pen = np.ones(p) if pen is None else np.asarray(pen, dtype=np.float64)
    sign = 2.0 * y - 1.0

    def fg(th):
        z = X @ th + off
        return float(np.sum(sw * np.logaddexp(0.0, -sign * z))), X.T @ (sw * (sigmoid(z) - y))

    def hess(th):
        q = sigmoid(X @ th + off)
        return (X.T * (sw * q * (1.0 - q))) @ X

    th0 = np.zeros(p) if w0 is None else np.array(w0, dtype=np.float64)
    return _newton(fg, hess, th0, float(lam), pen, max_iter, gtol, "logistic")


def fit_softmax_w(Phi, valid, y, sw, lam=0.0, pen=None, w0=None, max_iter=200, gtol=1e-10):
    """argmin_theta sum_n sw_n * (-log softmax_i(Phi_ni . theta)[y_n]) + lam/2 sum(pen theta^2), the softmax taken
    over the valid options of each row (Phi [n, K, p], valid [n, K])."""
    Phi = np.asarray(Phi, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    y = np.asarray(y, dtype=int)
    sw = np.asarray(sw, dtype=np.float64)
    n, K, p = Phi.shape
    rows = np.arange(n)
    if not valid[rows, y].all():
        raise ValueError("a label points at an option the row does not have")
    Phi = np.where(valid[:, :, None], Phi, 0.0)
    phi_y = Phi[rows, y]
    flat = Phi.reshape(n * K, p)
    pen = np.ones(p) if pen is None else np.asarray(pen, dtype=np.float64)

    def softmax(th):
        ell = np.where(valid, Phi @ th, -np.inf)
        m = ell.max(axis=1, keepdims=True)
        e = np.exp(ell - m)
        tot = e.sum(axis=1, keepdims=True)
        return e / tot, (m + np.log(tot))[:, 0], ell

    def fg(th):
        P, lse, ell = softmax(th)
        mu = np.einsum("nk,nkp->np", P, Phi)
        return float(np.sum(sw * (lse - ell[rows, y]))), (sw[:, None] * (mu - phi_y)).sum(axis=0)

    def hess(th):
        P, _, _ = softmax(th)
        q = (sw[:, None] * P).reshape(-1)
        mu = np.einsum("nk,nkp->np", P, Phi)
        return (flat * q[:, None]).T @ flat - (mu * sw[:, None]).T @ mu

    th0 = np.zeros(p) if w0 is None else np.array(w0, dtype=np.float64)
    return _newton(fg, hess, th0, float(lam), pen, max_iter, gtol, "softmax")


# ---------------------------------------------------------------- the ordered form

def cumulative_scores(cand_logp, n_cand):
    """(s [n, Lmax-1], valid [n, Lmax-1]): s_k = log P_raw(level >= k) - log P_raw(level < k) for k = 2..L of each
    row (L = n_cand; padded candidates are ignored; s is NaN where invalid)."""
    lp = np.asarray(cand_logp, dtype=np.float64)
    n_cand = np.asarray(n_cand, dtype=int)
    n, lmax = lp.shape
    s = np.full((n, max(lmax - 1, 0)), np.nan)
    for L in np.unique(n_cand):
        m = n_cand == L
        x = lp[m, :L]
        for j in range(L - 1):
            s[np.where(m)[0], j] = np.logaddexp.reduce(x[:, j + 1:], axis=1) - np.logaddexp.reduce(x[:, :j + 1], axis=1)
    valid = np.arange(lmax - 1)[None, :] < (n_cand - 1)[:, None]
    return s, valid


def level_probs(u):
    """p(l) = P(level >= l) - P(level >= l+1) by direct differences, u [n, L-1] (-inf = a level the row lacks).
    Negative where u rises along k, which the slope floor rules out."""
    P = sigmoid(np.asarray(u, dtype=np.float64))
    n = len(P)
    pge = np.concatenate([np.ones((n, 1)), P, np.zeros((n, 1))], axis=1)
    return pge[:, :-1] - pge[:, 1:]


def level_logprobs(u):
    """log p(l), stable: log(sigmoid(a) - sigmoid(b)) = log sigmoid(a) + log sigmoid(-b) + log(1 - exp(b - a)) with
    a = u_l, b = u_{l+1} (u_1 = +inf, u_{L+1} = -inf). Requires u non-increasing along k (the floor's guarantee)."""
    u = np.asarray(u, dtype=np.float64)
    if np.isnan(u).any() or np.isposinf(u).any():
        raise ValueError("cumulative logits must be finite or -inf")
    with np.errstate(invalid="ignore"):
        if (np.diff(u, axis=1) > 0).any():
            raise ValueError("cumulative logits rise along k: some level probability would be negative")
        n = len(u)
        U = np.concatenate([np.full((n, 1), np.inf), u, np.full((n, 1), -np.inf)], axis=1)
        a, b = U[:, :-1], U[:, 1:]
        lp = log_sigmoid(a) + log_sigmoid(-b) + np.log(-np.expm1(b - a))
    lp[np.isneginf(a)] = -np.inf
    return lp


def log_probs(form, logits):
    """log p over levels (ordered, from cumulative logits) or options (choice, softmax over the finite logits)."""
    if form == "ordered":
        return level_logprobs(logits)
    ell = np.asarray(logits, dtype=np.float64)
    m = np.max(ell, axis=1, keepdims=True)
    return ell - m - np.log(np.sum(np.exp(ell - m), axis=1, keepdims=True))


def probs(form, logits):
    return np.exp(log_probs(form, logits))


def train_row_loss(form, logits, label, valid):
    """Per-row training loss: ordered = sum over valid k of the binary log loss of "level >= k"; choice = -log p."""
    label = np.asarray(label, dtype=int)
    if form == "ordered":
        u = np.asarray(logits, dtype=np.float64)
        t = label[:, None] > np.arange(u.shape[1])[None, :]
        with np.errstate(invalid="ignore"):
            loss = np.logaddexp(0.0, -(2.0 * t - 1.0) * u)
        return np.where(valid, loss, 0.0).sum(axis=1)
    return -log_probs(form, logits)[np.arange(len(label)), label]


# ---------------------------------------------------------------- head designs

def _slope_feats(kind, d):
    one = np.ones((_n(d), 1))
    if kind == "T":
        return one
    if kind == "A":
        return np.hstack([one, np.asarray(d["r"], dtype=np.float64)])
    return np.hstack([one, np.asarray(d["x"], dtype=np.float64)])


def _offset_feats(kind, d):
    if kind == "T":
        return None
    return _slope_feats(kind, d)


def _names(form, kind, dx, m, n_pos):
    if kind == "T":
        return ["tau"]
    if kind == "A":
        slope = ["a0"] + ["a[%s]" % r for r in REC_NAMES]
        offset = ["b0"] + ["b[%s]" % r for r in REC_NAMES]
    else:
        slope = ["a0"] + ["v[%d]" % j for j in range(dx)]
        offset = ["b0"] + ["w[%d]" % j for j in range(dx)]
    if form == "ordered":
        return slope + offset
    pos = ["c_pos[%s]" % LETTERS[i] for i in range(1, n_pos)] + ["d_pos[%s]" % LETTERS[i] for i in range(1, n_pos)]
    return slope + pos + (["u[%d]" % j for j in range(m)] if kind == "O" else [])


def _penalty(names):
    """1 on the state weights (v, w, u), 0 elsewhere: SPEC §7 penalises only the state weights."""
    return np.array([1.0 if nm.startswith(("v[", "w[", "u[")) else 0.0 for nm in names])


def _penalty_scale(form, des, mask):
    """SPEC_ERRATA E4: the sd of each design column (1 where unpenalised), unweighted, over the entries the fit
    uses: the stacked (row, k) entries of the ordered form, the real options of Choice."""
    cols = des["X"] if form == "ordered" else des["Phi"][des["valid"]]
    return np.where(np.asarray(mask) > 0, cols.std(axis=0) + 1e-8, 1.0)


def _choice_phi(kind, d, n_pos):
    z = np.asarray(d["z"], dtype=np.float64)
    valid = np.asarray(d["valid"], dtype=bool)
    n, K = z.shape
    if valid[:, n_pos:].any():
        raise ValueError("rows show more options than the head has positions (%d)" % n_pos)
    G = _slope_feats(kind, d)
    parts = [np.where(valid, z, 0.0)[:, :, None] * G[:, None, :]]
    if kind != "T":
        P = np.zeros((n, K, n_pos - 1))
        for i in range(1, min(K, n_pos)):
            P[:, i, i - 1] = 1.0
        g = 1.0 - np.asarray(d["n_frames"], dtype=np.float64) / 16.0
        parts += [P, P * g[:, None, None]]
    if kind == "O":
        e = np.asarray(d["e"], dtype=np.float64)
        if e.shape[1] < K:
            raise ValueError("option-end states cover %d options, rows show %d" % (e.shape[1], K))
        parts.append(e[:, :K])
    Phi = np.concatenate(parts, axis=2)
    Phi[~valid] = 0.0
    return Phi, valid


def _design(form, kind, d, n_pos):
    if form == "ordered":
        G, H = _slope_feats(kind, d), _offset_feats(kind, d)
        s = np.asarray(d["s"], dtype=np.float64)
        valid = np.asarray(d["valid"], dtype=bool)
        ii, jj = np.nonzero(valid)
        X = s[ii, jj][:, None] * G[ii]
        if H is not None:
            X = np.hstack([X, H[ii]])
        return {"G": G, "H": H, "s": s, "valid": valid, "X": X, "t": (np.asarray(d["label"])[ii] > jj).astype(float),
                "ii": ii}
    Phi, valid = _choice_phi(kind, d, n_pos)
    return {"Phi": Phi, "valid": valid, "label": np.asarray(d["label"], dtype=int), "G": _slope_feats(kind, d)}


def _fit_design(form, des, w, mask, lam, pen, theta0=None):
    """Fit on the rows in mask (weighted mean over them)."""
    w = np.asarray(w, dtype=np.float64)
    sw = np.where(mask, w, 0.0) / w[mask].sum()
    if form == "ordered":
        sel = mask[des["ii"]]
        return fit_logistic_w(des["X"][sel], des["t"][sel], sw[des["ii"][sel]], lam, pen, w0=theta0)
    return fit_softmax_w(des["Phi"][mask], des["valid"][mask], des["label"][mask], sw[mask], lam, pen, w0=theta0)


def _design_logits(form, des, theta, mask, floor):
    """Logits of the rows in mask; ordered rows get the slope floor (None: no floor)."""
    theta = np.asarray(theta, dtype=np.float64)
    G = des["G"][mask]
    slope = G @ theta[:G.shape[1]]
    if form == "ordered":
        H = des["H"]
        offset = H[mask] @ theta[G.shape[1]:] if H is not None else np.zeros(len(slope))
        floored = slope < floor if floor is not None else np.zeros(len(slope), dtype=bool)
        sl = np.maximum(slope, floor) if floor is not None else slope
        valid = des["valid"][mask]
        u = np.where(valid, sl[:, None] * np.where(valid, des["s"][mask], 0.0) + offset[:, None], -np.inf)
        return u, {"n_rows": int(len(slope)), "floored_share": float(floored.mean()) if len(slope) else 0.0,
                   "min_slope": float(slope.min()) if len(slope) else None}
    valid = des["valid"][mask]
    ell = np.where(valid, des["Phi"][mask] @ theta, -np.inf)
    return ell, {"n_rows": int(len(slope)),
                 "nonpositive_slope_share": float(np.mean(slope <= 0)) if len(slope) else 0.0,
                 "min_slope": float(slope.min()) if len(slope) else None}


def _weighted_mean(x, w):
    w = np.asarray(w, dtype=np.float64)
    return float(np.sum(w * x) / np.sum(w))


def _cv(form, kind, d, w, des, pen, folds, lambdas, floor):
    """lam by inner CV: for every fold, fits from the largest lam down (warm starts), out-of-fold logits; the CV
    criterion is the weighted mean out-of-fold row loss over all rows."""
    lams = np.asarray(lambdas, dtype=np.float64)
    n = _n(d)
    width = des["s"].shape[1] if form == "ordered" else des["valid"].shape[1]
    Z = [np.full((n, width), np.nan) for _ in lams]
    for j in sorted(set(folds.tolist())):
        tr, te = folds != j, folds == j
        th = None
        for li in np.argsort(-lams):
            th, _ = _fit_design(form, des, w, tr, lams[li], pen, theta0=th)
            Z[li][te] = _design_logits(form, des, th, te, floor)[0]
    valid = np.asarray(d["valid"], dtype=bool)
    cv = [_weighted_mean(train_row_loss(form, Z[i], d["label"], valid), w) for i in range(len(lams))]
    best = int(np.argmin(cv))
    info = {"lambda_grid": lams.tolist(), "cv_loss": cv, "lambda_index": best,
            "lambda_on_grid_edge": bool(len(lams) > 1 and best in (int(np.argmin(lams)), int(np.argmax(lams)))),
            "folds": "%d folds by video, SHA-256 of \"%s|<video_id>\", rank mod %d" % (N_INNER, INNER_SALT, N_INNER)}
    return float(lams[best]), info, Z[best]


def _oof(form, des, w, pen, folds, lam, floor):
    width = des["s"].shape[1] if form == "ordered" else des["valid"].shape[1]
    out = np.full((len(folds), width), np.nan)
    for j in sorted(set(folds.tolist())):
        tr, te = folds != j, folds == j
        th, _ = _fit_design(form, des, w, tr, lam, pen)
        out[te] = _design_logits(form, des, th, te, floor)[0]
    return out


def fit_head(form, kind, d, w, lam=None, lambdas=LAMBDAS, folds=None, n_pos=None, want_oof=False,
             floor=SLOPE_FLOOR):
    """Fit one head (kind T, A, D; O for choice) on the rows of d with row weights w. A penalised head (D, O)
    without lam gets lam by inner CV grouped by video. Returns (head dict, out-of-fold logits or None): the
    out-of-fold logits at the chosen lam come with the CV; for other heads only when want_oof (5 folds by video)."""
    if kind not in KINDS[form]:
        raise ValueError("kind %r is not a %s head" % (kind, form))
    _check_fit_rows(d, w, _n(d))
    w = np.asarray(w, dtype=np.float64)
    if form == "choice" and kind != "T" and n_pos is None:
        n_pos = int(np.asarray(d["valid"], dtype=bool).sum(axis=1).max())
    if form == "choice" and kind == "T":
        n_pos = len(LETTERS)                # a temperature has no position terms: any K
    dx = int(np.asarray(d["x"]).shape[1]) if kind in ("D", "O") else 0
    m = int(np.asarray(d["e"]).shape[2]) if kind == "O" else 0
    names = _names(form, kind, dx, m, n_pos)
    fl = floor if (form == "ordered" and kind in ("A", "D")) else None
    des = _design(form, kind, d, n_pos)
    mask = _penalty(names)
    scale = _penalty_scale(form, des, mask)          # E4: once, on all the training rows of the fit, before the CV
    pen = mask * scale ** 2
    n = _n(d)
    cv, oof = None, None
    if pen.any() and lam is None:
        folds = inner_folds(d["video_id"]) if folds is None else np.asarray(folds)
        lam, cv, oof = _cv(form, kind, d, w, des, pen, folds, lambdas, fl)
    else:
        lam = 0.0 if lam is None else float(lam)
        if want_oof:
            folds = inner_folds(d["video_id"]) if folds is None else np.asarray(folds)
            oof = _oof(form, des, w, pen, folds, lam, fl)
    theta, info = _fit_design(form, des, w, np.ones(n, dtype=bool), lam, pen)
    head = {"form": form, "kind": kind, "names": names, "theta": theta.tolist(),
            "params": dict(zip(names, theta.tolist())), "penalised": [nm for nm, p in zip(names, mask) if p],
            "penalty_sd": {nm: float(sd) for nm, sd, p in zip(names, scale, mask) if p},
            "lam": float(lam), "floor": fl, "dx": dx, "m": m, "n_pos": n_pos if form == "choice" else None,
            "n_rows": int(n),
            "n_videos": int(len(set(np.asarray(d["video_id"]).tolist()))) if "video_id" in d else None,
            "fit_info": info, "cv": cv}
    if kind == "T":
        # SPEC_ERRATA E8: a fitted 1/T <= 0 is clipped to 0 (head_logits: uniform over each row's candidates); theta
        # and params hold the value used, tau_fitted the fitted one
        head["tau_fitted"] = float(theta[0])
        head["clipped"] = not theta[0] > 0
        if head["clipped"]:
            head["theta"], head["params"] = [0.0], {"tau": 0.0}
        head["T"] = float("inf") if head["clipped"] else float(1.0 / theta[0])
    return head, oof


def head_logits(head, d, floor=_HEAD_FLOOR):
    """(logits, info) of a fitted head for the rows of d: ordered cumulative logits u [n, L-1] (-inf where a row has
    no such threshold), floored as the head says unless floor is given (None: no floor); choice option logits
    [n, K] (-inf for options a row does not show). info: floored share (ordered) or share of slopes <= 0 (choice).
    A temperature clipped by SPEC_ERRATA E8 gives every row the uniform distribution over its candidates."""
    form, kind = head["form"], head["kind"]
    if head.get("clipped"):
        return uniform_logits(form, d["valid"]), {"n_rows": int(_n(d)), "clipped": True}
    fl = head["floor"] if floor is _HEAD_FLOOR else floor
    des = _design(form, kind, dict(d, label=np.zeros(_n(d), dtype=int)), head["n_pos"])
    return _design_logits(form, des, head["theta"], np.ones(_n(d), dtype=bool), fl)


# ---------------------------------------------------------------- step 3 and the temperature baselines

def uniform_logits(form, valid):
    """Logits that give every row the uniform distribution over its own candidates (a temperature clipped by
    SPEC_ERRATA E8): choice 0 on the shown options; ordered the cumulative scores of p(l) = 1/L,
    u_k = log((L - k + 1) / (k - 1)) for k = 2..L (0 when L = 2). -inf where invalid."""
    valid = np.asarray(valid, dtype=bool)
    if form != "ordered":
        return np.where(valid, 0.0, -np.inf)
    s, _ = cumulative_scores(np.zeros((len(valid), valid.shape[1] + 1)), valid.sum(axis=1) + 1)
    return np.where(valid, s, -np.inf)


def fit_step3(form, logits, d, w):
    """One temperature T and one bias c by weighted NLL on these rows' logits: ordered u_k -> u_k / T + c (the
    training loss of the ordered form), choice l_i -> l_i / T (c = 0: softmax ignores it). SPEC_ERRATA E8: a fitted
    1/T <= 0 makes step 3 the identity (T = 1, c = 0), flagged "clipped", the fitted values kept."""
    _check_fit_rows(d, w, len(d["label"]))
    w = np.asarray(w, dtype=np.float64)
    sw = w / w.sum()
    y = np.asarray(d["label"], dtype=int)
    valid = np.asarray(d["valid"], dtype=bool)
    lg = np.asarray(logits, dtype=np.float64)
    if not np.isfinite(lg[valid]).all():
        raise ValueError("step 3 needs finite logits on every valid entry")
    if form == "ordered":
        ii, jj = np.nonzero(valid)
        X = np.column_stack([lg[ii, jj], np.ones(len(ii))])
        theta, info = fit_logistic_w(X, (y[ii] > jj).astype(float), sw[ii], 0.0, np.zeros(2))
        tau, c = float(theta[0]), float(theta[1])
    else:
        theta, info = fit_softmax_w(np.where(valid, lg, 0.0)[:, :, None], valid, y, sw, 0.0, np.zeros(1))
        tau, c = float(theta[0]), 0.0
    tau_fitted, c_fitted, clipped = tau, c, not tau > 0
    if clipped:
        tau, c = 1.0, 0.0
    return {"T": 1.0 / tau, "c": c, "tau": tau, "tau_fitted": tau_fitted, "c_fitted": c_fitted, "clipped": clipped,
            "n_rows": int(len(y)), "fit_info": info}


def apply_step3(form, logits, s3):
    out = np.asarray(logits, dtype=np.float64) * s3["tau"]
    return out + s3["c"] if form == "ordered" else out


def fit_view_temperatures(form, d, w):
    """{view: {T, tau, tau_fitted, clipped, n_rows, n_frames}}: one temperature per view name, each fitted on that
    view's rows (a fitted 1/T <= 0 clipped by SPEC_ERRATA E8: tau 0, T inf, uniform over the candidates)."""
    view = np.asarray(d["view"])
    out = {}
    for v in sorted(set(view.tolist())):
        m = view == v
        head, _ = fit_head(form, "T", subset(d, m), np.asarray(w)[m], lam=0.0)
        out[v] = {"T": head["T"], "tau": head["params"]["tau"], "tau_fitted": head["tau_fitted"],
                  "clipped": head["clipped"], "n_rows": int(m.sum()),
                  "n_frames": sorted(set(np.asarray(d["n_frames"])[m].tolist()))}
    return out


def view_temperature_logits(form, temps, d):
    """(logits, {view: rule}) of the per-view temperature: rule 'own', '16-frame fallback (<view>)' or 'not
    defined' (rows left NaN). A clipped temperature (SPEC_ERRATA E8), own or borrowed, gives the uniform
    distribution over each row's candidates."""
    view = np.asarray(d["view"])
    nf = np.asarray(d["n_frames"])
    base = np.asarray(d["s"] if form == "ordered" else d["z"], dtype=np.float64)
    valid = np.asarray(d["valid"], dtype=bool)
    sixteen = [v for v, t in temps.items() if t["n_frames"] == [16]]
    fallback = sixteen[0] if len(sixteen) == 1 else None
    out = np.full(base.shape, np.nan)
    rules = {}
    for v in sorted(set(view.tolist())):
        m = view == v
        if v in temps:
            src, rules[v] = v, "own"
        elif fallback is not None and (nf[m] == 16).all():
            src, rules[v] = fallback, "16-frame fallback (%s)" % fallback
        else:
            rules[v] = "not defined"
            continue
        if temps[src].get("clipped"):
            out[m] = uniform_logits(form, valid[m])
        else:
            out[m] = np.where(valid[m], temps[src]["tau"] * np.where(valid[m], base[m], 0.0), -np.inf)
    return out, rules


def clip_summary(models):
    """SPEC_ERRATA E8 in words, for the log line and the per-type summary: whether T_global was clipped, how many
    per-view temperatures were (zeros included), and each step 3 that fell back to the identity, each clip with its
    fitted 1/T. models: fit_type's output, or any dict with its T_global, T_view and heads."""
    g, tv, heads = models["T_global"], models["T_view"], models["heads"]
    views = [v for v in sorted(tv) if tv[v].get("clipped")]
    s3 = [k for k in heads if heads[k]["step3"].get("clipped")]
    return "E8 clipped: T_global %s; T_view %d of %d views%s; step 3 %s" % (
        "yes (fitted 1/T %.4g, uniform)" % g["tau_fitted"] if g.get("clipped") else "no", len(views), len(tv),
        (": " + ", ".join("%s (fitted 1/T %.4g, uniform)" % (v, tv[v]["tau_fitted"]) for v in views)) if views else "",
        ", ".join("%s (fitted 1/T %.4g, identity)" % (k, heads[k]["step3"]["tau_fitted"]) for k in s3) or "none")


# ---------------------------------------------------------------- one type: fit and predict

def fit_type(d_train, w_train, kinds=("A", "D"), lambdas=LAMBDAS, step3="val", d_val=None, w_val=None):
    """Baselines (one global temperature, a temperature per view name), the heads and their step 3 for one type.
    step3 'val': T, c by weighted NLL on d_val's rows (SPEC §7); 'inner': on the heads' 5-fold inner out-of-fold
    predictions of the training rows (for data without a val split)."""
    form = d_train["form"]
    models = {"form": form, "T_global": fit_head(form, "T", d_train, w_train, lam=0.0)[0],
              "T_view": fit_view_temperatures(form, d_train, w_train), "heads": {}}
    for kind in kinds:
        head, oof = fit_head(form, kind, d_train, w_train, lambdas=lambdas, want_oof=(step3 == "inner"))
        if step3 == "inner":
            s3 = fit_step3(form, oof, d_train, w_train)
            s3["fitted_on"] = ("inner out-of-fold predictions of the training rows (5 folds by video, SHA-256 of "
                               "\"inner5|<video_id>\"; at the chosen lambda)")
        elif step3 == "val":
            s3 = fit_step3(form, head_logits(head, d_val)[0], d_val, w_val)
            s3["fitted_on"] = "val rows (%d)" % len(d_val["label"])
        else:
            raise ValueError("step3 must be 'val' or 'inner'")
        head["step3"] = s3
        models["heads"][kind] = head
    return models


def predict_type(models, d):
    """Logits of every judge for the rows of d: raw (Route 1), T_global, T_view, each head before (<kind>) and
    after step 3 (<kind>_s3); info: floored shares and the per-view temperature rule of each view."""
    form = models["form"]
    valid = np.asarray(d["valid"], dtype=bool)
    base = np.asarray(d["s"] if form == "ordered" else d["z"], dtype=np.float64)
    out = {"raw": np.where(valid, np.where(valid, base, 0.0), -np.inf),
           "T_global": head_logits(models["T_global"], d)[0]}
    out["T_view"], rules = view_temperature_logits(form, models["T_view"], d)
    info = {"T_view_rules": rules}
    for kind, head in models["heads"].items():
        out[kind], info[kind] = head_logits(head, d)
        out[kind + "_s3"] = apply_step3(form, out[kind], head["step3"])
    return out, info


# ---------------------------------------------------------------- state maps

def fit_state_map(h, n_pca=N_PCA):
    """PCA (heads.fit_pca, float64) and standardisation of the scores, fitted on the rows given (ladder_v2)."""
    return ladder_v2.state_map(h, n_pca)


def project_state(h, sm):
    return ladder_v2.project(h, sm)


# ---------------------------------------------------------------- the SPEC §6 run loader

def _read_jsonl(path):
    """(lines, torn): JSON lines of a shard; a last line cut mid-write (no newline, not JSON) is skipped."""
    if not os.path.exists(path):
        return [], 0
    with open(path) as f:
        text = f.read()
    parts = text.split("\n")
    out, torn = [], 0
    for i, line in enumerate(parts):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            if i == len(parts) - 1:
                torn += 1
            else:
                raise ValueError("%s line %d is not JSON" % (path, i + 1))
    return out, torn


def load_run(run_dir, types=None, splits=None, layer=STATE_LAYER, with_optend=False, allow_partial=False):
    """Rows of a SPEC §6 run (every <stem>_index.json in run_dir) with the answer-position state at `layer`, and
    for Choice rows the option-end states. Returns (rows, h [n, hidden] float32, optend [n, 5, hidden] float32 or
    None (zero for non-Choice rows and for options beyond K), coverage).
    The layer order comes from the index's (else the runinfo's) "hidden_layers", else SPEC §5's (21, 28). When the
    index lists "rows", entry i names the row whose state is at h row i (run_views.py's rule): every line must sit at
    its planned row and every planned row must have a line, else the run is refused unless allow_partial."""
    index_paths = sorted(glob.glob(os.path.join(run_dir, "*_index.json")))
    if not index_paths:
        raise SystemExit("no SPEC §6 shard (<stem>_index.json) in %s" % run_dir)
    rows, hs, oes, problems, seen, sources = [], [], [], [], set(), set()
    cov = {"run_dir": run_dir, "shards": [], "planned_rows": 0, "lines": 0, "torn_lines": 0}
    for ip in index_paths:
        stem = ip[:-len("_index.json")]
        with open(ip) as f:
            index = json.load(f)
        layers, src = index.get("hidden_layers"), "index"
        if layers is None:
            rp = stem + "_runinfo.json"
            info = {}
            if os.path.exists(rp):
                with open(rp) as f:
                    info = json.load(f)
            layers, src = info.get("hidden_layers"), "runinfo"
        if layers is None:
            layers, src = list(H_LAYERS), "SPEC §5 default (21, 28)"
        sources.add(src)
        if layer not in list(layers):
            raise ValueError("%s stores layers %s, not %d" % (stem, layers, layer))
        li = list(layers).index(layer)
        planned = None
        if "rows" in index:
            planned = {}
            for pos, e in enumerate(index["rows"]):
                planned[e if isinstance(e, str) else "|".join(str(x) for x in e)] = pos
        lines, torn = _read_jsonl(stem + ".jsonl")
        name = os.path.basename(stem)
        h = np.load(stem + "_h.npy", mmap_mode="r") if lines else None
        for ln in lines:
            if ln["key"] in seen:
                raise ValueError("duplicate row %s (shard %s)" % (ln["key"], name))
            seen.add(ln["key"])
            if planned is not None and planned.get(ln["key"]) != ln["h_row"]:
                raise ValueError("row %s is not at its planned h row (shard %s)" % (ln["key"], name))
            if not 0 <= ln["h_row"] < h.shape[0]:
                raise ValueError("row %s: h_row %d outside the h store (%d rows)" % (ln["key"], ln["h_row"],
                                                                                      h.shape[0]))
        n_missing = (len(planned) - len({ln["key"] for ln in lines} & set(planned))) if planned is not None else 0
        if n_missing:
            problems.append("shard %s: %d planned rows have no line" % (name, n_missing))
        if torn:
            problems.append("shard %s: torn last line skipped" % name)
        cov["shards"].append({"stem": name, "lines": len(lines), "planned": None if planned is None else len(planned),
                              "torn": torn, "hidden_layers": list(layers), "hidden_layers_source": src})
        cov["planned_rows"] += 0 if planned is None else len(planned)
        cov["lines"] += len(lines)
        cov["torn_lines"] += torn
        sel = [ln for ln in lines
               if (types is None or ln["type"] in types) and (splits is None or ln["split"] in splits)]
        if not sel:
            continue
        idx = np.array([ln["h_row"] for ln in sel])
        hs.append(np.asarray(h[idx, li, :], dtype=np.float32))
        if with_optend:
            o = np.zeros((len(sel), 5, h.shape[2]), dtype=np.float32)
            ch = [i for i, ln in enumerate(sel) if ln.get("optend_row") is not None]
            if ch:
                om = np.load(stem + "_optend.npy", mmap_mode="r")
                o[ch] = np.asarray(om[[sel[i]["optend_row"] for i in ch], :, li, :], dtype=np.float32)
            oes.append(o)
        rows += sel
    cov.update(rows_loaded=len(rows), complete=not problems, problems=problems,
               hidden_layers_source=sorted(sources)[0] if len(sources) == 1 else ", ".join(sorted(sources)))
    if problems and not allow_partial:
        raise SystemExit("incomplete run %s:\n  %s\n(pass allow_partial to use the rows present)" % (
            run_dir, "\n  ".join(problems)))
    H = np.concatenate(hs) if hs else np.zeros((0, 0), dtype=np.float32)
    O = (np.concatenate(oes) if oes else None) if with_optend else None
    return rows, H, O, cov


def typed_data(rows, h=None, optend=None):
    """Arrays of ONE decision type from loaded rows: cand_logp padded with -inf; ordered s, valid (cumulative
    scores) or choice z, valid; label, r (checked against route2.record_vector of the record), n_frames, view,
    video_id, dataset, split, weight (NaN for the test-only views, whose SPEC §3 weight is None), item_id, key,
    positions [n, 16] (-1 padded); h and optend when given."""
    types = sorted({r["type"] for r in rows})
    if len(types) != 1:
        raise ValueError("typed_data needs rows of one decision type, got %s" % types)
    type_ = types[0]
    form = TYPES[type_]
    n = len(rows)
    n_cand = np.array([len(r["candidates"]) for r in rows], dtype=int)
    K = int(n_cand.max())
    lp = np.full((n, K), -np.inf)
    for i, r in enumerate(rows):
        if len(r["cand_logp"]) != n_cand[i]:
            raise ValueError("row %s: cand_logp and candidates differ in length" % r["key"])
        lp[i, :n_cand[i]] = r["cand_logp"]
    inside = np.arange(K)[None, :] < n_cand[:, None]
    if not np.isfinite(lp[inside]).all():
        raise ValueError("non-finite cand_logp")
    label = np.array([int(r["label"]) for r in rows])
    if ((label < 0) | (label >= n_cand)).any():
        raise ValueError("a label is outside its candidates")
    rec = np.array([r["r"] for r in rows], dtype=np.float64)
    ref = np.stack([route2.record_vector(r["record"]) for r in rows])
    if np.max(np.abs(rec - ref)) > 1e-9:
        raise ValueError("a row's r differs from route2.record_vector(record)")
    pos = np.full((n, 16), -1, dtype=np.int16)
    for i, r in enumerate(rows):
        pos[i, :len(r["positions"])] = r["positions"]
    d = {"form": form, "type": type_, "label": label, "n_cand": n_cand, "cand_logp": lp, "r": rec,
         "n_frames": np.array([int(r["record"]["n_frames"]) for r in rows]), "positions": pos,
         "weight": np.array([np.nan if r["weight"] is None else float(r["weight"]) for r in rows])}
    for k in ("key", "item_id", "view", "dataset", "split"):
        d[k] = np.array([str(r[k]) for r in rows])
    d["video_id"] = np.array([str(r["video_id"]) for r in rows])
    if form == "ordered":
        d["s"], d["valid"] = cumulative_scores(lp, n_cand)
        if type_ == "noul":
            s_row = np.array([np.nan if r.get("s") is None else float(r["s"]) for r in rows])
            known = np.isfinite(s_row)
            if known.any() and np.max(np.abs(s_row[known] - d["s"][known, 0])) > 1e-6:
                raise ValueError("a Noul row's s differs from log p(Yes) - log p(No) of its cand_logp")
    else:
        d["z"], d["valid"] = lp, inside
    if h is not None:
        d["h"] = np.asarray(h, dtype=np.float32)
    if optend is not None:
        d["optend"] = np.asarray(optend, dtype=np.float32)
    return d
