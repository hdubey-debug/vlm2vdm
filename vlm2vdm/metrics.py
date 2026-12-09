"""Metrics as the paper computes them, for probabilities p [n, K] over each row's candidates and labels y [n].

decision: the most probable candidate, a tie going to the later candidate.
log_loss: mean of -log p(label), p clipped at 1e-12.
ece: top-label expected calibration error, 10 equal-width confidence bins on [0, 1] (bin k holds [k/10, (k+1)/10),
  1.0 is in the last bin): sum over bins of bin share x |accuracy - mean confidence|.
"""
import numpy as np

EPS = 1e-12


def decisions(p):
    """Index of the most probable candidate per row; ties go to the later candidate."""
    p = np.asarray(p, dtype=np.float64)
    return p.shape[1] - 1 - np.argmax(p[:, ::-1], axis=1)


def accuracy(p, y):
    """Share of rows whose decision is the label."""
    return float(np.mean(decisions(p) == np.asarray(y, dtype=int)))


def log_loss(p, y):
    """Mean of -log p(label), p clipped at 1e-12."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    return float(np.mean(-np.log(np.clip(p[np.arange(len(y)), y], EPS, 1.0))))


def ece(p, y, n_bins=10):
    """Top-label ECE on n_bins equal-width confidence bins."""
    p = np.asarray(p, dtype=np.float64)
    conf = p.max(axis=1)
    correct = (decisions(p) == np.asarray(y, dtype=int)).astype(float)
    bins = np.clip(np.floor(conf * n_bins).astype(int), 0, n_bins - 1)
    gap = np.bincount(bins, weights=correct - conf, minlength=n_bins)
    return float(np.abs(gap).sum() / len(conf))
