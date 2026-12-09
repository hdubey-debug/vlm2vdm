"""VLM2VDM Model Zoo: download, verify and load the v0.1.0 release files.

Six files are published with GitHub Release v0.1.0:
  preds_yesno.npz, preds_choice.npz, preds_score.npz   release predictions on the 500-clip benchmark
  frozen_params.npz, frozen_params.json                 fitted 1-Temp, View-Head, State-Head parameters
  kllora_row17500_bf16.safetensors                      the KL-LoRA adapter for Tarsier2-7B (bf16)

Everything here needs numpy only; torch (and safetensors) are imported by apply_kllora when it is called.
"""
import hashlib
import json
import os
import pathlib
import shutil
import struct
import urllib.request

import numpy as np

RELEASE_URL = "https://github.com/hdubey-debug/vlm2vdm/releases/download/v0.1.0/"
METHODS = ("Direct", "1-Temp", "View-Head", "State-Head", "KL-LoRA")
FRAMES = ("30f", "16f", "8f", "4f", "0f")
STRUCTURES = ("yesno", "choice", "score")
ASSETS = {
    "kllora_row17500_bf16.safetensors": {"sha256": "488ee58572399e7b67acecaad804708a19362437ca14ab3140dbe88a0af4311e", "size": 80778960},
    "frozen_params.npz": {"sha256": "ecfb695798ccce8e8a579125b9680b28c6afa091aad8d8e29816d499ee6a7412", "size": 11195318},
    "frozen_params.json": {"sha256": "cebc6f25283f3b45b8d0495d16ede1e61a1c972cb3330af99bfdc5bbd4d6e98a", "size": 35481},
    "preds_yesno.npz": {"sha256": "74353c648c75a9848fd7d25a8d826d7626f8a81dc5643c13c8a130252698edcd", "size": 931391},
    "preds_choice.npz": {"sha256": "2528dffafbd93568a4df0a2b85d2b20f40d260ddee241a703508336080085bbb", "size": 1590409},
    "preds_score.npz": {"sha256": "9b5caf24f74e09495c4622b6e98e0141d77569a5de2963c2740932e3e5aad172", "size": 1253651},
}
ADAPTER_FILE = "kllora_row17500_bf16.safetensors"
N_FRAMES = {"30f": 30, "16f": 16, "8f": 8, "4f": 4, "0f": 0}

_PRED_ARRAYS = {"Direct": "p__direct", "1-Temp": "p__1temp", "View-Head": "p__view_head",
                "State-Head": "p__state_head", "KL-LoRA": "p__kllora", "Matched State-Head": "p__matched_state_head"}
_POST_HOC_ARRAYS = {"per-view temp": "p__per_view_temp", "per-level": "p__per_level"}
_ROW_ARRAYS = ("key", "item_id", "clip_id", "frames", "label", "n_cand", "scope", "hit", "evidence_span", "fps")


# ---------------------------------------------------------------- download and verify

def sha256_file(path):
    """SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _verified(path, name):
    info = ASSETS[name]
    return path.is_file() and path.stat().st_size == info["size"] and sha256_file(path) == info["sha256"]


def download_zoo(dest="zoo", files=None, local_dir=None, verify=True):
    """Fetch release files into `dest` and return its path.

    files: names from ASSETS (None = all six). A file already in `dest` is kept when it verifies (or when verify is
    False). local_dir: copy from this folder instead of downloading (offline use). Each new file is checked against
    its SHA-256 and size before it is moved into place; a mismatch raises ValueError and leaves nothing behind.
    """
    dest = pathlib.Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    names = list(ASSETS) if files is None else list(files)
    for name in names:
        if name not in ASSETS:
            raise ValueError("unknown release file %r (known: %s)" % (name, ", ".join(ASSETS)))
        target = dest / name
        if target.is_file() and (not verify or _verified(target, name)):
            continue
        tmp = dest / (name + ".part")
        try:
            if local_dir is not None:
                shutil.copyfile(str(pathlib.Path(local_dir) / name), str(tmp))
            else:
                urllib.request.urlretrieve(RELEASE_URL + name, str(tmp))
            if verify and not _verified(tmp, name):
                raise ValueError("SHA-256 mismatch for %s: expected %s (%d bytes), got %s (%d bytes)" % (
                    name, ASSETS[name]["sha256"], ASSETS[name]["size"], sha256_file(tmp), tmp.stat().st_size))
            os.replace(str(tmp), str(target))
        finally:
            if tmp.exists():
                tmp.unlink()
    return dest


def _need(zoo_dir, name):
    path = pathlib.Path(zoo_dir) / name
    if not path.is_file():
        raise FileNotFoundError("%s not found in %s; run zoo.download_zoo(%r) first" % (name, zoo_dir, str(zoo_dir)))
    return path


# ---------------------------------------------------------------- release predictions

class Preds:
    """Release predictions of one structure: one row per (item, frame budget).

    probs: {method: [n, K] probabilities over the row's candidates (0 past n_cand)} for METHODS and
    "Matched State-Head"; post_hoc: the per-view temperature ("per-view temp", NaN at 30f) and, for score, the
    per-level head ("per-level"). Row arrays: key ("<item_id>|<frames>"), item_id, clip_id, frames, label,
    n_cand, scope, hit, evidence_span, fps.
    """

    def __init__(self, structure, arrays):
        self.structure = structure
        self.probs = {m: arrays[k] for m, k in _PRED_ARRAYS.items()}
        self.post_hoc = {m: arrays[k] for m, k in _POST_HOC_ARRAYS.items() if k in arrays}
        for k in _ROW_ARRAYS:
            setattr(self, k, arrays[k])

    def __len__(self):
        return len(self.key)


def load_preds(structure, zoo_dir="zoo"):
    """Preds of one structure ("yesno", "choice" or "score") from preds_<structure>.npz in zoo_dir."""
    if structure not in STRUCTURES:
        raise ValueError("structure must be one of %s, got %r" % (STRUCTURES, structure))
    with np.load(str(_need(zoo_dir, "preds_%s.npz" % structure)), allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return Preds(structure, arrays)


# ---------------------------------------------------------------- frozen heads (numpy)

def _log_sigmoid(z):
    return -np.logaddexp(0.0, -np.asarray(z, dtype=np.float64))


def _cumulative_scores(cand_logp, n_cand):
    """(s [n, L-1], valid): s_k = log P(level >= k) - log P(level < k), k = 2..L of each row (NaN where invalid)."""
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


def _level_logprobs(u):
    """log p(level) from cumulative logits u [n, L-1] (non-increasing along k; -inf = a level the row lacks)."""
    u = np.asarray(u, dtype=np.float64)
    if np.isnan(u).any() or np.isposinf(u).any():
        raise ValueError("cumulative logits must be finite or -inf")
    with np.errstate(invalid="ignore"):
        if (np.diff(u, axis=1) > 0).any():
            raise ValueError("cumulative logits rise along k: some level probability would be negative")
        n = len(u)
        U = np.concatenate([np.full((n, 1), np.inf), u, np.full((n, 1), -np.inf)], axis=1)
        a, b = U[:, :-1], U[:, 1:]
        lp = _log_sigmoid(a) + _log_sigmoid(-b) + np.log(-np.expm1(b - a))
    lp[np.isneginf(a)] = -np.inf
    return lp


def _probs(form, logits):
    if form == "ordered":
        return np.exp(_level_logprobs(logits))
    ell = np.asarray(logits, dtype=np.float64)
    m = np.max(ell, axis=1, keepdims=True)
    return np.exp(ell - m - np.log(np.sum(np.exp(ell - m), axis=1, keepdims=True)))


def _row_probs(form, logits):
    """Probabilities per row; NaN rows where a method gives no prediction."""
    width = logits.shape[1] if form == "choice" else logits.shape[1] + 1
    p = np.full((len(logits), width), np.nan)
    ok = ~np.isnan(logits).any(axis=1)
    if ok.any():
        p[ok] = _probs(form, logits[ok])
    return p


def _uniform_logits(form, valid):
    valid = np.asarray(valid, dtype=bool)
    if form != "ordered":
        return np.where(valid, 0.0, -np.inf)
    s, _ = _cumulative_scores(np.zeros((len(valid), valid.shape[1] + 1)), valid.sum(axis=1) + 1)
    return np.where(valid, s, -np.inf)


def _slope_feats(kind, d):
    one = np.ones((len(d["valid"]), 1))
    if kind == "T":
        return one
    if kind == "A":
        return np.hstack([one, np.asarray(d["r"], dtype=np.float64)])
    return np.hstack([one, np.asarray(d["x"], dtype=np.float64)])


def _choice_phi(kind, d, n_pos):
    z = np.asarray(d["z"], dtype=np.float64)
    valid = np.asarray(d["valid"], dtype=bool)
    n, K = z.shape
    if valid[:, n_pos:].any():
        raise ValueError("rows show more options than the fitted parameters have positions (%d)" % n_pos)
    G = _slope_feats(kind, d)
    parts = [np.where(valid, z, 0.0)[:, :, None] * G[:, None, :]]
    if kind != "T":
        P = np.zeros((n, K, n_pos - 1))
        for i in range(1, min(K, n_pos)):
            P[:, i, i - 1] = 1.0
        g = 1.0 - np.asarray(d["n_frames"], dtype=np.float64) / 16.0
        parts += [P, P * g[:, None, None]]
    Phi = np.concatenate(parts, axis=2)
    Phi[~valid] = 0.0
    return Phi, valid


def _fitted_logits(hp, d):
    """Logits of one fitted parameter set (kind T, A or D) for the rows of d."""
    form, kind = hp["form"], hp["kind"]
    if hp.get("clipped"):
        return _uniform_logits(form, d["valid"])
    theta = np.asarray(hp["theta"], dtype=np.float64)
    floor = hp["floor"]
    if form == "ordered":
        G = _slope_feats(kind, d)
        H = None if kind == "T" else G
        s = np.asarray(d["s"], dtype=np.float64)
        valid = np.asarray(d["valid"], dtype=bool)
        slope = G @ theta[:G.shape[1]]
        offset = H @ theta[G.shape[1]:] if H is not None else np.zeros(len(slope))
        sl = np.maximum(slope, floor) if floor is not None else slope
        return np.where(valid, sl[:, None] * np.where(valid, s, 0.0) + offset[:, None], -np.inf)
    Phi, valid = _choice_phi(kind, d, hp["n_pos"])
    return np.where(valid, Phi @ theta, -np.inf)


def _rescale(form, logits, s3):
    out = np.asarray(logits, dtype=np.float64) * s3["tau"]
    return out + s3["c"] if form == "ordered" else out


def _per_view_logits(form, temps, d):
    view = np.asarray(d["view"])
    nf = np.asarray(d["n_frames"])
    base = np.asarray(d["s"] if form == "ordered" else d["z"], dtype=np.float64)
    valid = np.asarray(d["valid"], dtype=bool)
    sixteen = [v for v, t in temps.items() if t["n_frames"] == [16]]
    fallback = sixteen[0] if len(sixteen) == 1 else None
    out = np.full(base.shape, np.nan)
    for v in sorted(set(view.tolist())):
        m = view == v
        if v in temps:
            src = v
        elif fallback is not None and (nf[m] == 16).all():
            src = fallback
        else:
            continue
        if temps[src].get("clipped"):
            out[m] = _uniform_logits(form, valid[m])
        else:
            out[m] = np.where(valid[m], temps[src]["tau"] * np.where(valid[m], base[m], 0.0), -np.inf)
    return out


def _project(hidden, sm):
    return ((np.asarray(hidden, dtype=np.float64) - sm["pca_mean"]) @ sm["pca_components"] - sm["x_mean"]) / sm["x_sd"]


class FrozenHeads:
    """Fitted parameters per structure (params[structure][method]) and the layer-28 state maps
    (maps[structure]["State-Head" | "Matched State-Head"]: pca_mean, pca_components, x_mean, x_sd)."""

    METHODS = ("Direct", "1-Temp", "per-view temp", "View-Head", "State-Head", "Matched State-Head", "KL-LoRA")

    def __init__(self, params, maps):
        self.params = params
        self.maps = maps

    def apply(self, structure, method, logits, n_cand=None, frames=None, n_frames=None, record=None, hidden=None):
        """Probabilities [n, K] of one method for rows of one structure.

        logits: [n, K] log-scores of each row's candidates in candidate order, from the Direct readout of
          Tarsier2-7B (for "KL-LoRA": the readout of the model with the KL-LoRA adapter). Adding a constant to a
          row changes nothing, so log-probabilities work. Entries past a row's last candidate are ignored.
        n_cand: [n] number of candidates per row (default: the count of finite entries, which must come first).
        frames: [n] frame-budget labels ("30f", "16f", "8f", "4f", "0f"); needed by "per-view temp" and used for
          n_frames when n_frames is not given.
        n_frames: [n] frames shown; needed by View-Head, and by State-Head / Matched State-Head for choice.
        record: [n, 4] view record (n_frames/16, covered_share, mean_gap_seconds, is_none); needed by View-Head.
        hidden: [n, 3584] layer-28 answer state; needed by State-Head, Matched State-Head.
        Rows without a prediction ("per-view temp" at 30f) are NaN.
        """
        if structure not in self.params:
            raise ValueError("structure must be one of %s, got %r" % (tuple(self.params), structure))
        if method not in self.METHODS:
            raise ValueError("method must be one of %s, got %r" % (self.METHODS, method))
        sp = self.params[structure]
        form = sp["form"]
        lg = np.asarray(logits, dtype=np.float64)
        if lg.ndim != 2:
            raise ValueError("logits must be [n, K]")
        n, K = lg.shape
        if n_cand is None:
            fin = np.isfinite(lg)
            n_cand = fin.sum(axis=1)
            if not np.array_equal(fin, np.arange(K)[None, :] < n_cand[:, None]):
                raise ValueError("finite log-scores must come first in each row (or pass n_cand)")
        n_cand = np.asarray(n_cand, dtype=int)
        inside = np.arange(K)[None, :] < n_cand[:, None]
        lp = np.where(inside, lg, -np.inf)
        if not np.isfinite(lp[inside]).all():
            raise ValueError("non-finite log-score inside a row's candidates")
        if n_frames is None and frames is not None:
            n_frames = [N_FRAMES[f] for f in np.asarray(frames).tolist()]
        d = {"valid": inside, "cand_logp": lp}
        if form == "ordered":
            d["s"], d["valid"] = _cumulative_scores(lp, n_cand)
        else:
            d["z"] = lp
        if n_frames is not None:
            d["n_frames"] = np.asarray(n_frames)
        if record is not None:
            d["r"] = np.asarray(record, dtype=np.float64)
        valid = d["valid"]

        if method == "KL-LoRA":
            out = _rescale("choice", np.where(inside, lp, 0.0), sp["KL-LoRA"])
            return _probs("choice", np.where(inside, out, -np.inf))
        if method == "Direct":
            base = np.asarray(d["s"] if form == "ordered" else d["z"], dtype=np.float64)
            return _row_probs(form, np.where(valid, np.where(valid, base, 0.0), -np.inf))
        if method == "1-Temp":
            return _row_probs(form, _fitted_logits(sp["1-Temp"], d))
        if method == "per-view temp":
            if frames is None:
                raise ValueError("per-view temp needs frames")
            d["view"] = np.asarray(frames)
            if "n_frames" not in d:
                raise ValueError("per-view temp needs frames or n_frames")
            return _row_probs(form, _per_view_logits(form, sp["per-view temp"], d))
        hp = sp[method]
        if method == "View-Head":
            if record is None or "n_frames" not in d:
                raise ValueError("View-Head needs record and n_frames (or frames)")
        else:
            if hidden is None:
                raise ValueError("%s needs hidden (the layer-28 answer state)" % method)
            if form == "choice" and "n_frames" not in d:
                raise ValueError("%s for choice needs n_frames (or frames)" % method)
            d["x"] = _project(hidden, self.maps[structure][method])
        return _row_probs(form, _rescale(form, _fitted_logits(hp, d), hp["step3"]))


def load_frozen_heads(zoo_dir="zoo"):
    """FrozenHeads from frozen_params.json and frozen_params.npz in zoo_dir."""
    with open(str(_need(zoo_dir, "frozen_params.json"))) as f:
        obj = json.load(f)
    kinds = {"state_head": "State-Head", "matched_state_head": "Matched State-Head"}
    maps = {}
    with np.load(str(_need(zoo_dir, "frozen_params.npz")), allow_pickle=False) as z:
        for key in z.files:
            structure, kind, field = key.split("__")
            maps.setdefault(structure, {}).setdefault(kinds[kind], {})[field] = z[key]
    return FrozenHeads(obj["structures"], maps)


# ---------------------------------------------------------------- KL-LoRA adapter (torch)

def read_safetensors_header(path):
    """The JSON header of a .safetensors file (tensor names, dtypes, shapes and "__metadata__"); stdlib only."""
    with open(str(path), "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n).decode("utf-8"))


_LORA_LINEAR = []


def _lora_linear_class():
    """The adapter module (defined on first use so that importing this file does not need torch)."""
    if _LORA_LINEAR:
        return _LORA_LINEAR[0]
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class LoRALinear(nn.Module):
        """base(x) + scale * B A x, the branch in float32 and cast to the base output dtype (A, B float32)."""

        def __init__(self, base, r, alpha, dropout, a, b):
            super().__init__()
            if not isinstance(base, nn.Linear):
                raise TypeError("LoRA wraps nn.Linear modules, got %s" % type(base).__name__)
            self.base = base
            self.r, self.alpha, self.scale, self.dropout_p = int(r), alpha, float(alpha) / float(r), float(dropout)
            if tuple(a.shape) != (self.r, base.in_features) or tuple(b.shape) != (base.out_features, self.r):
                raise ValueError("adapter shapes %s, %s do not fit Linear(%d -> %d) at rank %d" % (
                    tuple(a.shape), tuple(b.shape), base.in_features, base.out_features, self.r))
            dev = base.weight.device
            self.lora_A = nn.Parameter(a.detach().to(device=dev, dtype=torch.float32).clone())
            self.lora_B = nn.Parameter(b.detach().to(device=dev, dtype=torch.float32).clone())
            self.enabled = True
            self.dropout_active = False
            self.train(base.training)

        @property
        def weight(self):
            return self.base.weight

        @property
        def bias(self):
            return self.base.bias

        def forward(self, x):
            out = self.base(x)
            if not self.enabled:
                return out
            h = x.to(torch.float32)
            if self.dropout_active and self.dropout_p > 0:
                h = F.dropout(h, p=self.dropout_p, training=True)
            delta = F.linear(F.linear(h, self.lora_A), self.lora_B) * self.scale
            return out + delta.to(out.dtype)

    _LORA_LINEAR.append(LoRALinear)
    return LoRALinear


def apply_kllora(model, adapter_path):
    """Attach the KL-LoRA adapters to a loaded Tarsier2-7B and load the release weights; returns the model.

    Every nn.Linear named q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj or down_proj under
    model.language_model.model.layers is replaced by a LoRALinear holding it as .base (rank 16, alpha 32, so
    y = base(x) + 2 * B(A x), computed in float32 and cast to the base output dtype; dropout off). A and B are
    float32 parameters holding the bf16 release values (bf16 to float32 is exact). Base parameters get
    requires_grad False. The wrapped module names must equal the adapter file's names exactly, else ValueError.
    """
    import torch.nn as nn
    from safetensors.torch import load_file
    header = read_safetensors_header(adapter_path)
    meta = header.get("__metadata__", {})
    r, alpha, dropout = int(meta["rank"]), int(meta["alpha"]), float(meta["dropout"])
    targets = tuple(meta["target_modules"].split(","))
    root = model
    for part in meta["module_root"].split("."):
        root = getattr(root, part)
    LoRALinear = _lora_linear_class()
    found = []
    for name, module in root.named_modules():
        if isinstance(module, LoRALinear):
            raise RuntimeError("%s already carries an adapter" % (name or "<root>"))
        for child_name, child in module.named_children():
            if child_name in targets and isinstance(child, nn.Linear):
                found.append(("%s.%s" % (name, child_name) if name else child_name, module, child_name))
    want = {n + "." + k for n, _, _ in found for k in ("lora_A", "lora_B")}
    have = set(header) - {"__metadata__"}
    if want != have:
        raise ValueError("adapter names do not match the model: %d missing, %d unexpected (e.g. %s)" % (
            len(have - want), len(want - have), sorted((have - want) | (want - have))[:3]))
    tensors = load_file(str(adapter_path))
    for name, parent, attr in found:
        base = getattr(parent, attr)
        setattr(parent, attr, LoRALinear(base, r, alpha, dropout, tensors[name + ".lora_A"],
                                         tensors[name + ".lora_B"]))
    lora_ids = {id(p) for m in root.modules() if isinstance(m, LoRALinear) for p in (m.lora_A, m.lora_B)}
    for p in model.parameters():
        p.requires_grad_(id(p) in lora_ids)
    return model
