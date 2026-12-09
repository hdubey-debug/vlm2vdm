"""Training of Experiment 2 (SPEC_EXP2 §4): the LoRA of lora.py on frozen Tarsier2-7B, proper scoring losses plus a
masked forward-KL anchor against the same model with every LoRA branch off.

  <tarsier python> train_exp2.py --run <name>        (GPU; ops/train.sbatch). Rerunning resumes from the last
                                                      checkpoint; a finished run (train_done.json) exits at once.

Per row: L = proper + BETA * (KL_nc + KL_mass + KL_text), BETA = 1.0, on the candidate-renormalised readout of
readout_typed (candidate token groups of TypedReadout.candidate_ids; log-softmax over the full vocabulary in float32):
  proper   Noul -log p(label) over [No, Yes]; Choice -log p(correct letter); Score sum over k = 2..L of the binary log
           loss of "level >= k", log P(>= k) = logsumexp of the candidate log-probabilities of levels >= k and
           log P(< k) = logsumexp of those below k (both in log space).
  KL_nc    at the answer position, KL(p_ref || p_theta) over the NON-candidate tokens, each renormalised over that set.
  KL_mass  Bernoulli KL between the reference's and the model's total candidate mass at the answer position.
  KL_text  mean over the KL text positions (model_exp2.text_positions) of the full-vocabulary KL(p_ref || p_theta).
  The reference pass runs with no gradient on the same inputs; the vision features are shared (model_exp2.build_inputs
  once per row). The LoRA input dropout is on for the trained pass only.
Sampling, row i (0-based; RNG = numpy default_rng([SEED, i]), so a resumed run draws exactly the same rows): a type
uniformly from (noul, choice, score); Choice an E2-train question, Noul an E2-train claim, Score a pool with
probability 1/2 (lsvq, nextqa) then an item uniformly; the view with probability proportional to its SPEC §3 weight
(full_* 1.0, left_*/right_* 0.5, none 1.0); Choice: a fresh uniform permutation of the 5 options (same RNG), the label
follows the correct option. torch is seeded per row from (SEED, i) for the dropout masks.
Optimisation: R = 21,000 rows, gradient accumulation of 8 rows (each row's loss / 8) -> 2,625 AdamW steps (lr 1e-4,
betas 0.9/0.999, eps 1e-8, weight decay 0) on the LoRA parameters; global grad-norm clip 1.0; lr of step s (0-based):
lr * (s + 1) / 100 for s < 100, then lr * (0.1 + 0.9 * (1 + cos(pi * (s - 100) / (2625 - 1 - 100))) / 2), so the last
step runs at 0.1 * lr. Seed 20261130.
Validation at rows 0, 2,500, 5,000, ..., 20,000 and 21,000, i.e. after that many rows. 2,500 is not a multiple of 8, so
validations at 2,500, 7,500, 12,500 and 17,500 fall inside an accumulation window: they measure the parameters of the
optimizer steps completed so far, and the gradients already accumulated for the open step are saved in the checkpoint
and restored on resume, so a resumed run continues exactly. Each validation:
  panel   every panel row (data/role_panel_exp2.jsonl: item x its 3 views), LoRA on, readout_typed.candidate_readout
          (float64). Metric = mean over the three types of the type's view-weighted mean log loss (-log p(label), p
          clipped at 1e-12 as vcdm_typed's evaluation); Score: the mean over its two datasets (lsvq, nextqa).
  logged  per type and view: n, accuracy, mean top-label confidence, mean log loss; the mean of each loss term over
          the training rows since the last validation (per type and overall); the train-vs-panel gap at `none` per
          type = panel log loss at none - training log loss at none (the same -log p(label), over the training rows
          at none since the last validation).
  drift   mean per-token NLL (teacher-forced, current model) of the 100 stored greedy captions minus that at row 0.
          The captions are generated once at the start with LoRA off (full_d, "Describe the video in detail.", 128
          new tokens max, greedy) and stored in runs/<run>/captions.json (data/role_caption_exp2.json lists the videos).
Stops (EXPECTATIONS_EXP2_20261130.md §2): drift > 0.10 nats/token; a non-finite loss (a non-finite gradient norm
counts as one); no improvement of the panel metric over its best for 4 validations in a row. Selected checkpoint =
the best panel metric among validations with drift <= 0.10 (ties: the earliest).
Files: checkpoints/<run>/ckpt_row%05d.pt after every validation (LoRA, accumulated gradients, optimizer, RNG
states, counters, validation history) and checkpoints/<run>/last.json; runs/<run>/validations.jsonl (one line per
validation, rebuilt from the checkpoint on resume), steps.jsonl (one line per optimizer step), captions.json,
runinfo.json, and train_done.json (selected checkpoint, stop reason, history).
"""
import argparse
import collections
import hashlib
import json
import math
import os
import random
import sys
import time

sys.dont_write_bytecode = True          # never write bytecode into ../vcdm_typed, ../vlm2vcdm or the Tarsier code
import numpy as np  # noqa: E402

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
SEMESTER_DIR = os.path.dirname(PKG_DIR)
TYPED_DIR = os.path.join(SEMESTER_DIR, "vcdm_typed")
if TYPED_DIR not in sys.path:
    sys.path.append(TYPED_DIR)
import views_grid  # noqa: E402  (vcdm_typed, read-only)

SPEC_PATH = os.path.join(PKG_DIR, "SPEC_EXP2.md")
EXPECTATIONS = os.path.join(PKG_DIR, "EXPECTATIONS_EXP2_20261130.md")
DATA_DIR = os.path.join(PKG_DIR, "data")
ROLE_TRAIN = os.path.join(DATA_DIR, "role_train_exp2.jsonl")
ROLE_PANEL = os.path.join(DATA_DIR, "role_panel_exp2.jsonl")
ROLE_CAPTION = os.path.join(DATA_DIR, "role_caption_exp2.json")
RUNS_DIR = os.path.join(PKG_DIR, "runs")
CKPT_DIR = os.path.join(PKG_DIR, "checkpoints")

SEED = 20261130
BETA = 1.0
R_TOTAL = 21000
ACCUM = 8
LR = 1e-4
BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
WEIGHT_DECAY = 0.0
WARMUP = 100
LR_FLOOR = 0.1
CLIP = 1.0
VAL_EVERY = 2500
DRIFT_MAX = 0.10            # EXPECTATIONS_EXP2_20261130.md §2
PATIENCE = 4                # EXPECTATIONS_EXP2_20261130.md §2
LOG_LOSS_EPS = 1e-12        # vcdm_typed eval_typed.py: -log p(label), p clipped at 1e-12
TYPES = ("noul", "choice", "score")
SCORE_POOLS = ("lsvq", "nextqa")
GRID_VIEWS = views_grid.GRID_VIEWS
VIEW_NAMES = tuple(v for v, _, _ in GRID_VIEWS)
VIEW_POS = {v: list(p) for v, p, _ in GRID_VIEWS}
VIEW_WEIGHT = {v: w for v, _, w in GRID_VIEWS}
VIEW_P = np.array([w for _, _, w in GRID_VIEWS], dtype=np.float64) / sum(w for _, _, w in GRID_VIEWS)
TERMS = ("total", "proper", "kl_nc", "kl_mass", "kl_text")
CKPT_FORMAT = "vcdm_lora/train_ckpt_v1"


def n_steps(rows=R_TOTAL, accum=ACCUM):
    if rows % accum:
        raise ValueError("rows %d is not a multiple of the accumulation %d" % (rows, accum))
    return rows // accum


def validation_rows(rows=R_TOTAL, every=VAL_EVERY):
    """Rows (after how many training rows) at which a validation runs: 0, every, 2 every, ..., and the last row."""
    out = list(range(0, rows, every))
    return out + [rows] if out[-1] != rows else out


# ---------------------------------------------------------------- losses (torch)

def candidate_log_masses(logp, groups):
    """log of each candidate's mass: logsumexp of its token log-probabilities (full-vocabulary log-softmax)."""
    import torch
    return torch.stack([torch.logsumexp(logp[[int(i) for i in g]], dim=0) for g in groups])


def proper_loss(cand_logp, label, typ):
    """SPEC_EXP2 §4 proper loss on the candidate-renormalised log-probabilities (levels in candidate order)."""
    import torch
    label = int(label)
    if typ in ("noul", "choice"):
        return -cand_logp[label]
    if typ != "score":
        raise ValueError("unknown type %r" % (typ,))
    terms = []
    for k in range(1, int(cand_logp.shape[0])):          # "level >= k+1" (1-based) = candidate indices k..L-1
        ge = torch.logsumexp(cand_logp[k:], dim=0)
        lt = torch.logsumexp(cand_logp[:k], dim=0)
        terms.append(-(ge if label >= k else lt))
    return torch.stack(terms).sum()


def _kl_terms(logp_ref, logp):
    """sum p_ref (log p_ref - log p) over the last axis, with 0 where p_ref underflows to 0."""
    import torch
    p = torch.exp(logp_ref)
    return torch.where(p > 0, p * (logp_ref - logp), torch.zeros_like(p)).sum(-1)


def answer_kl_terms(logp_ref, logp, cand_ids):
    """(KL_nc, KL_mass) at the answer position from full-vocabulary log-probabilities [V]."""
    import torch
    mask = torch.zeros(logp.shape[-1], dtype=torch.bool, device=logp.device)
    mask[torch.as_tensor([int(i) for i in cand_ids], dtype=torch.long, device=logp.device)] = True
    nc = ~mask
    lc_ref, lc = torch.logsumexp(logp_ref[mask], 0), torch.logsumexp(logp[mask], 0)
    ln_ref, ln = torch.logsumexp(logp_ref[nc], 0), torch.logsumexp(logp[nc], 0)
    kl_nc = _kl_terms(logp_ref[nc] - ln_ref, logp[nc] - ln)
    kl_mass = torch.exp(lc_ref) * (lc_ref - lc) + torch.exp(ln_ref) * (ln_ref - ln)
    return kl_nc, kl_mass


def text_kl(ref_logits, logits):
    """Mean over positions of the full-vocabulary KL(p_ref || p_theta); logits [k, V]."""
    import torch
    return _kl_terms(torch.log_softmax(ref_logits.float(), -1), torch.log_softmax(logits.float(), -1)).mean()


def row_loss(ans, txt, ref_ans, ref_txt, groups, label, typ, beta=BETA):
    """Every term of one row (tensors; cand_logp detached)."""
    import torch
    logp = torch.log_softmax(ans.float(), -1)
    logp_ref = torch.log_softmax(ref_ans.float(), -1)
    log_mass = candidate_log_masses(logp, groups)
    cand_logp = log_mass - torch.logsumexp(log_mass, 0)
    proper = proper_loss(cand_logp, label, typ)
    kl_nc, kl_mass = answer_kl_terms(logp_ref, logp, [i for g in groups for i in g])
    kl_t = text_kl(ref_txt, txt)
    total = proper + beta * (kl_nc + kl_mass + kl_t)
    return {"total": total, "proper": proper, "kl_nc": kl_nc, "kl_mass": kl_mass, "kl_text": kl_t,
            "cand_logp": cand_logp.detach()}


def log_loss(cand_logp, label):
    """-log p(label) with p clipped at 1e-12 (vcdm_typed's log loss)."""
    return float(-math.log(min(max(math.exp(float(cand_logp[int(label)])), LOG_LOSS_EPS), 1.0)))


# ---------------------------------------------------------------- schedule

def lr_at(step, total=None, lr=LR, warmup=WARMUP, floor=LR_FLOOR):
    """Learning rate of optimizer step `step` (0-based): linear warm-up over `warmup` steps, then cosine to floor*lr at
    the last step."""
    total = n_steps() if total is None else total
    if step < warmup:
        return lr * (step + 1) / float(warmup)
    p = (step - warmup) / float(max(total - 1 - warmup, 1))
    return lr * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0))))


def row_seed(row, seed=SEED):
    return int(hashlib.sha256(("exp2|torch|%d|%d" % (seed, row)).encode("utf-8")).hexdigest()[:15], 16)


# ---------------------------------------------------------------- data and sampling

def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def train_pools(lines):
    """{choice, noul, lsvq, nextqa: [role lines]} from data/role_train_exp2.jsonl (file order, which is sorted)."""
    pools = collections.defaultdict(list)
    for x in lines:
        if x["role"] != "train":
            raise ValueError("%s is not a training line" % x["item_id"])
        pools[x["pool"]].append(x)
    want = ("choice", "noul") + SCORE_POOLS
    if sorted(pools) != sorted(want) or any(not pools[k] for k in want):
        raise ValueError("training pools %s, expected %s" % (sorted(pools), want))
    return dict(pools)


def permuted(item, perm):
    """A Choice item with its options shown in order perm (options[j] = item options[perm[j]]); the label follows."""
    out = dict(item)
    out["options"] = [item["options"][p] for p in perm]
    out["label"] = list(perm).index(item["label"])
    return out


class Sampler:
    """SPEC_EXP2 §4 sampling; row i is a function of (seed, i) alone."""

    def __init__(self, pools, seed=SEED):
        self.pools, self.seed = pools, seed

    def sample(self, row):
        rng = np.random.default_rng([self.seed, int(row)])
        typ = TYPES[int(rng.integers(len(TYPES)))]
        pool = SCORE_POOLS[int(rng.integers(len(SCORE_POOLS)))] if typ == "score" else typ
        line = self.pools[pool][int(rng.integers(len(self.pools[pool])))]
        view = VIEW_NAMES[int(rng.choice(len(VIEW_NAMES), p=VIEW_P))]
        item, perm = line["item"], None
        if typ == "choice":
            perm = [int(p) for p in rng.permutation(len(item["options"]))]
            item = permuted(item, perm)
        if item["type"] != typ:
            raise RuntimeError("%s drawn as %s" % (line["item_id"], typ))
        return {"row": int(row), "type": typ, "pool": pool, "item_id": line["item_id"], "item": item, "view": view,
                "positions": VIEW_POS[view], "weight": VIEW_WEIGHT[view], "perm": perm}


def panel_rows(lines):
    """[(role line, view, positions, weight)] of the validation panel, in file order."""
    out = []
    for x in lines:
        if x["role"] != "panel" or len(x["views"]) != 3:
            raise ValueError("%s is not a 3-view panel line" % x["item_id"])
        for v in x["views"]:
            out.append((x, v, VIEW_POS[v], VIEW_WEIGHT[v]))
    return out


# ---------------------------------------------------------------- validation summary

def panel_summary(results):
    """results: [{type, dataset, view, weight, label, cand_logp}] -> metric and the logged tables."""
    by_type = collections.defaultdict(list)
    for r in results:
        p = np.exp(np.asarray(r["cand_logp"], dtype=np.float64))
        r = dict(r, ll=log_loss(r["cand_logp"], r["label"]), correct=int(np.argmax(p) == r["label"]),
                 conf=float(p.max()))
        by_type[r["type"]].append(r)

    def wmean(rows):
        w = np.array([x["weight"] for x in rows], dtype=np.float64)
        return float(np.sum(w * np.array([x["ll"] for x in rows])) / np.sum(w))

    per_type, per_view = {}, {}
    for typ in TYPES:
        rows = by_type.get(typ, [])
        if not rows:
            raise ValueError("no panel rows of type %s" % typ)
        if typ == "score":
            ds = {d: wmean([x for x in rows if x["dataset"] == d]) for d in SCORE_POOLS}
            per_type[typ] = {"weighted_log_loss": float(np.mean([ds[d] for d in SCORE_POOLS])), "by_dataset": ds}
        else:
            per_type[typ] = {"weighted_log_loss": wmean(rows)}
        per_type[typ]["n"] = len(rows)
        per_view[typ] = {}
        for v in VIEW_NAMES:
            vr = [x for x in rows if x["view"] == v]
            if vr:
                per_view[typ][v] = {"n": len(vr), "accuracy": float(np.mean([x["correct"] for x in vr])),
                                    "mean_confidence": float(np.mean([x["conf"] for x in vr])),
                                    "mean_log_loss": float(np.mean([x["ll"] for x in vr]))}
    metric = float(np.mean([per_type[t]["weighted_log_loss"] for t in TYPES]))
    return {"metric": metric, "per_type": per_type, "per_type_view": per_view}


class Interval:
    """Training statistics since the last validation (loss terms per type; log loss at none per type)."""

    def __init__(self):
        self.sums = {t: collections.Counter() for t in TYPES}
        self.n = collections.Counter()
        self.none_ll = collections.defaultdict(list)

    def add(self, typ, view, terms, ll):
        self.n[typ] += 1
        for k in TERMS:
            self.sums[typ][k] += terms[k]
        if view == "none":
            self.none_ll[typ].append(ll)

    def summary(self, panel):
        out = {"rows": dict(self.n), "loss_terms": {}, "gap_none": {}}
        n_all = sum(self.n.values())
        for t in TYPES:
            if self.n[t]:
                out["loss_terms"][t] = {k: self.sums[t][k] / self.n[t] for k in TERMS}
        if n_all:
            out["loss_terms"]["all"] = {k: sum(self.sums[t][k] for t in TYPES) / n_all for k in TERMS}
        for t in TYPES:
            pv = panel["per_type_view"].get(t, {}).get("none")
            tr = self.none_ll.get(t)
            out["gap_none"][t] = {"panel_none_log_loss": pv["mean_log_loss"] if pv else None,
                                  "train_none_log_loss": float(np.mean(tr)) if tr else None,
                                  "train_none_rows": len(tr) if tr else 0,
                                  "gap": (pv["mean_log_loss"] - float(np.mean(tr))) if (pv and tr) else None}
        return out


def select(history, drift_max=DRIFT_MAX):
    """The validation with the best (lowest) panel metric among those with drift <= drift_max (earliest on ties)."""
    ok = [h for h in history if h["drift"] is not None and h["drift"] <= drift_max and math.isfinite(h["metric"])]
    if not ok:
        return None
    return min(ok, key=lambda h: (h["metric"], h["row"]))


def stop_after_validation(history, drift_max=DRIFT_MAX, patience=PATIENCE):
    """(stop reason or None, best metric, validations since the best) after the last entry of history."""
    last = history[-1]
    if last["drift"] is not None and last["drift"] > drift_max:
        return "drift", None, None
    best, since = None, 0
    for h in history:
        if best is None or h["metric"] < best:
            best, since = h["metric"], 0
        else:
            since += 1
    if since >= patience:
        return "patience", best, since
    return None, best, since


# ---------------------------------------------------------------- files

def write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def write_lines(path, rows):
    with open(path + ".tmp", "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(path + ".tmp", path)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ckpt_name(row):
    return "ckpt_row%05d.pt" % row


def rng_state():
    import torch
    out = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def set_rng_state(s):
    import torch
    torch.set_rng_state(s["torch"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


# ---------------------------------------------------------------- the loop

class Trainer:
    """The loop of SPEC_EXP2 §4 over a backend (TarsierBackend on the GPU; small stand-ins in the tests):
       backend.layers                     the module holding the LoRA modules (lora.* functions)
       backend.train_row(sample, accum)   forward(s), loss, backward of loss / accum (skipped if non-finite);
                                          returns {terms..., "finite", "cand_logp", "label", ...}
       backend.panel(panel_rows)          [{type, dataset, view, weight, label, cand_logp}]
       backend.make_captions(videos)      [token id lists] (LoRA off)
       backend.caption_nll(videos, caps)  mean per-token NLL under the current model
    """

    def __init__(self, backend, sampler, panel, captions_videos, run, rows=R_TOTAL, accum=ACCUM, val_every=VAL_EVERY,
                 runs_dir=RUNS_DIR, ckpt_dir=CKPT_DIR, seed=SEED, log=None, stop_after_rows=None, lr=LR,
                 drift_max=DRIFT_MAX, patience=PATIENCE):
        import lora
        self.lora = lora
        self.backend, self.sampler, self.panel, self.caption_videos = backend, sampler, panel, captions_videos
        self.rows, self.accum, self.seed = rows, accum, seed
        self.lr, self.drift_max, self.patience = lr, drift_max, patience
        self.total_steps = n_steps(rows, accum)
        self.val_rows = set(validation_rows(rows, val_every))
        self.run_dir = os.path.join(runs_dir, run)
        self.ckpt_dir = os.path.join(ckpt_dir, run)
        self.log = log or (lambda m: print("%s %s" % (time.strftime("%H:%M:%S"), m), file=sys.stderr, flush=True))
        self.stop_after_rows = stop_after_rows          # tests: simulate a kill after that many new rows
        self.params = lora.lora_parameters(backend.layers)
        import torch
        self.torch = torch
        self.opt = torch.optim.AdamW(self.params, lr=lr_at(0, self.total_steps, self.lr), betas=BETAS, eps=ADAM_EPS,
                                     weight_decay=WEIGHT_DECAY)
        self.row = 0
        self.opt_step = 0
        self.history = []
        self.captions = None
        self.step_acc = self._new_step_acc()
        self.interval = Interval()

    # -------- paths
    def path(self, name):
        return os.path.join(self.run_dir, name)

    def _new_step_acc(self):
        return {"rows": 0, "sums": dict.fromkeys(TERMS, 0.0), "types": dict.fromkeys(TYPES, 0)}

    # -------- checkpoint
    def save_checkpoint(self, stop):
        names = [n for n, _ in self.lora.named_lora_parameters(self.backend.layers)]
        grads = None
        if any(p.grad is not None for p in self.params):
            grads = {n: (None if p.grad is None else p.grad.detach().cpu().clone())
                     for n, p in zip(names, self.params)}
        ck = {"format": CKPT_FORMAT, "row": self.row, "opt_step": self.opt_step, "stop": stop,
              "lora": self.lora.payload(self.backend.layers), "grads": grads, "optimizer": self.opt.state_dict(),
              "rng": rng_state(), "history": self.history, "step_acc": self.step_acc,
              "config": self.config()}
        path = os.path.join(self.ckpt_dir, ckpt_name(self.row))
        self.torch.save(ck, path + ".tmp")
        os.replace(path + ".tmp", path)
        write_json(os.path.join(self.ckpt_dir, "last.json"), {"row": self.row, "checkpoint": ckpt_name(self.row),
                                                              "stop": stop})
        return path

    def config(self):
        return {"rows": self.rows, "accum": self.accum, "steps": self.total_steps, "lr": self.lr, "betas": list(BETAS),
                "eps": ADAM_EPS, "weight_decay": WEIGHT_DECAY, "warmup": WARMUP, "lr_floor": LR_FLOOR, "clip": CLIP,
                "beta": BETA, "seed": self.seed, "val_rows": sorted(self.val_rows), "drift_max": self.drift_max,
                "patience": self.patience}

    def load_checkpoint(self):
        """Restore the last checkpoint if there is one; returns its stop field (or 'none' if no checkpoint)."""
        last = os.path.join(self.ckpt_dir, "last.json")
        if not os.path.exists(last):
            return "none"
        with open(last) as f:
            ptr = json.load(f)
        ck = self.torch.load(os.path.join(self.ckpt_dir, ptr["checkpoint"]), map_location="cpu")
        if ck.get("format") != CKPT_FORMAT:
            raise RuntimeError("unknown checkpoint format %r" % ck.get("format"))
        if ck["config"] != self.config():
            raise RuntimeError("refusing to resume: the checkpoint's configuration differs (%s)" % ptr["checkpoint"])
        self.lora.load(ck["lora"], self.backend.layers)
        self.opt.load_state_dict(ck["optimizer"])
        names = [n for n, _ in self.lora.named_lora_parameters(self.backend.layers)]
        for n, p in zip(names, self.params):
            g = None if ck["grads"] is None else ck["grads"][n]
            p.grad = None if g is None else g.to(p.device, p.dtype).clone()
        set_rng_state(ck["rng"])
        self.row, self.opt_step, self.history = ck["row"], ck["opt_step"], ck["history"]
        self.step_acc = ck["step_acc"]
        self.log("resumed from %s (row %d, step %d, %d validations)" % (ptr["checkpoint"], self.row, self.opt_step,
                                                                         len(self.history)))
        return ck["stop"]

    # -------- logs
    def rebuild_logs(self):
        """validations.jsonl from the checkpoint's history; steps.jsonl cut at the checkpoint's step."""
        write_lines(self.path("validations.jsonl"), self.history)
        steps = self.path("steps.jsonl")
        if os.path.exists(steps):
            keep = [r for r in read_jsonl_tolerant(steps) if r["opt_step"] < self.opt_step]
            write_lines(steps, keep)

    def append(self, name, rec):
        with open(self.path(name), "a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())

    # -------- captions
    def ensure_captions(self):
        path = self.path("captions.json")
        vids = [v["video_id"] for v in self.caption_videos]
        if os.path.exists(path):
            with open(path) as f:
                stored = json.load(f)
            if [c["video_id"] for c in stored["captions"]] != vids:
                raise RuntimeError("%s holds other caption videos" % path)
            self.captions = [c["tokens"] for c in stored["captions"]]
            return
        t0 = time.time()
        caps = self.backend.make_captions(self.caption_videos)
        write_json(path, {"rule": "greedy, LoRA off, full_d, prompt %r, at most 128 new tokens; the end-of-turn token "
                                  "is kept when generated" % "Describe the video in detail.",
                          "seconds": round(time.time() - t0, 1),
                          "captions": [{"video_id": v, "tokens": c} for v, c in zip(vids, caps)]})
        self.captions = caps

    # -------- validation
    def validate(self):
        t0 = time.time()
        results = self.backend.panel(self.panel)
        summ = panel_summary(results)
        nll = float(self.backend.caption_nll(self.caption_videos, self.captions))
        nll0 = self.history[0]["caption_nll"] if self.history else nll
        rec = {"row": self.row, "opt_step": self.opt_step, "lr_next": lr_at(min(self.opt_step, self.total_steps - 1),
                                                                            self.total_steps, self.lr),
               "metric": summ["metric"], "caption_nll": nll, "drift": nll - nll0,
               "per_type": summ["per_type"], "per_type_view": summ["per_type_view"],
               "train_interval": self.interval.summary(summ), "panel_rows": len(results),
               "seconds": round(time.time() - t0, 1), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "checkpoint": ckpt_name(self.row)}
        self.history.append(rec)
        stop, best, since = stop_after_validation(self.history, self.drift_max, self.patience)
        rec.update(best_metric=best, validations_since_best=since)
        self.interval = Interval()
        self.save_checkpoint(stop)
        self.append("validations.jsonl", rec)
        self.log("validation at row %d: metric %.5f drift %+.4f (%s)%s" % (
            self.row, rec["metric"], rec["drift"], ", ".join("%s %.4f" % (t, summ["per_type"][t]["weighted_log_loss"])
                                                          for t in TYPES), " -> STOP %s" % stop if stop else ""))
        return stop

    # -------- one optimizer step
    def optimizer_step(self):
        torch = self.torch
        norm = float(torch.nn.utils.clip_grad_norm_(self.params, CLIP))
        if not math.isfinite(norm):
            return norm
        lr = lr_at(self.opt_step, self.total_steps, self.lr)
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        acc = self.step_acc
        self.append("steps.jsonl", {"opt_step": self.opt_step, "row": self.row, "lr": lr, "grad_norm": norm,
                                    "rows": acc["rows"], "types": acc["types"],
                                    "mean": {k: acc["sums"][k] / acc["rows"] for k in TERMS},
                                    "time": round(time.time(), 1)})
        self.opt_step += 1
        self.step_acc = self._new_step_acc()
        return norm

    # -------- one training row
    def train_one(self, s):
        """One training row (torch seeded from the row), its bookkeeping, and the optimizer step when the row closes
        an accumulation window. Returns (backend output, stop reason or None, detail)."""
        self.torch.manual_seed(row_seed(self.row, self.seed))
        out = self.backend.train_row(s, self.accum)
        if not out["finite"]:
            return out, "non_finite_loss", "row %d (%s, %s, view %s): %s" % (
                self.row, s["type"], s["item_id"], s["view"], {k: out.get(k) for k in TERMS})
        self.interval.add(s["type"], s["view"], out, log_loss(out["cand_logp"], s["item"]["label"]))
        acc = self.step_acc
        acc["rows"] += 1
        acc["types"][s["type"]] += 1
        for k in TERMS:
            acc["sums"][k] += out[k]
        self.row += 1
        if self.row % self.accum == 0:
            norm = self.optimizer_step()
            out["grad_norm"] = norm
            if not math.isfinite(norm):
                return out, "non_finite_loss", "gradient norm %r at optimizer step %d" % (norm, self.opt_step)
        return out, None, None

    # -------- the run
    def finish(self, stop, detail=None):
        sel = select(self.history, self.drift_max)
        done = {"stop_reason": stop, "detail": detail, "rows_trained": self.row, "optimizer_steps": self.opt_step,
                "selected": None if sel is None else {"row": sel["row"], "checkpoint": os.path.join(
                    self.ckpt_dir, sel["checkpoint"]), "metric": sel["metric"], "drift": sel["drift"]},
                "rule": "best panel metric among validations with drift <= %.2f (earliest on ties)" % self.drift_max,
                "history": [{k: h[k] for k in ("row", "opt_step", "metric", "caption_nll", "drift", "checkpoint")}
                            for h in self.history],
                "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        write_json(self.path("train_done.json"), done)
        self.log("training stopped: %s%s; selected %s" % (stop, " (%s)" % detail if detail else "",
                                                          done["selected"]))
        return done

    def run(self):
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(self.ckpt_dir, exist_ok=True)
        if os.path.exists(self.path("train_done.json")):
            self.log("%s exists: nothing to do" % self.path("train_done.json"))
            with open(self.path("train_done.json")) as f:
                return json.load(f)
        stop = self.load_checkpoint()
        if stop != "none":
            self.rebuild_logs()
            if stop is not None:
                return self.finish(stop)
            if self.row >= self.rows:
                return self.finish("completed")
        self.ensure_captions()
        if stop == "none":                                # fresh start: the row-0 validation
            self.lora.set_dropout(self.backend.layers, False)
            stop = self.validate()
            if stop:
                return self.finish(stop)
        new_rows = 0
        while self.row < self.rows:
            out, stop, detail = self.train_one(self.sampler.sample(self.row))
            if stop:
                return self.finish(stop, detail)
            new_rows += 1
            if self.row in self.val_rows:
                stop = self.validate()
                if stop:
                    return self.finish(stop)
            if self.stop_after_rows is not None and new_rows >= self.stop_after_rows:
                raise KilledForTest("stopped after %d new rows (row %d)" % (new_rows, self.row))
        return self.finish("completed")


class KilledForTest(RuntimeError):
    pass


def read_jsonl_tolerant(path):
    """JSONL lines, ignoring a torn last line (a kill mid-write)."""
    out = []
    with open(path) as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except ValueError:
                break
    return out


# ---------------------------------------------------------------- the Tarsier backend (GPU)

class TarsierBackend:
    """Rows on Tarsier2-7B with the adapter (model_exp2.Exp2Model)."""

    def __init__(self, em):
        import lora
        import model_exp2
        from vlm2vcdm import frames as m2frames
        self.em, self.lora, self.me, self.m2frames = em, lora, model_exp2, m2frames
        self.torch = em.torch
        self.layers = em.layers
        self._cache = (None, None)
        self.timing = collections.defaultdict(list)

    def frames(self, path):
        if self._cache[0] != path:
            self._cache = (path, self.m2frames.load_frames(path)[0])
        return self._cache[1]

    def train_row(self, s, accum):
        torch, lora, me = self.torch, self.lora, self.me
        t0 = time.perf_counter()
        it = s["item"]
        arr = self.frames(it["frames_path"]) if s["positions"] else None
        r = self.em.row(it, arr, s["positions"])
        model = self.em.model
        lora.set_dropout(self.layers, False)
        with torch.no_grad(), lora.disabled(self.layers):
            ref_ans, ref_txt = me.forward_positions(model, r["inputs"], r["text_pos"])
        lora.set_dropout(self.layers, True)
        try:
            ans, txt = me.forward_positions(model, r["inputs"], r["text_pos"])
            terms = row_loss(ans, txt, ref_ans, ref_txt, r["cand_ids"], it["label"], it["type"])
            finite = bool(torch.isfinite(terms["total"]))
            if finite:
                (terms["total"] / accum).backward()
        finally:
            lora.set_dropout(self.layers, False)
        out = {k: float(terms[k]) for k in TERMS}
        out.update(finite=finite, cand_logp=[float(x) for x in terms["cand_logp"].cpu()], seq_len=r["seq_len"],
                   n_vis=r["n_vis"], n_text=len(r["text_pos"]))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        out["seconds"] = time.perf_counter() - t0
        self.timing["train_" + s["type"]].append(out["seconds"])
        return out

    def panel(self, rows):
        out = []
        for line, view, pos, w in rows:
            t0 = time.perf_counter()
            it = line["item"]
            arr = self.frames(it["frames_path"]) if pos else None
            r = self.em.row(it, arr, pos)
            ro = self.em.readout(r, it["type"])
            out.append({"item_id": it["item_id"], "type": it["type"], "dataset": it["dataset"], "view": view,
                        "weight": w, "label": it["label"], "cand_logp": ro["cand_logp"], "kept_mass": ro["kept_mass"]})
            self.timing["panel_" + it["type"]].append(time.perf_counter() - t0)
        return out

    def make_captions(self, videos):
        caps = []
        for v in videos:
            t0 = time.perf_counter()
            caps.append(self.em.generate_caption(self.frames(v["frames_path"])))
            self.timing["caption_generate"].append(time.perf_counter() - t0)
        return caps

    def caption_nll(self, videos, captions):
        tot, n = 0.0, 0
        for v, c in zip(videos, captions):
            t0 = time.perf_counter()
            nll = self.em.caption_nll(self.frames(v["frames_path"]), c)
            tot += float(nll.double().sum())
            n += int(nll.numel())
            self.timing["caption_nll"].append(time.perf_counter() - t0)
        return tot / n


# ---------------------------------------------------------------- command line

def load_inputs():
    pools = train_pools(read_jsonl(ROLE_TRAIN))
    panel = panel_rows(read_jsonl(ROLE_PANEL))
    with open(ROLE_CAPTION) as f:
        videos = json.load(f)["videos"]
    return pools, panel, videos


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run name: runs/<run>/ and checkpoints/<run>/")
    args = ap.parse_args(argv)
    if not args.run.replace("_", "").replace("-", "").replace(".", "").isalnum():
        ap.error("--run must be [A-Za-z0-9_.-]+")
    pools, panel, videos = load_inputs()
    run_dir = os.path.join(RUNS_DIR, args.run)
    os.makedirs(run_dir, exist_ok=True)
    if os.path.exists(os.path.join(run_dir, "train_done.json")):
        print("%s/train_done.json exists: nothing to do" % run_dir, flush=True)
        return 0
    import model_exp2
    em, load_s = model_exp2.load()
    backend = TarsierBackend(em)
    info = em.scorer.run_info()
    launches = []
    if os.path.exists(os.path.join(run_dir, "runinfo.json")):
        with open(os.path.join(run_dir, "runinfo.json")) as f:
            launches = json.load(f).get("launches", [])
    launches.append({"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": info["host"], "gpu": info["gpu"],
                     "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "load_s": round(load_s, 1)})
    info.update(spec_sha256=file_sha256(SPEC_PATH), expectations_sha256=file_sha256(EXPECTATIONS)
                if os.path.exists(EXPECTATIONS) else None, role_train_sha256=file_sha256(ROLE_TRAIN),
                role_panel_sha256=file_sha256(ROLE_PANEL), role_caption_sha256=file_sha256(ROLE_CAPTION),
                pools={k: len(v) for k, v in pools.items()}, panel_rows=len(panel), launches=launches)
    write_json(os.path.join(run_dir, "runinfo.json"), info)
    trainer = Trainer(backend, Sampler(pools), panel, videos, args.run, rows=R_TOTAL, val_every=VAL_EVERY,
                      runs_dir=RUNS_DIR, ckpt_dir=CKPT_DIR)
    done = trainer.run()
    launches[-1].update(finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), stop_reason=done["stop_reason"],
                        timing={k: [len(v), round(float(np.mean(v)), 4)] for k, v in backend.timing.items()})
    info["launches"] = launches
    write_json(os.path.join(run_dir, "runinfo.json"), info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
