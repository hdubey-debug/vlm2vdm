"""Hand-written LoRA for the language model of Tarsier2-7B (SPEC_EXP2 §3); no peft.

  y = base(x) + cast_to(base dtype)( scale * B (A dropout(x)) )      computed in float32, scale = alpha / r

- Targets: the nn.Linear children named q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj under the root
  given to wrap() (Experiment 2 passes the 28 decoder layers of the language model, nothing else). Each is replaced by
  a LoRALinear holding the original module as .base; unwrap() puts the originals back.
- Rank 16, alpha 32 (scale 2), dropout 0.05 on the LoRA input path only. The dropout has its own switch
  (set_dropout): the base model stays in eval mode throughout, so nn.Module.train()/eval() never touches it.
- A: torch.nn.init.kaiming_uniform_(a=sqrt(5)), drawn on the CPU from a forked RNG seeded with `seed` in a fixed module
  order (the same A on any device, and the global RNG is left as it was); B: zeros. A and B are float32 parameters;
  the branch runs in float32 and is cast to the base output dtype before it is added. At initialisation the branch is
  exactly zero, so the wrapped model's outputs equal the base model's bit for bit.
- An enable flag (set_enabled / disabled()) skips every branch: the reference model of SPEC_EXP2 §4.
- freeze_base() sets requires_grad False on every parameter that is not a LoRA A or B.
- enable_checkpointing(layers): gradient checkpointing of each decoder layer (torch.utils.checkpoint, use_reentrant
  False, RNG state preserved, so the recomputed dropout masks are the original ones). It wraps the layer's forward on
  the instance and is active only while autograd is recording; no_grad passes run the layer directly. (The decoder's
  own checkpointing branch needs module.training, which the frozen base model never has.)
- save()/load(): the LoRA tensors only, with r, alpha, dropout, targets and the module names; load refuses any
  mismatch of names, shapes or hyper-parameters.
"""
import math
import os
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
RANK = 16
ALPHA = 32
DROPOUT = 0.05
FORMAT = "vcdm_lora/lora_state_v1"


class LoRALinear(nn.Module):
    """base(x) + scale * B A dropout(x), the branch in float32 (see the module docstring)."""

    def __init__(self, base, r=RANK, alpha=ALPHA, dropout=DROPOUT, a_init=None):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("LoRA wraps nn.Linear modules, got %s" % type(base).__name__)
        self.base = base
        self.r, self.alpha, self.scale, self.dropout_p = int(r), alpha, float(alpha) / float(r), float(dropout)
        dev = base.weight.device
        if a_init is None:
            a_init = torch.empty(self.r, base.in_features, dtype=torch.float32)
            nn.init.kaiming_uniform_(a_init, a=math.sqrt(5))
        if tuple(a_init.shape) != (self.r, base.in_features) or a_init.dtype != torch.float32:
            raise ValueError("A must be float32 %s, got %s %s" % ((self.r, base.in_features), a_init.dtype,
                                                                   tuple(a_init.shape)))
        self.lora_A = nn.Parameter(a_init.to(dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.r, dtype=torch.float32, device=dev))
        self.enabled = True
        self.dropout_active = False
        self.train(base.training)            # mirror the (frozen, eval-mode) base; the dropout has its own switch

    @property
    def weight(self):
        """The base weight (model code reads e.g. q_proj.weight.dtype); not a parameter of this module."""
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

    def extra_repr(self):
        return "r=%d, alpha=%s, scale=%s, dropout=%s, enabled=%s" % (self.r, self.alpha, self.scale, self.dropout_p,
                                                                   self.enabled)


# ---------------------------------------------------------------- wrap / unwrap

def _targets_of(root, targets):
    """[(name, parent, attribute)] of the nn.Linear children named in targets, in module registration order."""
    found = []
    for name, module in root.named_modules():
        if isinstance(module, LoRALinear):
            raise RuntimeError("%s is already wrapped" % (name or "<root>"))
        for child_name, child in module.named_children():
            if child_name in targets and isinstance(child, nn.Linear):
                found.append(("%s.%s" % (name, child_name) if name else child_name, module, child_name))
    return found


def wrap(root, r=RANK, alpha=ALPHA, dropout=DROPOUT, targets=TARGETS, seed=0):
    """Replace every target nn.Linear under root by a LoRALinear; returns {name: LoRALinear} in wrap order."""
    found = _targets_of(root, targets)
    if not found:
        raise RuntimeError("no target module %s under the root" % (targets,))
    out = {}
    with torch.random.fork_rng(devices=[]):            # CPU generator only; restored afterwards
        torch.manual_seed(int(seed))
        for name, parent, attr in found:
            base = getattr(parent, attr)
            a = torch.empty(int(r), base.in_features, dtype=torch.float32)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            m = LoRALinear(base, r=r, alpha=alpha, dropout=dropout, a_init=a)
            setattr(parent, attr, m)
            out[name] = m
    return out


def unwrap(root):
    """Put every original module back; returns the number of modules unwrapped."""
    n = 0
    for name, module in list(root.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.base)
                n += 1
    return n


def lora_modules(root):
    return [(name, m) for name, m in root.named_modules() if isinstance(m, LoRALinear)]


def lora_parameters(root):
    return [p for _, m in lora_modules(root) for p in (m.lora_A, m.lora_B)]


def named_lora_parameters(root):
    return [(name + "." + k, getattr(m, k)) for name, m in lora_modules(root) for k in ("lora_A", "lora_B")]


def freeze_base(model):
    """requires_grad False on every parameter that is not a LoRA A or B (and True on those)."""
    lora_ids = {id(p) for p in lora_parameters(model)}
    for p in model.parameters():
        p.requires_grad_(id(p) in lora_ids)


def set_enabled(root, flag):
    for _, m in lora_modules(root):
        m.enabled = bool(flag)


@contextmanager
def disabled(root):
    """The reference model: every LoRA branch off inside the block, restored after."""
    mods = lora_modules(root)
    old = [m.enabled for _, m in mods]
    try:
        for _, m in mods:
            m.enabled = False
        yield
    finally:
        for (_, m), e in zip(mods, old):
            m.enabled = e


def set_dropout(root, flag):
    """Switch the LoRA input dropout on (training rows) or off (reference, validation, evaluation)."""
    for _, m in lora_modules(root):
        m.dropout_active = bool(flag)


# ---------------------------------------------------------------- gradient checkpointing

def enable_checkpointing(layers):
    """Checkpoint every layer's forward (use_reentrant False) while autograd records; idempotent."""
    for layer in layers:
        if "_ckpt_forward" in layer.__dict__:
            continue
        orig = layer.forward                                     # the bound class method

        def fwd(*args, _orig=orig, **kwargs):
            if torch.is_grad_enabled():
                return torch.utils.checkpoint.checkpoint(_orig, *args, use_reentrant=False, **kwargs)
            return _orig(*args, **kwargs)

        layer.__dict__["_ckpt_forward"] = orig
        layer.forward = fwd


def disable_checkpointing(layers):
    for layer in layers:
        if "_ckpt_forward" in layer.__dict__:
            del layer.__dict__["_ckpt_forward"]
            del layer.__dict__["forward"]


def checkpointing_enabled(layers):
    return all("_ckpt_forward" in layer.__dict__ for layer in layers)


# ---------------------------------------------------------------- save / load

def state(root):
    """{"<module>.lora_A": float32 CPU tensor, "<module>.lora_B": ...} of every LoRA module."""
    return {n: p.detach().to("cpu").clone() for n, p in named_lora_parameters(root)}


def describe(root):
    mods = lora_modules(root)
    if not mods:
        raise RuntimeError("the model has no LoRA modules")
    m0 = mods[0][1]
    return {"format": FORMAT, "r": m0.r, "alpha": m0.alpha, "dropout": m0.dropout_p,
            "targets": sorted({n.rsplit(".", 1)[-1] for n, _ in mods}), "names": [n for n, _ in mods]}


def payload(root, meta=None):
    out = describe(root)
    out.update(state=state(root), meta=meta or {})
    return out


def save(path, root, meta=None):
    """Write the LoRA tensors (and meta) atomically."""
    tmp = path + ".tmp"
    torch.save(payload(root, meta), tmp)
    os.replace(tmp, path)


def load(src, root):
    """Copy saved LoRA tensors into root's LoRA modules (src: a path or a payload dict); refuses any mismatch."""
    p = torch.load(src, map_location="cpu") if isinstance(src, str) else src
    have = describe(root)
    for k in ("format", "r", "alpha", "dropout", "targets", "names"):
        if p.get(k) != have[k]:
            raise ValueError("LoRA state %s differs: saved %r, model %r" % (k, p.get(k), have[k]))
    params = dict(named_lora_parameters(root))
    if set(p["state"]) != set(params):
        raise ValueError("LoRA state names differ from the model's")
    with torch.no_grad():
        for n, t in p["state"].items():
            if tuple(t.shape) != tuple(params[n].shape) or t.dtype != params[n].dtype:
                raise ValueError("%s: saved %s %s, model %s %s" % (n, t.dtype, tuple(t.shape), params[n].dtype,
                                                                  tuple(params[n].shape)))
            params[n].copy_(t.to(params[n].device))
    return p.get("meta", {})
