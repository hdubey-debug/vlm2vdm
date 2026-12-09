"""Model side of Experiment 2 (SPEC_EXP2 §2-§4): Tarsier2-7B loaded exactly as vcdm_typed loads it, the hand-written
LoRA on its language model, and the forward the trainer uses.

Loading: readout_typed.TypedReadout (built on vlm2vcdm.readout.TarsierReadout; both imported read-only), then
lora.freeze_base (every base parameter requires_grad False), lora.wrap on the 28 decoder layers (7 x 28 = 196 modules;
A from SEED, B = 0), and lora.enable_checkpointing on those layers. The base model stays in eval mode.

The trainer's forward (one row):
  1. ids = readout_typed.typed_text_ids(...) for the item's prompt (Score: the "Answer: " prefill, SPEC_ERRATA E9), with
     the same token checks as TypedReadout.forward_typed; vision inputs from TarsierReadout.vision (no frames: the
     processor's placeholder image, exactly as Experiment 1).
  2. build_inputs: input embeddings, multimodal position ids and the attention mask, computed exactly as
     TarsierForConditionalGeneration.forward computes them (use_rmpad False), once, under no_grad: the vision tower
     and the projector run without gradient and their features are SHARED by the reference pass and the LoRA pass.
  3. the language model's decoder (language_model.model) on those embeddings: final normalised hidden states.
  4. logits as lm_head computes them (F.linear with its weight; lm_head has no bias), without calling the module (so
     TarsierReadout's pre-hook, which keeps only the last position, does not apply): the answer position (the last
     input position) as a [1, 1, hidden] product, exactly the product TarsierReadout's pre-hook gives Experiment 1;
     the KL text positions selected from the full-sequence product, i.e. the standard forward's own logits there. (A
     [k, hidden] product over the text positions alone is NOT bitwise equal to the full-sequence product: matrix
     products of different shapes round differently, by one bf16 step on CPU; so it is not used.)
     tests/test_model_exp2.py shows both equal, bit for bit, the standard forward's logits at those positions.
KL text positions (SPEC_EXP2 §4): every position after the last image token, or with no frames after the end of the
system turn (its <|im_end|> token, the first in the ids), up to, not including, the answer position.
Readout (validation, gate): readout_typed.candidate_readout on the float32 answer logits, float64, as Experiment 1.
"""
import os
import sys
import time

sys.dont_write_bytecode = True          # never write bytecode into ../vcdm_typed, ../vlm2vcdm or the Tarsier code
PKG_DIR = os.path.dirname(os.path.abspath(__file__))
SEMESTER_DIR = os.path.dirname(PKG_DIR)
TYPED_DIR = os.path.join(SEMESTER_DIR, "vcdm_typed")
if TYPED_DIR not in sys.path:
    sys.path.append(TYPED_DIR)
import readout_typed  # noqa: E402  (vcdm_typed, read-only; puts the semester folder on sys.path for vlm2vcdm)
import lora  # noqa: E402

SEED = 20261130
N_LAYERS = 28
IM_END = "<|im_end|>"
CAPTION_PROMPT = "Describe the video in detail."
CAPTION_MAX_NEW_TOKENS = 128


# ---------------------------------------------------------------- positions

def text_positions(ids, image_token_id, im_end_id):
    """KL text positions of SPEC_EXP2 §4 for the input ids (a list): after the last image token (no image token: after
    the first <|im_end|>, the end of the system turn) up to, not including, the last position (the answer)."""
    ids = [int(t) for t in ids]
    img = [i for i, t in enumerate(ids) if t == image_token_id]
    if img:
        start = img[-1] + 1
    else:
        if im_end_id not in ids:
            raise ValueError("no image token and no end of the system turn in the ids")
        start = ids.index(im_end_id) + 1
    pos = list(range(start, len(ids) - 1))
    if not pos:
        raise ValueError("no text position between the marker (%d) and the answer (%d)" % (start - 1, len(ids) - 1))
    return pos


# ---------------------------------------------------------------- the forward (any TarsierForConditionalGeneration)

def build_inputs(model, input_ids, vis):
    """{inputs_embeds, position_ids, attention_mask} exactly as TarsierForConditionalGeneration.forward builds them for
    (input_ids [1, n], vis: pixel_values, image_grid_thw), with no gradient (frozen embeddings, vision tower, projector).
    """
    import torch
    lm = model.language_model
    if "Qwen2VLForCausalLM" not in lm.__class__.__name__:
        raise RuntimeError("expected Tarsier2's Qwen2VL language model, got %s" % lm.__class__.__name__)
    with torch.no_grad():
        attention_mask = torch.ones_like(input_ids)
        position_ids = lm.get_rope_index(input_ids, vis["image_grid_thw"], attention_mask)
        inputs_embeds = model.get_input_embeddings()(input_ids)
        pixel_values = vis["pixel_values"].type(model.vision_tower.get_dtype())
        image_features = model.vision_tower(pixel_values, vis["image_grid_thw"])
        special = (input_ids == model.config.image_token_index).to(inputs_embeds.device)
        if special.sum() > 0:
            image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(special.unsqueeze(-1).expand_as(inputs_embeds), image_features)
        else:
            inputs_embeds = image_features.sum(dim=(0, 1)) * 0. + inputs_embeds
    return {"inputs_embeds": inputs_embeds, "position_ids": position_ids, "attention_mask": attention_mask}


def decoder_out(model, inputs, output_hidden_states=False):
    """The language model's decoder on prepared inputs (BaseModelOutputWithPast; last_hidden_state is normalised)."""
    return model.language_model.model(inputs_embeds=inputs["inputs_embeds"], attention_mask=inputs["attention_mask"],
                                      position_ids=inputs["position_ids"], use_cache=False,
                                      output_hidden_states=output_hidden_states, return_dict=True)


def lm_logits(model, hidden):
    """lm_head's computation on hidden states [..., d] without calling the module (its hooks do not apply)."""
    import torch.nn.functional as F
    head = model.language_model.lm_head
    return F.linear(hidden, head.weight, head.bias)


def forward_positions(model, inputs, text_pos=None):
    """(answer logits [V], text logits [k, V] or None) of one pass, in the model dtype: the answer from the [1, 1, d]
    product (Experiment 1's), the text positions selected from the full-sequence product (the standard forward's).
    LoRA on/off and grad mode are the caller's (lora.disabled, torch.no_grad)."""
    h = decoder_out(model, inputs).last_hidden_state
    ans = lm_logits(model, h[:, -1:, :])[0, 0]
    txt = lm_logits(model, h)[0, list(text_pos)] if text_pos else None
    return ans, txt


def token_nll(model, inputs, start, targets):
    """Teacher-forced NLL (float32, per token) of `targets`, the ids at positions start..start+len-1 of the inputs:
    position p predicts the token at p + 1 (logits selected from the full-sequence product)."""
    import torch
    h = decoder_out(model, inputs).last_hidden_state
    pos = list(range(start - 1, start - 1 + len(targets)))
    logp = torch.log_softmax(lm_logits(model, h)[0, pos].float(), dim=-1)
    tgt = torch.as_tensor(targets, dtype=torch.long, device=logp.device)
    return -logp.gather(1, tgt.unsqueeze(1)).squeeze(1)


# ---------------------------------------------------------------- Tarsier2-7B with the adapter

class Exp2Model:
    """Tarsier2-7B (a TypedReadout, or any object with its attributes) plus the LoRA of SPEC_EXP2 §3."""

    def __init__(self, scorer=None, wrap=True, seed=SEED, n_layers=N_LAYERS):
        if scorer is None:
            scorer = readout_typed.TypedReadout()
        self.scorer = scorer
        self.torch = scorer.torch
        self.model = scorer.model
        self.layers = self.model.language_model.model.layers
        self.n_layers = n_layers
        if len(self.layers) != n_layers:
            raise RuntimeError("the language model has %d decoder layers, expected %d" % (len(self.layers), n_layers))
        self.image_token_id = int(self.model.config.image_token_index)
        self.im_end_id = int(scorer.tok.convert_tokens_to_ids(IM_END))
        self.seed = seed
        lora.freeze_base(self.model)
        self.wrapped = False
        if wrap:
            self.wrap()

    def wrap(self):
        mods = lora.wrap(self.layers, seed=self.seed)
        if len(mods) != len(lora.TARGETS) * self.n_layers:
            raise RuntimeError("wrapped %d modules, expected %d" % (len(mods), len(lora.TARGETS) * self.n_layers))
        lora.freeze_base(self.model)
        lora.enable_checkpointing(self.layers)
        self.wrapped = True
        return mods

    def parameters(self):
        return lora.lora_parameters(self.layers)

    # -------- inputs of one row
    def text_ids(self, prompt, n_vis, prefill=None):
        """Input ids [1, n] (CPU) with forward_typed's checks: the generation prefix (and the prefill) at the end, and
        exactly n_vis image tokens."""
        ids = readout_typed.typed_text_ids(self.scorer, prompt, n_vis, prefill)
        want = list(self.scorer.tail_ids)
        if prefill is not None:
            want += [int(i) for i in self.scorer.tok.encode(prefill, add_special_tokens=False)]
        if ids[0, -len(want):].tolist() != want or int((ids == self.image_token_id).sum()) != n_vis:
            raise RuntimeError("unexpected token ids for prompt %r" % prompt[:80])
        return ids

    def vision(self, frames, positions):
        """Vision inputs of a view: TarsierReadout.vision of the frames at `positions` (none: the placeholder)."""
        if not positions:
            return self.scorer.placeholder
        return self.scorer.vision(frames[list(positions)])

    def row(self, item, frames, positions, vis=None):
        """Everything a pass over (item, view) needs: ids, vision inputs, prepared inputs, text positions, the
        candidate token id groups."""
        if vis is None:
            vis = self.vision(frames, positions)
        prompt, _ = readout_typed.build_prompt(item)
        ids = self.text_ids(prompt, vis["n_vis"], readout_typed.assistant_prefill(item))
        dev_ids = ids.to(self.scorer.dev)
        return {"ids": dev_ids, "vis": vis, "inputs": build_inputs(self.model, dev_ids, vis),
                "text_pos": text_positions(ids[0].tolist(), self.image_token_id, self.im_end_id),
                "cand_ids": self.scorer.candidate_ids(item["type"], item["candidates"]),
                "n_vis": int(vis["n_vis"]), "seq_len": int(ids.shape[1])}

    # -------- passes
    def answer_logits(self, row):
        """LoRA-on answer logits (float32 [V]) of a prepared row, no gradient, dropout off."""
        torch = self.torch
        lora.set_dropout(self.layers, False)
        with torch.no_grad():
            ans, _ = forward_positions(self.model, row["inputs"])
        return ans.float()

    def readout(self, row, item_type):
        """readout_typed.candidate_readout (float64, Experiment 1's arithmetic) of the LoRA-on answer logits."""
        logits = self.answer_logits(row).cpu().numpy()
        return readout_typed.candidate_readout(logits, row["cand_ids"], item_type == "noul")

    # -------- captions (drift monitor, SPEC_EXP2 §4)
    def caption_ids(self, n_vis):
        return self.text_ids(CAPTION_PROMPT, n_vis)

    def generate_caption(self, frames, max_new_tokens=CAPTION_MAX_NEW_TOKENS):
        """Greedy caption of the full_d view with every LoRA branch off: the generated token ids (the end-of-turn token
        included when it is generated within max_new_tokens)."""
        torch = self.torch
        vis = self.vision(frames, list(range(16)))
        ids = self.caption_ids(vis["n_vis"]).to(self.scorer.dev)
        lora.set_dropout(self.layers, False)
        with torch.no_grad(), lora.disabled(self.layers):
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                      pixel_values=vis["pixel_values"], image_grid_thw=vis["image_grid_thw"],
                                      num_images=torch.tensor([vis["num_images"]]).to(self.scorer.dev),
                                      max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        return [int(t) for t in out[0, ids.shape[1]:].tolist()]

    def caption_nll(self, frames, tokens):
        """Per-token teacher-forced NLL (float32 tensor) of a stored caption under the current model (LoRA as set)."""
        torch = self.torch
        vis = self.vision(frames, list(range(16)))
        prompt_ids = self.caption_ids(vis["n_vis"])
        full = torch.cat([prompt_ids, torch.tensor([tokens], dtype=torch.long)], dim=1).to(self.scorer.dev)
        lora.set_dropout(self.layers, False)
        with torch.no_grad():
            return token_nll(self.model, build_inputs(self.model, full, vis), int(prompt_ids.shape[1]), tokens)


def load(seed=SEED, wrap=True):
    """Tarsier2-7B as vcdm_typed loads it, with the adapter; returns (Exp2Model, load seconds)."""
    t0 = time.perf_counter()
    em = Exp2Model(readout_typed.TypedReadout(), wrap=wrap, seed=seed)
    return em, time.perf_counter() - t0
