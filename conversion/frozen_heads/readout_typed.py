"""Route 1 readout of frozen Tarsier2-7B for the three decision types (SPEC §4) and the saved states (SPEC §5).

Prompts (item text is used verbatim, never stripped or normalised):
  Noul, prompt_kind qa     vlm2vcdm.readout.qa_prompt(question, proposed)            (Milestone 2, unchanged)
  Noul, prompt_kind claim  "Claim: {claim}\\nIs the claim true for this video? Answer with Yes or No."
  Choice                   "Question: {question}\\nOptions:\\nA. {o1}\\nB. {o2}\\n...\\nAnswer with the letter of the correct option."
  Score                    "{rubric}\\nAnswer with one number."
Assistant turn (SPEC_ERRATA E9): Noul and Choice keep Milestone 2's empty assistant turn, so their input ids end with the
generation prefix '<|im_start|>assistant\\n' and are built by Milestone 2's TarsierReadout.text_ids, unchanged. A Score
assistant turn starts with SCORE_PREFILL = "Answer: " and has no end-of-turn after it, so its ids end with 'Answer', ':',
' ' and the readout sits on that space, where a digit is the natural next token ("Answer: 4" is 'Answer', ':', ' ', '4').
Without it the model began a caption ('A', 'In', 'The') on 31 % of the LSVQ rows.
Readout at the last input position (the generation prefix's last token; Score: the prefill's), from the
full-vocabulary log-softmax in float64:
  Noul      candidates [No, Yes]; mass(No) = summed probability of the single-token spellings of readout.NO_SPELLINGS,
            mass(Yes) of readout.YES_SPELLINGS (readout.single_token_ids: Milestone 2's ids in Milestone 2's order);
            s = log mass(Yes) - log mass(No), the same float64 arithmetic as readout.yes_no_readout.
  Choice    letters A..; Score: the scale labels. mass(c) = p(c) + p(" " + c) over the spellings that are one token;
            a candidate with no single-token spelling is an error. (Space-prefixed digits are two tokens in this
            tokenizer, so a Score level's mass is the probability of its plain digit.)
  cand_logp_i = log(mass_i / sum mass), computed in log space; cand_mass_i = mass_i; kept_mass = sum mass.
Saved states: hidden_states[21] and hidden_states[28] (28 = after the final RMSNorm), float16, at the answer position
[2, 3584]; Choice also at the last token of each option's text [K, 2, 3584].

Option-end token (SPEC §5 as ruled in SPEC_ERRATA E6): the last token that holds a character of the option's text and
no character after it, so never the newline that ends the line "<letter>. <option text>". A token that merges the
option's last character(s) with that newline (an option ending in '.', '?' or '!' gives one '.\\n' token, one ending
in a space gives ' \\n') is skipped and the token before it is used; that state has not seen the final punctuation or
space. An option with no such token (a lone '.', which the tokenizer makes one ' .\\n' token) raises
OptionEndNotFound. Tokens are located through the tokenizer's character offsets on the chat text, after checking that
the chat text encodes to exactly the ids sent to the model (image tokens included).

TextIds is the tokenizer-only twin of the text side (CPU, no model); TypedReadout adds the typed forward to
vlm2vcdm.readout.TarsierReadout (imported, not edited). Both need the Tarsier python (torch, transformers).
"""
import json
import os
import sys
import time
import types

import numpy as np

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(PKG_DIR)          # holds vlm2vcdm/ (Milestone 2 code, imported, never edited)
if PROJECT_DIR not in sys.path:
    sys.path.append(PROJECT_DIR)
from vlm2vcdm import readout  # noqa: E402

LETTERS = ("A", "B", "C", "D", "E")
MAX_OPTIONS = len(LETTERS)
H_LAYERS = (21, 28)                 # hidden_states entries kept (SPEC §5); 28 = after the final RMSNorm
NOUL_CANDIDATES = ["No", "Yes"]
SCORE_PREFILL = "Answer: "          # SPEC_ERRATA E9: the text a Score prompt's assistant turn starts with


class OptionEndNotFound(ValueError):
    """An option has no token inside its text before the newline that ends its line (SPEC_ERRATA E6)."""

    def __init__(self, problems):
        self.problems = problems
        super().__init__("; ".join(
            "option %s (%r) has no token that holds its text without the newline after it (its last character is "
            "in token %r): SPEC_ERRATA E6 gives it no option-end position" % (
                LETTERS[p["option"]], p["option_text"], p["next_token_text"]) for p in problems))


# ---------------------------------------------------------------- prompts (SPEC §4)

def claim_prompt(claim):
    return "Claim: %s\nIs the claim true for this video? Answer with Yes or No." % (claim,)


def score_prompt(rubric):
    return "%s\nAnswer with one number." % (rubric,)


def choice_prompt(question, options):
    """(prompt, spans): spans[i] = (begin, end) character offsets of option i's text in the prompt."""
    if not 2 <= len(options) <= MAX_OPTIONS:
        raise ValueError("a Choice item takes 2 to %d options, got %d" % (MAX_OPTIONS, len(options)))
    parts = ["Question: %s\nOptions:\n" % (question,)]
    pos, spans = len(parts[0]), []
    for letter, text in zip(LETTERS, options):
        begin = pos + len(letter) + 2                   # after "<letter>. "
        spans.append((begin, begin + len(text)))
        parts.append("%s. %s\n" % (letter, text))
        pos = begin + len(text) + 1
    parts.append("Answer with the letter of the correct option.")
    return "".join(parts), spans


def build_prompt(item):
    """(prompt, option spans or None) for an item (SPEC §1 fields)."""
    kind = item["prompt_kind"]
    if kind == "qa":
        return readout.qa_prompt(item["question"], item["proposed"]), None
    if kind == "claim":
        return claim_prompt(item["claim"]), None
    if kind == "choice":
        return choice_prompt(item["question"], item["options"])
    if kind == "score":
        return score_prompt(item["rubric"]), None
    raise ValueError("unknown prompt_kind %r" % (kind,))


def assistant_prefill(item):
    """The text an item's assistant turn starts with (SPEC_ERRATA E9): SCORE_PREFILL for prompt_kind score, None (the
    empty assistant turn of Milestone 2) for qa, claim and choice."""
    kind = item["prompt_kind"]
    if kind not in ("qa", "claim", "choice", "score"):
        raise ValueError("unknown prompt_kind %r" % (kind,))
    return SCORE_PREFILL if kind == "score" else None


def run_prompts():
    """The prompts a run records (SPEC §4 templates) with each prompt kind's assistant prefill (SPEC_ERRATA E9)."""
    return {"qa": readout.qa_prompt("{question}", "{proposed}"), "claim": claim_prompt("{claim}"),
            "choice": choice_prompt("{question}", ["{o1}", "{o2}", "..."])[0], "score": score_prompt("{rubric}"),
            "assistant_prefill": {k: assistant_prefill({"prompt_kind": k}) for k in ("qa", "claim", "choice", "score")}}


# ---------------------------------------------------------------- candidate tokens and masses (SPEC §4)

def candidate_tokens(tok, item_type, candidates):
    """[[(spelling, token id), ...] per candidate], in candidate order."""
    if item_type == "noul":
        if list(candidates) != NOUL_CANDIDATES:
            raise ValueError("Noul candidates must be %r, got %r" % (NOUL_CANDIDATES, candidates))
        groups = [readout.single_token_ids(tok, readout.NO_SPELLINGS),
                  readout.single_token_ids(tok, readout.YES_SPELLINGS)]
    else:
        groups = []
        for c in candidates:
            found = readout.single_token_ids(tok, (c, " " + c))
            if not found:
                raise ValueError("candidate %r has no single-token spelling" % (c,))
            groups.append(found)
    ids = [i for g in groups for _, i in g]
    if any(not g for g in groups) or len(ids) != len(set(ids)):
        raise ValueError("candidate token groups must be non-empty and disjoint: %r" % (groups,))
    return groups


def candidate_readout(logits, id_groups, noul):
    """cand_logp, cand_mass, kept_mass and (Noul, groups [No, Yes]) s from the next-token logits."""
    logp = readout.log_softmax(logits)
    log_mass = np.array([readout._logsumexp(logp[[int(i) for i in g]]) for g in id_groups])
    cand_logp = log_mass - readout._logsumexp(log_mass)
    if not np.all(np.isfinite(cand_logp)):
        raise FloatingPointError("non-finite candidate log-probabilities %r" % (cand_logp,))
    cand_mass = np.exp(log_mass)
    return {"cand_logp": [float(x) for x in cand_logp], "cand_mass": [float(x) for x in cand_mass],
            "kept_mass": float(cand_mass.sum()), "s": float(log_mass[1] - log_mass[0]) if noul else None}


# ---------------------------------------------------------------- option-end positions (SPEC §5)

def chat_messages(prompt, n_vis, prefill=None):
    """The messages of TarsierReadout.text_ids: user turn (video placeholder when frames are shown), empty assistant.
    With a prefill (Score, SPEC_ERRATA E9) the assistant turn holds that text as a list item: the template ends a list
    turn with no end-of-turn under strip_final_eos, but always appends one after a string content."""
    content = []
    if n_vis:
        content.append({"type": "video", "video": None, "num_vision_tokens": n_vis})
    content.append({"type": "text", "text": prompt})
    answer = [] if prefill is None else [{"type": "text", "text": prefill}]
    return [{"role": "user", "content": content}, {"role": "assistant", "content": answer}]


def chat_text(tok, chat_template, prompt, n_vis, prefill=None):
    """The chat text those messages render to (TarsierReadout.text_ids tokenizes exactly this text; typed_text_ids
    with a prefill, the same text followed by the prefill)."""
    return tok.apply_chat_template(chat_messages(prompt, n_vis, prefill), chat_template=chat_template, tokenize=False,
                                   add_generation_prompt=False, strip_final_eos=True)


def typed_text_ids(reader, prompt, n_vis, prefill=None):
    """Input ids [1, n] of one pass; reader: TypedReadout or TextIds (tok, dp, text_kwargs, torch).

    No prefill (Noul, Choice): Milestone 2's TarsierReadout.text_ids itself, unchanged. A prefill (Score, SPEC_ERRATA
    E9): the same chat-template call with the prefill in the assistant turn, so the ids end with its tokens."""
    if prefill is None:
        return readout.TarsierReadout.text_ids(reader, prompt, n_vis)
    out = reader.tok.apply_chat_template(chat_messages(prompt, n_vis, prefill),
                                         chat_template=reader.dp.processor.chat_template, tokenize=True,
                                         tokenizer_kwargs=reader.text_kwargs, return_assistant_tokens_mask=True,
                                         return_dict=True, add_generation_prompt=False, strip_final_eos=True)
    return reader.torch.tensor([out["input_ids"]], dtype=reader.torch.long)


def locate_option_ends(offsets, base, spans, text):
    """Index of each option's option-end token (SPEC_ERRATA E6): the last token that holds a character of the
    option's text and ends at or before the text's end, so it holds no character of the newline after it.

    offsets: [(start, end)] character span of each token in `text`; base: offset of the prompt in `text`; spans:
    the options' (begin, end) in the prompt. Raises OptionEndNotFound for an option with no such token."""
    out, problems = [], []
    for k, (begin, end) in enumerate(spans):
        if end <= begin:
            raise ValueError("option %d has empty text" % k)
        lo, hi = base + begin, base + end
        inside = [j for j, (s, e) in enumerate(offsets) if s < e and lo < e <= hi]
        if not inside:
            holder = [text[s:e] for s, e in offsets if s < hi <= e]
            problems.append({"option": k, "option_text": text[lo:hi], "next_token_text": holder[-1] if holder else None})
            continue
        out.append(inside[-1])
    if problems:
        raise OptionEndNotFound(problems)
    return out


def option_end_positions(tok, ids, chat, prompt, spans):
    """Option-end token positions in `ids`, the full input ids sent to the model (image tokens included).

    `chat` is the chat text the ids were tokenized from; it must encode to exactly `ids` and hold the prompt once."""
    enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
    if [int(i) for i in enc["input_ids"]] != [int(i) for i in ids]:
        raise RuntimeError("the chat text does not encode to the ids sent to the model")
    base = chat.find(prompt)
    if base < 0 or chat.find(prompt, base + 1) >= 0:
        raise RuntimeError("the prompt must occur once in the chat text")
    return locate_option_ends([tuple(o) for o in enc["offset_mapping"]], base, spans, chat)


# ---------------------------------------------------------------- tokenizer only (CPU)

class TextIds:
    """Tokenizer-only twin of TarsierReadout's text side: the model folder's tokenizer (padding_side 'left', as
    Tarsier's init_processor loads it), its chat_template.json, the processor's text kwargs, and
    TarsierReadout.text_ids itself, so the ids equal those of a GPU run (checked in test_option_end_tokenizer)."""

    TEXT_KWARGS = {"padding_side": "left"}       # TarsierProcessor._merge_kwargs(...)["text_kwargs"] for this model

    def __init__(self, model_dir=readout.MODEL_DIR):
        import torch
        from transformers import AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir, padding_side="left")
        with open(os.path.join(model_dir, "chat_template.json")) as f:
            template = json.load(f)["chat_template"]
        self.dp = types.SimpleNamespace(processor=types.SimpleNamespace(chat_template=template))
        self.text_kwargs = dict(self.TEXT_KWARGS)

    def text_ids(self, prompt, n_vis):
        return readout.TarsierReadout.text_ids(self, prompt, n_vis)

    def option_ends(self, prompt, spans, n_vis=0):
        ids = self.text_ids(prompt, n_vis)[0].tolist()
        return option_end_positions(self.tok, ids, chat_text(self.tok, self.dp.processor.chat_template, prompt, n_vis),
                                    prompt, spans)

    def candidate_tokens(self, item_type, candidates):
        return candidate_tokens(self.tok, item_type, candidates)


# ---------------------------------------------------------------- model side (GPU, Tarsier venv)

class TypedReadout(readout.TarsierReadout):
    """TarsierReadout plus the typed forward: the answer-position states at layers 21 and 28 and, for Choice, the
    same layers at each option's last token. The model call is TarsierReadout.forward's, unchanged."""

    def __init__(self, model_dir=readout.MODEL_DIR, tarsier_dir=readout.TARSIER_DIR):
        super().__init__(model_dir, tarsier_dir)
        self.row_shape = (len(H_LAYERS), int(self.hidden_shape[1]))
        self.optend_shape = (MAX_OPTIONS,) + self.row_shape
        self._cands = {}

    def candidate_tokens(self, item_type, candidates):
        key = (item_type, tuple(candidates))
        if key not in self._cands:
            self._cands[key] = candidate_tokens(self.tok, item_type, candidates)
        return self._cands[key]

    def candidate_ids(self, item_type, candidates):
        return [[i for _, i in g] for g in self.candidate_tokens(item_type, candidates)]

    def forward_typed(self, prompt, vis=None, spans=None, prefill=None):
        """One forward. prefill: the text the assistant turn starts with (assistant_prefill: SCORE_PREFILL for Score,
        SPEC_ERRATA E9; None for Noul and Choice). Returns (logits float32 [vocab], h float16 [2, hidden], option-end
        states float16 [K, 2, hidden] or None, info); logits and h are those of the last input position, which is the
        generation prefix's last token, or with a prefill the prefill's last token (the space of 'Answer: ')."""
        torch = self.torch
        v = vis if vis is not None else self.placeholder
        ids = typed_text_ids(self, prompt, v["n_vis"], prefill)
        if prefill is None:
            tail_ok = ids[0, -3:].tolist() == self.tail_ids
        else:                                   # the generation prefix, then the prefill's own tokens, nothing after
            want = self.tail_ids + [int(i) for i in self.tok.encode(prefill, add_special_tokens=False)]
            tail_ok = ids[0, -len(want):].tolist() == want
        if not tail_ok or int((ids == readout.IMAGE_TOKEN_ID).sum()) != v["n_vis"]:
            raise RuntimeError("unexpected token ids for prompt %r" % prompt[:80])
        opt_pos = None
        if spans is not None:
            chat = chat_text(self.tok, self.dp.processor.chat_template, prompt, v["n_vis"], prefill)
            opt_pos = option_end_positions(self.tok, ids[0].tolist(), chat, prompt, spans)
        batch = {"input_ids": ids.to(self.dev), "attention_mask": torch.ones_like(ids).to(self.dev),
                 "pixel_values": v["pixel_values"], "image_grid_thw": v["image_grid_thw"],
                 "num_images": torch.tensor([v["num_images"]]).to(self.dev)}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model(**batch, use_cache=False, output_hidden_states=True)
        hs = out.hidden_states
        if len(hs) != H_LAYERS[-1] + 1 or any(int(hs[k].shape[1]) != int(ids.shape[1]) for k in H_LAYERS):
            raise RuntimeError("hidden states: %d entries (expected %d), shapes %s, for %d ids" % (
                len(hs), H_LAYERS[-1] + 1, [tuple(x.shape) for x in hs[-2:]], int(ids.shape[1])))
        logits = out.logits[0, -1].float()
        h = torch.stack([hs[k][0, -1] for k in H_LAYERS]).float()
        h_opt = None
        if opt_pos is not None:
            idx = torch.tensor(opt_pos, dtype=torch.long, device=hs[H_LAYERS[0]].device)
            h_opt = torch.stack([hs[k][0].index_select(0, idx) for k in H_LAYERS], dim=1).float()
        del out, hs
        torch.cuda.synchronize()
        fwd_s = time.perf_counter() - t0
        h16 = h.half()
        o16 = None if h_opt is None else h_opt.half()
        for name, a, a32 in (("answer", h16, h), ("option-end", o16, h_opt)):
            if a is not None and not bool(torch.isfinite(a).all()):
                raise FloatingPointError("%s hidden state overflows float16 (max |h| %.1f)" % (
                    name, float(a32.abs().max())))
        info = {"n_visual_tokens": int(v["n_vis"]), "seq_len": int(ids.shape[1]), "grid": v["grid"], "fwd_s": fwd_s,
                "option_end_positions": opt_pos}
        return (logits.cpu().numpy(), h16.cpu().numpy(), None if o16 is None else o16.cpu().numpy(), info)

    def run_info(self):
        info = super().run_info()
        info.update(
            hidden_layers=list(H_LAYERS), hidden_shape=list(self.row_shape), optend_shape=list(self.optend_shape),
            hidden_layers_note="hidden_states entries: 0 = input of layer 1, k = output of layer k, 28 = output of "
                               "layer 28 after the final RMSNorm (lm_head input); kept: 21 and 28 (SPEC §5)",
            prompts=run_prompts(),
            assistant_prefill_rule="SPEC_ERRATA E9: a Score prompt's assistant turn starts with 'Answer: ' and has no "
                                   "end-of-turn after it (ids end 'Answer', ':', ' '); cand_logp, kept_mass and the "
                                   "answer-position states are read at that last token, the space. Noul and Choice "
                                   "keep Milestone 2's empty assistant turn",
            option_end_rule="SPEC_ERRATA E6: the last token holding option text and no character of the newline "
                            "after it (a merged '.\\n' or ' \\n' token is skipped for the token before it); an "
                            "option without one raises OptionEndNotFound")
        return info
