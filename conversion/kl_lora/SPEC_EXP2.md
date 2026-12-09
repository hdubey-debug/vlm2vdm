# vcdm_lora — Experiment 2 spec (v1, 2026-11-30): KL-anchored, evidence-sensitive LoRA on Tarsier2-7B

Approved by the user 2026-11-30 (pre-flight `../exp2_lora_preflight_20261130/PREFLIGHT_EXP2_LORA_20261130.md`, all four
recommendations: NExT-QA val only, 70/30 by video; Score option C; masked forward KL + caption-drift stop; cumulative
ordinal Score loss with a single categorical temperature at step 3; same-split frozen control).

Experiment 1 (frozen post-hoc) is locked in `../snapshots/exp1_frozen_posthoc_20261130/`. This package IMPORTS
`../vcdm_typed` and `../vlm2vcdm` read-only and never edits them, the snapshot, or the Tarsier2 code folder. All
outputs, checkpoints and caches go under `<data root>/...` (this folder). Tarsier python (torch 2.1,
transformers 4.47, no peft): `<data root>/01-video-language-models/tarsier2/venv/tarsier2_venv/bin/python`.
No downloads, no pip installs. Changing anything in §§1–5 after the first GPU job requires asking the supervisor.

## 1. Data (all from disk; no new decoding)
- **Split of the 570 NExT-QA val videos, once, across all types:** u = int(sha256("exp2|val|<video_id>").hexdigest()[:16], 16) / 2^64;
  E2-train if u < 0.70, else E2-holdout. Write `data/split_exp2.json` (video → side) and print the counts.
- **Items** (SPEC §1 schema of vcdm_typed; build with vcdm_typed/build_items.py rules so that ids, display order and
  false options are identical to Experiment 1 wherever an item exists there):
  - Choice: every question in `.../nextqa_train/annotations/val.csv` (5 options), item_id `nextqa_choice_<video>_<qid>`,
    display permutation by `build_items.display_perm(item_id, 5)`.
  - Noul: from every such question, 1 true + 1 false claim (`_true`/`_false`; false option = `build_items.distractor_index`
    rule), prompt_kind `qa`.
  - The Experiment 1 val items (`vcdm_typed/data/items_{choice,noul}_nextqa_val.jsonl`) must come out byte-identical in
    content (test this).
  - Score E2-train: `items_score_lsvq_train` (2,000) + `items_score_nextqa_train` (1,152) + the `items_score_nextqa_val`
    items on E2-train videos.
  - Score E2-holdout: `items_score_lsvq_val` (600) + the `items_score_nextqa_val` items on E2-holdout videos.
  - Respect `build_items.EXCLUDED_VIDEOS` and `data/skipped.jsonl` of vcdm_typed.
  - NEVER used for training, validation or step 3: any Perception Test item, VideoCon, any NExT-QA test-split video
    (including the 277 spare ones), any test or transfer item.
- **Roles inside E2-holdout** (h = int(sha256("exp2|role|<item_id>").hexdigest()[:16], 16) / 2^64):
  - Step-3 rows: Choice and Noul = the Experiment 1 val items on E2-holdout videos; Score = LSVQ val items with h < 0.5
    plus NExT-QA val counts on E2-holdout videos with h < 0.5. All 10 grid views.
  - Validation panel: Choice = 200 E2-holdout questions that are NOT Experiment 1 val items (lowest h); Noul = 200
    claims from such questions (lowest h); Score = LSVQ val items with h ≥ 0.5 plus NExT-QA E2-holdout counts with
    h ≥ 0.5.
  - Each panel item gets 3 grid views: rank the type's panel items by h; item of rank r gets views
    GRID[(r mod 10)], GRID[(r+3) mod 10], GRID[(r+6) mod 10] (GRID = the 10 views in SPEC §3 order).
- **Frames and views:** SPEC §2–§3 of vcdm_typed exactly (the item's 16-frame cache; `views_grid` positions; win4/rand
  test-only views for test and transfer items).

## 2. Model, prompts, readout
- Load Tarsier2-7B exactly as vcdm_typed does (`readout_typed.TypedReadout`, built on `vlm2vcdm.readout.TarsierReadout`).
  Prompts, chat template, the Score prefill "Answer: " (SPEC_ERRATA E9), candidate token ids and the readout (masses of
  the plain + space-prefixed single-token spellings; Noul = the 6 + 6 Milestone 2 spellings; cand_logp renormalised) are
  those of `readout_typed`, unchanged.
- Choice in training: a fresh uniformly random permutation of the 5 options for every training sample (RNG seeded from
  the global seed and the micro-step index); the label follows the correct option. Everywhere else (panel, step 3,
  test, transfer) the item's stored display order.
- Logits may be computed only at the positions needed (answer position, KL text positions). Any such shortcut must be
  shown equal to the standard forward's logits at those positions (test).

## 3. LoRA (hand-written, no peft)
- Targets: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj in all 28 layers of the language model only. The
  vision tower and the projector are frozen and run without grad. Every base parameter keeps requires_grad False.
- Rank 16, alpha 32 (scale 2), dropout 0.05 on the LoRA input path only (the base model stays in eval mode). A:
  kaiming_uniform_(a=sqrt(5)); B: zeros. LoRA parameters in float32. Branch computed in float32 and cast to the base
  output dtype before it is added. An enable flag switches every LoRA branch off (the reference model).
- Gradient checkpointing on the language model's decoder layers (use_reentrant=False). bf16 base weights.

## 4. Training objective
Per row: L = proper loss + β·(KL_nc + KL_mass + KL_text), with β = 1.0.
- Proper loss on the candidate-renormalised readout:
  - Noul: −log p(label) over [No, Yes].
  - Choice: −log p(correct letter).
  - Score: Σ_{k=2..5} binary log loss of P(level ≥ k), with P(≥k) = Σ_{i≥k} p_i computed in log space.
- Masked forward KL against the reference (the same model with LoRA switched off, no grad, same inputs; the vision
  features may be shared between the two passes):
  - KL_nc: at the answer position, KL(p_ref ‖ p_θ) over the NON-candidate tokens, each distribution renormalised over
    that set.
  - KL_mass: Bernoulli KL between the reference's and the model's total candidate mass at the answer position.
  - KL_text: mean over the text positions of the full-vocabulary KL(p_ref ‖ p_θ). Text positions = every position after
    the last image token (no frames: after the end of the system turn) up to, not including, the answer position.
- Sampling: each micro-step draws a type uniformly (1/3 each).
  - Choice: an E2-train question, uniform.
  - Noul: an E2-train claim, uniform.
  - Score: a dataset with probability 1/2 (LSVQ; NExT-QA counts), then an item uniform within it.
  - The view is drawn with probability ∝ SPEC §3 weight (full_* 1.0, left_*/right_* 0.5, none 1.0).
- Length: R = 21,000 rows.
- Optimiser: gradient accumulation of 8 rows per step → 2,625 optimizer steps. AdamW (lr 1e-4, betas 0.9/0.999, eps
  1e-8, weight decay 0). Linear warm-up of 100 steps, then cosine to 0.1 × lr. Global grad-norm clip 1.0. Seed 20261130.
- Validation every 2,500 rows and at rows 0 and 21,000:
  - Panel metric = mean over the three types of the type's SPEC-view-weighted mean log loss on its panel rows (Score:
    the mean over its two datasets).
  - Also logged: per type and view, accuracy and mean confidence; the mean of each loss term; the train-vs-panel gap at
    `none`.
- Caption-drift monitor:
  - At the start (LoRA off), greedily caption 100 E2-holdout videos (full_d, prompt "Describe the video in detail.",
    max 128 new tokens) and store the tokens.
  - At every validation, compute the mean per-token negative log-likelihood of those captions (teacher-forced) under the
    current model. Drift = NLL − NLL at row 0.
- Automatic stops, frozen in the expectations file:
  - drift > 0.10 nats/token → stop;
  - a non-finite loss → stop;
  - no improvement of the panel metric over its best for 4 validations in a row → stop.
- Selected checkpoint = the best panel metric among validations with drift ≤ 0.10.
- Checkpoints (LoRA + optimizer + RNG + counters) after every validation; the job resumes from the last one.

## 5. Final evaluation passes (forward only, selected checkpoint, LoRA on)
- Rows:
  - every test and transfer item of vcdm_typed (Choice NExT-QA test 600, Perception Test transfer 600; Noul NExT-QA test
    1,200, VideoCon transfer 1,200; Score test LSVQ 1,000 + NExT-QA 303 + Perception Test 1,818) × its 14 views;
  - the step-3 rows (§1) × 10 views.
- Output: the SPEC §6 row schema of vcdm_typed (JSONL + h store, layers 21 and 28 at the answer position;
  optend_row null), resumable and skip-existing, shardable by item hash. These are the rows the evaluation reads.

## 6. Step 3, control, evaluation (CPU)
- E2_s3 = one temperature per type fitted by NLL on the step-3 rows: Choice ℓ_i/T on the letter log-probs; Noul s/T (no
  bias); Score the categorical log-probs z_i/T (not the cumulative logits).
- Same-split frozen control, on Experiment 1's stored rows:
  - Fitted on the Experiment 1 rows of the E2-train items (Choice/Noul: val rows on E2-train videos; Score: LSVQ train,
    NExT-QA train counts, NExT-QA val counts on E2-train videos).
  - Step 3 on the same step-3 rows as E2.
  - Judges:
    - raw;
    - one temperature fitted on the step-3 rows in E2's step-3 form (the frozen twin of E2_s3);
    - T_global, T_view, A_s3, D_s3 with the vcdm_typed code (PCA fitted on the control's training rows).
  - Perception Test is used by neither.
- Evaluation as vcdm_typed SPEC §8: per set × view; evidence tests (halves, win4) on NExT-QA test; fixed-family check;
  paired video-bootstrap differences (1,000 resamples, Experiment 1 seed) of E2_s3 against
  - the control judges,
  - the Experiment 1 judges (refitted deterministically from the locked code), and
  - E2_raw.
- Mechanical verdicts per `EXPECTATIONS_EXP2_*.md`.
