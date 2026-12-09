# Experiment 2 — expectations, stops and decision rules (2026-11-30)

Written before any Experiment 2 GPU work: no LoRA trained, no Experiment 2 rows exist. Frozen with its sha256 before the
gate job is submitted. Design: `SPEC_EXP2.md` (sha a33707ce…). Experiment 1 is locked in
`../snapshots/exp1_frozen_posthoc_20261130/`.

## 1. Gate: auto-proceed only if every check passes (gate_exp2.py; user's instruction of 2026-11-30)
- G1: at initialisation, LoRA-on answer-position logits are bitwise equal to unwrapped Tarsier2 on 20 rows.
- G2: LoRA-off cand_logp reproduces Experiment 1's stored values on 60 rows within whole bf16 steps (max |Δ| ≤ 0.375).
- Checkpoint save → load gives identical logits.
- Peak reserved GPU memory ≤ 70 GiB (of 80).
- Projected training job ≤ 8.5 h (limit 10 h).
- Projected total after the gate ≤ 18.0 GPU-hours (user cap 24, gate included).
- Any failure: no training starts; the supervisor reports to the user.

## 2. Training stops (train_exp2.py)
- Stop if caption drift > 0.10 nats/token: the per-token NLL of Tarsier2's own greedy captions of 100 E2-holdout clips,
  relative to row 0.
- Stop on a non-finite loss.
- Stop if the panel metric has not improved for 4 validations in a row.
- Selected checkpoint = best panel metric among validations with drift ≤ 0.10.

## 3. Judges (all on the identical test and transfer rows of Experiment 1)
- **E2_raw:** the LoRA readout. **E2_s3:** one temperature per type, fitted on the step-3 rows (Score: categorical).
- **Same-split frozen control:** Experiment 1's stored rows of the E2-train items; step 3 on the same step-3 rows.
  - Judges: raw; readout+T (the frozen twin of E2_s3); T_global; T_view; A_s3; D_s3.
  - This is the comparator for every claim about LoRA.
- **Experiment 1 judges** (raw, T_global, A_s3, D_s3), trained on the contaminated NExT-QA train split: context only.

## 4. Decision rules (fixed now)
Paired video bootstrap, 1,000 resamples, Experiment 1's seed. "Grid" = log loss pooled over the 10 grid views.

- **Q1, evidence sensitivity** (NExT-QA test win4 hit-vs-miss pairs as in Experiment 1; Choice and Noul separately):
  - ρ = Δconf / Δacc of E2_s3.
  - Pass if ρ ≥ 0.6, Δconf's CI excludes 0 and Δacc's CI excludes 0 (if Δacc's CI includes 0: "not evaluable").
  - Halves (clean pairs) reported beside it. For reference, ρ of control D_s3 and of Experiment 1 D_s3 (≈ 0.30 Choice,
    ≈ 0.35 Noul).
- **Q2, in-domain calibration** (grid log loss after step 3; Choice and Noul on NExT-QA test; Score on LSVQ test and
  NExT-QA counts test):
  - "Better" if E2_s3 beats BOTH control D_s3 and control readout+T with each CI wholly below 0.
  - "Worse" if it is worse than either with the CI wholly above 0.
  - Otherwise "equal".
- **Q3, transfer** (datasets never trained on: VideoCon for Noul, Perception Test for Choice, Perception Test counts for
  Score):
  - "No transfer loss" if E2_s3 is not worse than the best control judge on that set by more than +0.01 grid log loss
    (point estimate), and its CI does not lie wholly above +0.01.
  - Perception Test counts are also compared with the Experiment 1 addendum's held-out Perception Test fit (S3).
- **Q4, off-task:** the caption drift of the selected checkpoint (≤ 0.10 by construction), and its trend.
- **Q5, Score shape** (LSVQ test, E2_s3):
  - grid log loss below the constant train prior (1.008), with the CI wholly below;
  - log loss at full_d below that at none, with the CI wholly below;
  - Spearman at full_d reported against raw (.452) and Experiment 1 D_s3 (.577).
- **Overall verdict**, computed mechanically:
  - "LoRA adds evidence-sensitive calibration" if Q1 passes for Choice or Noul, AND Q2 is not "worse" for Choice or
    Noul, AND Q3 holds on VideoCon and Perception Test Choice.
  - "LoRA improves calibration, not evidence sensitivity" if Q2 is "better" for at least one type and Q1 fails both.
  - Otherwise "no gain".
  - Every number is reported whatever the verdict.

## 5. My predictions (before any GPU work)
- **Gate:** passes. Training 4–6 h; final evaluation ≈ 6 GPU-h.
- **Q1:** ρ 0.4–0.7 for both types; P(ρ ≥ 0.6 for at least one) ≈ 40 %.
- **Q2:**
  - Choice and Noul "better" than the control (≈ 60 %); LoRA likely raises accuracy too.
  - Score LSVQ "better" (≈ 70 %), mostly through the label prior that the prompt identifies.
- **Q3:**
  - VideoCon and Perception Test Choice within ±0.02 of the best control judge (no transfer loss ≈ 60 %).
  - Perception Test counts better than raw but not better than control readout+T (≈ 50 %).
- **Q4:** drift < 0.05 at the selected checkpoint (≈ 70 %).
- **Q5:** LSVQ below the prior (≈ 65 %); full_d below none (≈ 55 %).
- **Overall:**
  - "improves calibration, not evidence sensitivity" ≈ 45 %;
  - "adds evidence-sensitive calibration" ≈ 35 %;
  - "no gain" ≈ 20 %.
