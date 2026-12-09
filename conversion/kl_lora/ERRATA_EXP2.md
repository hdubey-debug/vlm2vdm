# Experiment 2 — supervisor rulings (made before any Experiment 2 GPU row exists)

## 2026-11-30 ~18:05 CST, on questions from the evaluation coder (control + eval_exp2 built and verified)
- **X1, step-3 weights.**
  - E2_s3 and the control's readout+T both use vcdm_typed's SPEC §7 row weights (view weight × per-dataset factor), as
    Experiment 1's step 3 did. This matches SPEC_EXP2 §4's panel metric (mean over Score's two datasets).
  - The Score temperature without the per-dataset factor is reported as a sensitivity line, used in no rule. On the
    control: T 2.661 with the factor, 3.134 without; grid log loss moves ≤ 0.04.
- **X2, a fitted 1/T ≤ 0 at step 3.** Experiment 1's SPEC_ERRATA E8 applies: step 3 becomes the identity, flagged. It
  did not occur on the control (fitted 1/T 0.337, 0.324, 0.376).
- **X3, Q1 direction.** "CI excludes 0" means wholly ABOVE 0, for both Δconf and Δacc (hit minus miss). If Δacc's CI
  lies wholly below 0, Q1 is "not evaluable".
- **X4, overall verdict.** "Q1 fails both" is read as "Q1 passes for neither type": "not evaluable" counts as not
  passing. This makes the three verdicts exhaustive.
- **X5, readings confirmed:**
  - Q2 "not worse for Choice or Noul" = neither is "worse".
  - Q2 "better for at least one type" = any set of that type (Score: LSVQ or counts).
  - Q3's best control judge = the lowest grid log loss among raw, readout+T, T_global, T_view, A_s3, D_s3.
  - Q5's CIs = per-row paired against the prior on grid views, and per-item full_d − none.
  - Experiment 1's judges are read from the npz that the verified regression run wrote. eval refuses the file unless
    that regression passed.
  - The Milestone 2 Noul sets (film, Test B) and head O are not part of Experiment 2.
