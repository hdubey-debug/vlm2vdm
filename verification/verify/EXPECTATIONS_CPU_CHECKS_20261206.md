# Expectations for the paper's CPU checks, written before any of them ran (2026-12-06, ~21:25 CST)

Status of every check below: **post hoc** (none was pre-registered with the experiments). These are my predictions,
written with `verify/out/` empty, so the write-up can say which outcomes were expected. Anchors marked **MUST** are
values already on disk; a script that does not reproduce them is wrong, not the data.

## C1. One ECE definition everywhere
- Definition chosen for the paper: **top-label ECE, 10 equal-width bins on [0, 1]** (bin k = [k/10, (k+1)/10), 1.0 in
  the last bin), sum over bins of (bin share) |accuracy - mean confidence|. Reason: the public tables (frozen heads,
  KL-LoRA, matched controls) were pre-registered with this definition, so only the 500-clip benchmark numbers move.
  The benchmark's equal-mass (adaptive) ECE is kept beside it for the supplement.
- MUST: recomputing public ECE from stored per-row probabilities reproduces the stored public values (|d| < 1e-6).
  If any public ECE moves, the script is wrong.
- MUST: the benchmark scorer's stored adaptive ECE values are reproduced exactly before the equal-width swap.
- Prediction: raw Tarsier2 is far from calibrated, so its equal-width and equal-mass ECE stay within 0.02 of each other;
  raw pooled ECE stays inside 0.17-0.30 on every structure. Choice heads stay below 0.05 pooled. Head D's Yes/No
  worst-rung ECE moves by less than 0.03. Whether it stays the best worst-rung variant: I give it about 60 %.

## C2. Full-clip-only 1-Temp (fit on 16-frame full views only)
- Primary design, named before looking: the reference 1-Temp's own fit split (NExT-QA train for Choice and Yes/No),
  same objective and weights, with only a view filter (16-frame full view). The same code with the filter off must
  reproduce the stored 1-Temp temperature (MUST, |d| < 1e-3). Robustness: the same pair (all views vs full view only)
  fitted on NExT-QA val rows, which are less exposed to pretraining.
- Prediction: the full-view temperature is closer to 1 (sharper) than the all-view one, because full-view rows are the
  most accurate rows. Scored on NExT-QA test and on the 500-clip benchmark, it is overconfident at 4f and 0f: signed
  bias at 0f >= +0.15 on Choice, and log loss at 0f worse than the all-view 1-Temp by >= 0.05. At 16f the two are
  within 0.03 log loss. Same direction on Yes/No, smaller size. Val-fit robustness: same direction.
- If the 0f log-loss gap is below 0.01, the tree's words "breaks under missing evidence" must change.
- Score: reported for completeness only (the ordered 1-Temp already loses to raw on LSVQ).

## C3. Promise vs delivery (accuracy among answers at or above a stated probability)
- MUST: Choice, 500-clip benchmark, pooled 0f-16f, top-label probability >= 0.9: raw 2,949 rows (69.2 % right),
  1-Temp 909 (84.6 %), Head D 175 (92.6 %), KL-LoRA 384 (92.2 %). Choice 0f raw >= 0.9: 482 rows, 256 right.
  Yes/No 0f >= 0.9: raw 512 (268 right), 1-Temp 45, Head D 1, KL-LoRA 3.
- Prediction: on Yes/No no variant's >= 0.9 slab reaches 90 % right on the pooled 0f-16f rows.

## C4. Text-solvable Choice flag (0 frames)
- MUST: raw 0f Choice accuracy 0.409 (616 of 1,507 right, +-1).
- Prediction: about 400-520 items are right at 0f under both the raw readout and KL-LoRA; excluding them lowers raw 16f
  accuracy by 3-8 points, raises every variant's pooled log loss, and leaves the order (Head A ~ Head D ~ KL-LoRA <
  1-Temp < raw) unchanged.

## C5. Operator- and scope-sliced metrics
- MUST: operator shares over all 4,260 items: order about 65 %, count about 20 %, transition about 13 %, role 71
  items, causal 16 items; scope local 1,717, global 2,543.
- Prediction: count items are less accurate than order items on Choice; role and causal cells are too small to read
  (flagged at n < 100 rows per cell).

## C6. Whole-clip bootstrap check
- Prediction: every benchmark CI resamples clips; every public CI (including the 4-frame hit/miss windows) resamples
  videos. Re-running the benchmark CIs with the same seed reproduces them exactly. Clip-level CIs on pooled log loss
  are 1.2-2.0x wider than item-level CIs.

## C7. Score over-counting drift and count-0 predictions (saved script)
- MUST: raw Spearman 0.267 (0f) and 0.695 (30f); raw mean expected count 1.401 (4f), 1.690 (8f), 1.849 (16f),
  1.908 (30f); true mean 1.205; off-candidate mass 0.2 % (8f) and 9.2 % (30f); exact accuracy 0.431 -> 0.355 (the
  script must name which rungs these endpoints are); KL-LoRA predicts count 0 on 0 of 839 items at every rung.

## C8. Twin pairs (saved script)
- MUST: 957 pairs; raw scores the true twin higher in 66.8 / 79.7 / 83.5 % of pairs at 4 / 16 / 30 frames; at 16f
  "yes to both": raw 459 of 957 (48.0 %), 1-Temp 48.0 %, Head D 57.7 %, KL-LoRA 65.3 %.

## C9. Oracle constant-guess reference (saved script)
- MUST (500-clip benchmark): Yes/No 0.693, Choice 1.386, Score 1.265 (log loss of the test label shares). Choice equals
  ln 4 only if the four answer positions are exactly balanced.
