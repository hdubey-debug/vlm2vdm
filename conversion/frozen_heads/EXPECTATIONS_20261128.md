# Expectations before any typed extraction

Written 2026-11-28 22:05 CST by the supervisor. At this time `runs/` is empty and no typed GPU pass has run. Its sha256
is recorded in `EXPECTATIONS_20261128.sha256`; it is not edited after the first row exists. Ranges are my honest
uncertainty, not targets. Each result is later marked inside / outside its range, with no rewording.

## Gates (SPEC §9)
- G-match: ≥ 99 of 100 fresh claims within |Δs| ≤ 0.375 (same code path and cache as Milestone 2).
- G-score: count items median kept_mass ≥ 0.9 (digits are the natural answer); LSVQ less sure (~70 % that it passes).
  Raw Spearman(expected level, label): counts 0.30–0.60; LSVQ 0.10–0.45.
- G-time: Choice passes 10–40 % slower than Noul; grid mean within ±35 % of Milestone 2's 17,406 passes/h at full rate.

## Choice (NExT-QA test, 600 questions)
- Raw accuracy: full_d 0.70–0.82; none 0.35–0.55; within each family dense ≥ mid ≥ sparse; halves 2–8 points below
  full at the same density.
- Raw is overconfident: ECE on full_d 0.05–0.15, larger on none.
- Head D: pooled log loss below raw (bootstrap interval excludes 0); below the global temperature by 0.01–0.05 nats;
  below head A by 0.005–0.03 (in a softmax the state acts only through the slope; on Noul the slope-only head gained
  0.021 over A).
- Step 3: T in 0.85–1.15.
- Halves evidence test (clean pairs): raw accuracy gap +5 to +15 points; raw confidence gap within ±2 points; head D
  confidence gap positive and at most half the accuracy gap.
- Perception Test transfer: head D still below raw in log loss; gain over global T smaller than in domain; D vs A: no
  prediction (50/50).

## Noul (re-extracted on the grid)
- Fresh test pooled log loss: head D 0.40–0.46, head A 0.46–0.50 (the view mix differs from Milestone 2, so not the
  same number as the 0.427 / 0.481 anchors).
- win4 evidence (280 pairs): accuracy gap +5 to +10 points; head D confidence gap +0.01 to +0.03 (Milestone 2:
  +0.018 to +0.021).
- VideoCon transfer: head below raw in log loss; D vs A: no prediction.

## Score (one head for LSVQ and counts)
- LSVQ test: raw Spearman 0.10–0.45; head D 0.45–0.75 (its additive state term acts as a learned quality probe); head A
  within ±0.05 of raw (a per-view map of the readout barely reorders videos).
- Counts test: raw exact accuracy 0.30–0.50 (Perception Test), 0.35–0.55 (NExT-QA); head exact accuracy within ±5 points
  of raw; head log loss clearly below raw.
- Risk stated now: one shared head may fit LSVQ worse than counts; results are reported per dataset.

## Fixed-family check
- Head D log loss on win4/rand views within 0.03 nats of the grid view with the nearest frame count; a gap > 0.05 means
  the head learned the grid's view family.

## Would surprise me (investigate before reporting)
- Any head worse than raw in domain.
- Choice none-view accuracy > 0.60.
- Raw confidence gap ≥ accuracy gap in the halves test.
- Head D slope ≤ 0 on > 1 % of rows (any type).
- Step-3 T outside 0.7–1.4.
