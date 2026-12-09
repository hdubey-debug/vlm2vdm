# Expectations of 2026-11-28, marked against the results

The original, EXPECTATIONS_20261128.md, is unchanged (sha256 check OK, 2026-11-29). Each claim is marked inside or
outside its range. Nothing has been reworded.

**Marking rule.** It was fixed before reading the Score and Noul tables, and the script
`logs/diag/mark_expectations.py` applies it. Its output for all three types is in `logs/diag/mark_expectations_all.json`
(the earlier Choice and Score output, `logs/diag/mark_expectations_choice_score.json`, is kept).
- Accuracy and Spearman are read at **full_d**, the view the Choice claims and the G-score gate name.
- Log loss is **pooled over the 10 grid views**.
- "The head" means the head after step 3 (`_s3`).
- "Below raw" or "clearly below" needs the 95 % video-bootstrap interval of the difference to exclude 0.
- When a claim names no view, the pooled-grid value is also given in a note, so nothing hinges on the choice of view.

Status: **all three types are marked.** Noul was marked on 2026-11-29 at 08:05, after its last shard (its evaluation
finished at 08:04).

## Gates

| Claim | Result | Mark |
|---|---|---|
| G-match: ≥ 99 of 100 claims within \|Δs\| ≤ 0.375 | 100/100, bit-identical to Milestone 2 | inside |
| G-score: counts median kept_mass ≥ 0.9 | NExT-QA 0.992 (0.999 with E9); Perception Test 0.962 (only in the E9 re-gate) | inside |
| G-score: LSVQ "~70 % that it passes" | First run failed: 31 % of rows had kept mass < 0.5, because the model starts a caption. Fixed by E9 (prefill "Answer: "), and the re-gate passed. | failed, then fixed |
| G-score raw Spearman, counts 0.30–0.60 | First run: NExT-QA 0.675. After E9: NExT-QA 0.749, Perception Test 0.531 | NExT-QA outside (both runs); Perception Test inside |
| G-score raw Spearman, LSVQ 0.10–0.45 | First run 0.100 (at the edge); after E9 0.457 | first run inside; after E9 outside, by 0.007 |
| G-time: Choice 10–40 % slower than Noul | Median passes/h per shard on the booked GPUs (Choice: the 22 shards that ran there; Noul: all 40): Choice 17,181, Noul 26,138, so Choice is 34 % slower. Forward-only: 32,462 vs 36,735, so 12 % slower. Source: `logs/diag/diag_noul_extras.json`. | inside |
| G-time: grid mean within ±35 % of 17,406 passes/h | Noul 26,138, i.e. +50 % (all 40 shards; pooled rows/hours 26,127). Choice 17,181, i.e. −1 % (pooled 17,045). | Noul outside (faster); Choice inside |

## Choice (NExT-QA test, 600 questions)

| Claim | Result | Mark |
|---|---|---|
| Raw accuracy full_d 0.70–0.82 | 0.798 | inside |
| Raw accuracy none 0.35–0.55 | 0.502 | inside |
| Dense ≥ mid ≥ sparse, full family | 0.798 ≥ 0.758 ≥ 0.747 | inside |
| Dense ≥ mid ≥ sparse, left family | 0.755 ≥ 0.745 ≥ 0.713 | inside |
| Dense ≥ mid ≥ sparse, right family | 0.762 ≥ **0.713 < 0.720** | **outside** (mid below sparse by 0.7 points, within noise) |
| Halves 2–8 points below full, each density | d 4.0, m 2.9, s 3.0 | inside |
| Raw ECE full_d 0.05–0.15 | 0.139 | inside |
| Raw ECE larger on none | 0.327 > 0.139 | inside |
| D below raw in pooled log loss (interval excludes 0) | −0.576 [−0.689, −0.467] | inside |
| D below T_global by 0.01–0.05 | −0.063 [−0.085, −0.041] | **outside** (the gain is larger than predicted) |
| D below A by 0.005–0.03 | +0.001 [−0.005, +0.006] | **outside** (no gain from the state) |
| Step-3 T 0.85–1.15 | A 1.484, D 1.453, O 1.453 | **outside** (see contamination below) |
| Halves test: raw accuracy gap +5 to +15 points | +4.0 (822 pairs) | **outside** (just below) |
| Halves test: raw confidence gap within ±2 points | +1.2 | inside |
| Halves test: D confidence gap > 0 and ≤ half its accuracy gap | +2.3 vs +4.4, ratio 0.52 | **outside** (just above half) |
| Perception Test transfer: D below raw | −0.322 [−0.389, −0.260] | inside |
| Perception Test transfer: gain over T_global smaller than in domain | −0.027 vs −0.063 | inside |
| Perception Test transfer: D vs A | no prediction (D − A = +0.0055 [+0.0014, +0.0092], D slightly worse) | — |

My chat summary of the Choice results (2026-11-29, early morning) said the density order held in every family. That was
wrong for the right family, as the table shows.

**Contamination.** Step 3 above 1.4 is also on the surprise list. Raw accuracy by split at full_d is train 0.938, val
0.830 and test 0.798. With no frames it is 0.641, 0.521 and 0.502. Tarsier2 has very probably seen NExT-QA train, so
heads fitted on train rows trust the readout too much, and step 3 on val rows corrects it.

## Score

| Claim | Result (full_d; pooled grid in brackets) | Mark |
|---|---|---|
| LSVQ raw Spearman 0.10–0.45 | 0.452 (grid 0.419) | **outside** (by 0.002) |
| LSVQ head D Spearman 0.45–0.75 | 0.577 (grid 0.539) | inside |
| LSVQ head A within ±0.05 of raw | +0.018 (grid +0.024) | inside |
| Perception Test raw exact accuracy 0.30–0.50 | 0.517 (grid 0.311) | **outside** |
| NExT-QA counts raw exact accuracy 0.35–0.55 | 0.729 (grid 0.562) | **outside** |
| Perception Test head accuracy within ±5 points of raw | D +4.7 (grid +14.9); A −0.3 (grid +6.0) | inside at full_d (on the grid D and A are outside) |
| NExT-QA counts head accuracy within ±5 points of raw | D +2.0 (grid +4.2); A −2.0 (grid +0.7) | inside |
| Head log loss clearly below raw, counts | Perception Test D −1.055 [−1.113, −0.990], A −0.834; NExT-QA D −0.489 [−0.595, −0.380], A −0.345 | inside |
| Risk: one shared head may fit LSVQ worse than counts | It did for A and the temperatures: they are worse than raw on LSVQ (see the surprises) | risk realised |

## Fixed-family check (head D)

The check says the head's log loss on win4 and rand views should be within 0.03 nats of the grid view with the nearest
frame count. I had to make "nearest" concrete:
- win4 (4 frames) is compared with the mean of the three 4-frame grid views.
- rand (4 to 12 frames, mean 8) is compared with the mean of the three 8-frame grid views.

| Set | win4_0 | win4_1 | rand_a | rand_b | Mark |
|---|---|---|---|---|---|
| Choice | +0.010 | −0.005 | +0.000 | −0.032 | rand_b outside by 0.002, in the better direction |
| Score LSVQ | −0.002 | −0.018 | −0.017 | −0.002 | inside |
| Score NExT-QA counts | +0.127 | +0.106 | −0.026 | −0.127 | **outside** |
| Score Perception Test counts | +0.043 | +0.049 | −0.117 | −0.110 | **outside** |
| Noul (NExT-QA test) | +0.002 | +0.011 | +0.005 | −0.002 | inside |

The count gaps go in both directions, and the raw readout shows the same pattern, larger. Raw gaps:
- NExT-QA counts: win4 +0.475 and +0.400; rand −0.111 and −0.243.
- Perception Test counts: win4 +0.411 and +0.374; rand −0.285 and −0.261.

What decides difficulty for counting is how much of the video the view covers, not the frame count. A run of 4
consecutive frames misses objects, while random frames spread over the whole video see more than half views do. The head
shrinks these gaps to 10–50 % of their raw size. So this does not show that the head learned the grid's views.

The calibration version of the check (overconfidence on never-trained views minus grid views) is within ±0.02 on Choice,
LSVQ and Noul (Noul head D: −0.003 on the test set, +0.005 on VideoCon). On counts there are three exceptions:
- **NExT-QA counts, win4:** +0.036 and +0.028 (raw +0.073 and +0.062).
- **NExT-QA counts, rand_b:** −0.063 (raw −0.056).
- **Perception Test counts, rand:** −0.041 and −0.030 (raw −0.065 and −0.049).

So on short windows the head is still somewhat overconfident about counts, though about half as much as raw.

## Would surprise me

| Item | Result | Mark |
|---|---|---|
| Any head worse than raw in domain | Score LSVQ: T_global +0.290, T_view +0.283, A +0.314, A_s3 +0.307 nats above raw. No other set (Choice, both count sets, Noul). | **FIRED**: investigated below |
| Choice none accuracy > 0.60 | 0.502 | no |
| Raw confidence gap ≥ accuracy gap, halves test | +1.2 vs +4.0 | no |
| Head D slope ≤ 0 on > 1 % of rows | Choice 0.0 %; Score: at most 0.04 % floored at 0.05 (Perception Test); Noul 0.0 % | no |
| Step-3 T outside 0.7–1.4 | Choice A 1.484, D 1.453, O 1.453 (Score A 0.989, D 1.006; Noul A 1.197, D 1.262) | **FIRED** (Choice): contamination, above |

## Post-hoc diagnostics (not pre-registered; nothing in SPEC changes)

Files: `logs/diag/diag_score_baselines.{py,log,json}`. They use only the readout rows. Every fit uses train rows; every
score is on test rows.

**1. Why A and the temperatures lose to raw on LSVQ.**
- **The ordered form pushes probability to the end levels.** A temperature above 1 (or a slope below 1) on the
  cumulative logits sends every P(level ≥ k) toward 1/2, which moves probability onto levels 1 and 5. Under T_global the
  mean p(level 1) on LSVQ rises from 0.17 to 0.28, yet no test video is level 1. 56 % of LSVQ labels are level 4.
- **That is the main cause.** An ordered T fitted on LSVQ alone (T = 1.52) also loses to raw: 1.890 against 1.839.
- **Pooling adds the rest.** The pooled T_global of 2.47 reaches 2.129. Head A's view record does not say which
  dataset a row comes from, so its single slope (0.35–0.46) is set mostly by the count sets.
- **A softmax temperature does not have this problem**, because it cannot move probability to the end levels: pooled
  1.491 on LSVQ.
- **Not a code bug.** This script reproduces the SPEC's T_global exactly (2.4725).

**2. Head D's LSVQ log loss comes from the label prior, not the video.**
- Head D with no frames gives every LSVQ video the same prediction, because the input is identical. It scores 1.115,
  against 1.134 at full_d.
- Predicting the train label frequencies alone scores **1.008** at 0.555 accuracy, so D at 1.124 on the grid is
  **worse than that constant prior**.
- D's contribution on LSVQ is **ranking**: Spearman goes from 0.452 to 0.577 at full_d. A constant prediction cannot
  rank, so this part does come from the video.

**3. The Score head family is the bottleneck.**
- A state-free comparator, fitted per dataset, is a softmax with one slope on the readout plus one intercept per level.
- It beats head D in log loss on every Score set:

  | Set | Comparator, grid | D, grid | Comparator, full_d | D, full_d |
  |---|---|---|---|---|
  | LSVQ | 0.949 | 1.124 | 0.937 | 1.134 |
  | NExT-QA counts | 0.907 | 0.970 | 0.670 | 0.699 |
  | Perception Test counts | 1.304 | 1.394 | 1.147 | 1.192 |

- It is **not an admissible model**, because the 11-12 ruling allows no per-dataset machinery. It shows what the frozen
  form lacks: the ordered head has one offset shared by every threshold, so it cannot represent a dataset's level prior.
- An admissible fix would be per-threshold offsets that depend on the state. That is a SPEC change for the PI to
  decide, not something to run now.

**4. Part of D's ranking gain on Perception Test comes from the question wording.**
- Head D with no frames ranks Perception Test count items at Spearman 0.361, where raw is −0.077.
- On NExT-QA counts it is 0.127, close to raw's 0.146, so there the full_d gain (0.760 → 0.846) comes from the video.
- LSVQ has one question for every video, so its ranking gain comes entirely from the video.

## Noul (NExT-QA fresh test, 600 videos; VideoCon transfer)

- **Test set:** the Milestone 2 fresh set. All 1,200 claim ids match, and every video is from the NExT-QA test split.
- **Heads:** fitted on 1,999 NExT-QA train videos (39,980 grid rows). Step 3 was fitted on the val split.

| Claim | Result | Mark |
|---|---|---|
| Fresh test pooled log loss, head D 0.40–0.46 | 0.417 (Milestone 2 stored 0.427, on its own view mix) | inside |
| Fresh test pooled log loss, head A 0.46–0.50 | 0.474 (Milestone 2 stored 0.481) | inside |
| win4 evidence: 280 pairs | 280 pairs; win4 seed check 2,400/2,400 match | as stated |
| win4: "accuracy gap +5 to +10 points". Read as the raw readout's gap, as in the Choice halves claim; the script fixed this reading before the tables were read. | raw +9.3 [+4.6, +13.8]. The heads' own gaps: A +5.7 (inside), D +4.6 (just under). | inside on that reading |
| win4: head D confidence gap +0.01 to +0.03 | +0.016 [+0.004, +0.028] (Milestone 2: +0.018 to +0.021) | inside |
| VideoCon transfer: head below raw in log loss | D −0.323 [−0.376, −0.273]; A −0.303 (no interval stored for A − raw) | inside |
| VideoCon transfer: D vs A | no prediction (D − A = −0.020 [−0.034, −0.008]) | — |

The Noul fixed-family check (table above) is inside, and no surprise fired for Noul (surprise table above).

**Beyond the claims (not pre-registered; nothing re-fitted).** Sources: the eval output, plus
`logs/diag/diag_noul_extras.{py,log,json}` for the split accuracies, the "yes" shares and the G-time rates.
- **Raw confidence does not follow the evidence.**
  - On win4 pairs, raw accuracy rises 9.3 points when the window contains the answer span.
  - Raw confidence moves −0.017 [−0.037, +0.002].
  - Head D's confidence rises +0.016, about a third of its own accuracy gap of +0.046. Milestone 2 found the same
    for D: +0.046 and +0.019.
- **Head D's in-domain gain over A comes from the video.**
  - D − A on the fresh test is −0.057 [−0.070, −0.047], pooled over the grid.
  - With no frames, D and A score the same (0.603 vs 0.605). At full_d, D leads by 0.062 (0.360 vs 0.421).
- **In transfer (VideoCon), the global temperature beats both heads.**
  - D − T_global = +0.024 [+0.007, +0.040]. A − T_global = +0.044 (point only; no interval stored).
  - A − T_view = +0.023 [+0.014, +0.032].
  - The heads lower accuracy from 0.631 (raw) to 0.609 (A) and 0.602 (D).
  - Labels are 50/50 in every split. At full_d, raw says "yes" to 66 % of VideoCon claims and to 47–48 % on the
    NExT-QA splits.
- **On film (the benchmark's domain), a per-view temperature beats both heads on the rows where it is defined.**
  - T_view is defined only on fitted views and 16-frame views: 668 of film's 3,006 rows. So its table mean (0.439)
    cannot be compared with the heads' 0.482.
  - The paired differences use those 668 shared rows: D − T_view +0.025 [+0.014, +0.037]; A − T_view +0.012
    [+0.007, +0.016].
  - Over all 3,006 rows, D beats the global temperature: −0.028 [−0.045, −0.010].
  - D = A on film (0.482 each). Milestone 2 also found no state gain there.
- **Contamination is milder than on Choice.**
  - Raw accuracy at full_d by split: train 0.843, val 0.803, test 0.794. With no frames: 0.688, 0.618, 0.627.
  - Step-3 T is 1.20 (A) and 1.26 (D), inside the range; on Choice it was 1.45–1.48.
- **On the Milestone 2 sets, no change.**
  - On the stored film and Test B sets, the new heads are within 0.01 of Milestone 2:
    - D: film 0.482 vs 0.473; Test B 0.394 vs 0.399.
    - A: film 0.482 vs 0.484; Test B 0.475 vs 0.470.
  - The new heads train on 5.6× more videos, but from the split Tarsier2 has probably seen. Milestone 2's heads
    trained on 355 test-split videos.
