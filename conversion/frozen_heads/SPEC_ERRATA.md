# vcdm_typed — errata to the frozen SPEC.md (sha256 bd0fa065…, unchanged)

Rulings by the supervisor after the freeze. They bind every coder; SPEC.md itself is not edited.

E1 (2026-11-28, from coder A). §1 NExT-QA val: val.csv has 570 videos, so "600 questions (one per video)" is
impossible. RULING: 570 questions, one per video (every val video) → 570 Choice items + 1,140 Noul claims.

E2 (2026-11-28, from coder A). §1/§3 NExT-QA test Noul items keep the §1 item_id pattern
`nextqa_noul_<video>_<qid>_true|_false`; the Milestone 2 claim id (e.g. `nextqa_2399811629_3_opt3`) is stored in
`source.claim_id`. That field is the `item_id_for_seed` of §3 for the win4 views, so the windows match Milestone 2.
Rule for code: `seed_id = item["source"].get("claim_id") or item["item_id"]`.

E3 (2026-11-28, from coder A). §2 Perception Test videos with a cut frame (cut map value -1 = no cut): the cache
`.json` has `total_frames = cut` and `duration_s = cut / fps` (the length of the clip actually posed), so `full_d`
has covered_share 1.0 as on every other cache; the real file length and the cut are kept in the extra keys
`video_total_frames` and `cut_frame`.

E4 (2026-11-28, from coder C). §7 Loss, the penalty "(λ/2)(|v|² + |w|²) (+ |u|²)": the coefficients are those of the
design columns SCALED TO UNIT STANDARD DEVIATION, as in the procedure that produced the regression anchors
(`final_plan_2026-11-24/scripts/gemini_ablation_v2.py`: every column standardized, then `ladder_v2.fit_logistic`).
Penalty = (λ/2) Σ_j [(σ_j v_j)² + (τ_j w_j)²] (+ Σ_j (ρ_j u_j)²), where σ_j is the sd of the column that v_j multiplies
(Noul: s·x_j; Score: s_k·x_j over all (row, k) entries; Choice: z_i·x_j over all real options), τ_j that of x_j, ρ_j
that of e_ij. The sds are unweighted, computed once on all training rows of the fit, before the inner CV. Unpenalized
terms stay unpenalized. RULING REASON: one λ must serve blocks whose columns differ ~5× in spread (sd of s·x_j ≈ 4.4–7.0
against 1 for x_j); read literally, the spec penalizes v ~25× less than the reference does at the same λ, and head D
misses its anchor (0.4312 against 0.427). With E4 coder C's solver gives 0.4275, the same number as the reference
procedure. Anchors unchanged: head A 0.481 ± 0.001, head D 0.427 ± 0.002. The slope floor stays as §7 states it
(ordered forms only; Choice reports the share of slopes ≤ 0).

E5 (2026-11-28, from coder A). §1/§2: NExT-QA train video 7001183247 is truncated in the mirror (file 178 frames, 5.94 s,
640×360; train.csv 2,697 frames, 640×480), so its question may concern content the file lacks. RULING: drop its three
items (`nextqa_choice_7001183247_4`, `nextqa_noul_7001183247_4_true`, `nextqa_noul_7001183247_4_false`) at the final
stage, with no reselection; record each in `skipped.jsonl` with the reason. Train counts become 2,999 Choice items and
3,998 Noul claims. Kept without change: LSVQ level 1 is nearly empty under the equal-width bins (0 train, 1 val, 0 test;
the heads have no per-level parameters, and reports state this); NExT-QA counts have no 0 answers; Perception Test files
whose length differs slightly from the annotation (none of them cut).

E6 (2026-11-28, from coder B). §5 option-end position: the LAST TOKEN WHOSE CHARACTER SPAN LIES ENTIRELY INSIDE THE
OPTION'S TEXT, i.e. it contains no character of the newline that ends the line "<letter>. <option text>". When the
tokenizer merges the option's last character(s) with that newline into one token ('.\n', ' \n'), the merged token is
skipped and the token before it is used; that state has then not seen the final punctuation or space, which is
accepted. An option with no such token raises. RULING REASON: the state then always sits on the option's last word piece
and never on a newline-bearing token, so the training items (NExT-QA: 9 of 4,170 Choice items affected, all by trailing
spaces) and the transfer items (Perception Test: 233 of 600 affected, by final periods) share one position kind. The
answer-position readout (states, cand_logp, s) is unaffected.

E7 (2026-11-28, from coder B). §3/§6 test-only views (win4_0, win4_1, rand_a, rand_b) carry `weight: null`. They are
never fitted. The heads code accepts null on rows it does not fit and refuses null on any row it would fit.

RUN PLAN (supervisor, 2026-11-28): extraction in three run folders, in priority order: Choice (`mass_ch_*`, 52,500
rows), Score (`mass_sc_*`, 107,624 rows), Noul (`mass_nu_*`, 85,000 rows). GPU work only by SSH under the share
sentinel (`ops/sentinel/`), with no Slurm GPU jobs (PI's instruction). The gates of §9 run first, on a shared g card.

E6 CLARIFIED (2026-11-28, from coder B). "Entirely inside the option's text" means: the token holds at least one
character of the option's text and ENDS at or before the text's end. It may begin with the separator space after
"<letter>." (Qwen2 tokens carry their leading space). It never holds the newline. Measured over all 4,769 Choice items
(22,645 options): the chosen token starts at the text in 17,542 options and one character before it (the separator
space) in 5,103; it stops one character short (a merged final . ? ! or space) in 688. Rows after E5: Choice 52,490,
Score 107,624, Noul 84,980.

E8 (2026-11-29, from the smoke run). §7 baselines and step 3: a temperature baseline (T_global, T_view) whose fitted
inverse temperature is ≤ 0 is clipped to 0 (uniform over the candidates for that view or type), with the fitted value and
a "clipped" flag reported; it does not raise. If step 3's fitted 1/T is ≤ 0, step 3 is the identity (T = 1, c = 0), flagged.
Heads A and D keep the slope floor of §7. REASON: the LSVQ raw readout is partly anti-correlated with MOS (G-score: 31 % of
LSVQ rows have kept_mass < 0.5, Spearman −0.14 on them), so such fits are possible on real data. The smoke run crashed
on −0.5721.
QUEUE ORDER (supervisor, 2026-11-29 00:00): mass_ch (24 shards) → mass_sc (48) → mass_nu (40), queue file
queue/mass_20261129.jsonl, loops from ops/sentinel/launch_all.sh with --free-load-seconds 600 --free-load-sm-budget 30.

E8 CLARIFIED (2026-11-29, from coder F). "Clipped to 0 (uniform)" means predicting the UNIFORM distribution. For the ordered
form (Score, L = 5) a literal inverse temperature of 0 gives (0.5, 0, 0, 0, 0.5), not uniform, so a clipped temperature
predicts the cumulative scores of 1/L, u_k = log((L−k+1)/(k−1)), recorded as tau = 0, T = null, "clipped": true. For Noul
and Choice this equals tau = 0. 71 tests (VCDM_SLOW=1); the smoke run completes, with the Score view `none` clipped
(fitted 1/T −0.5721).
BOOKING (PI's answer 2026-11-29 ~00:35, "Book 2 GPUs"): two 1-GPU Slurm jobs (65101, 65102; 12 h; priority 377 > every
pending job) run ops/sentinel/slurm_queue_worker.sbatch on the same queue and claims as the SSH loops, at full rate.

E9 (2026-11-29 00:50, from the G-score gate and a diagnostic). §4 Score prompt: the assistant turn starts with "Answer: "
(one trailing space), and the readout and answer-position states are taken at that last position. Choice and Noul inputs
are unchanged, byte for byte. REASON: on 31 % of LSVQ rows Tarsier2 starts a caption instead of a rating (first tokens
"A", "In", "The", "On" at 0.85–1.0; kept digit mass < 0.5, < 0.01 on 13 %), and two rewordings of the instruction left
the median at 0.000–0.001 (logs/diag/diag_in_job_65101.log). Status: coder G is implementing it. All 48 mass_sc entries
are held by "supervisor-hold" claims until a re-run G-score gate (600 items, new run gscore2_*) shows the LSVQ kept mass
fixed and the counts no worse. If the prefill fails, the fallback is Score = counts only (LSVQ dropped).

E9 GATE PASSED (2026-11-29 01:31, run gscore2_20261129, the same 600 train items, full_d, with the prefill against
gscore_20261129 without it):
- LSVQ: kept median 0.916 → 1.000; share < 0.5 0.307 → 0.000; Spearman(E[level], MOS) +0.100 → +0.457.
- NExT-QA counts: kept 0.992 → 0.999; Spearman +0.675 → +0.749.
- Perception Test counts (new): kept median 0.962, p10 0.226, 20 % < 0.5 (a caveat to report); Spearman +0.531.
Holds released 01:3x; mass_sc runs with E9 from its first row (no earlier mass_sc rows exist). Coder G's tests: 164
passed; Choice/Noul ids byte-identical (41 fixture items).

SCORE EVALUATED + POST-HOC DIAGNOSTIC (supervisor, 2026-11-29 06:26–06:40). results/mass_sc_20261129 (107,624 rows). The
frozen surprise "any head worse than raw in domain" fired on LSVQ (T_global, T_view, A, A_s3). Investigated with a
post-hoc, NOT pre-registered diagnostic (logs/diag/diag_score_baselines.*): the ordered-form temperature/slope moves mass to
the end levels (main cause; an LSVQ-only ordered T also loses to raw), and the pooled fit adds the rest; head D's LSVQ log
loss is the label prior (its no-frame prediction is as good; the constant train prior, 1.008, beats D's 1.124), while its
Spearman gain is video-specific; a state-free per-dataset softmax with level intercepts (inadmissible under the 11-12
ruling, diagnostic only) beats D's log loss on all three Score sets. Nothing in SPEC changes. Marks:
EXPECTATIONS_20261128_MARKED.md. SSH card loops (refused all night: owners at 86–96 % sm) stopped by SIGTERM at 06:33;
the two booked Slurm jobs finish the queue.

NOUL EVALUATED + QUEUE COMPLETE (supervisor, 2026-11-29; eval 08:03:51–08:04:26, marks 08:05). All 40 mass_nu shards done 08:03 (84,980 rows; 0
failed; no claim left). Both booked Slurm jobs ended on their own when no entry was left (65101 00:46–08:01, 65102
00:56–08:03), so the two GPUs are released; stop_all.sh was not needed. Totals: Choice 52,490 + Score 107,624 + Noul
84,980 = 245,094 typed passes, from 22:49 (first mass_ch shard on a shared card) to 08:03. results/mass_nu_20261129: every
pre-registered Noul claim inside on the readings fixed in advance (fresh D_s3 0.417, A_s3 0.474; win4 "accuracy gap" read as
raw: +0.093, while the heads' own gaps are A +0.057, D +0.046; D_s3 d-conf +0.016; VideoCon D_s3 below raw, CI excludes 0;
fixed-family inside; no Noul surprise). Post-hoc extras (split accuracies, yes shares, G-time rates):
logs/diag/diag_noul_extras.*. G-time rechecked on all 40 Noul shards: Noul 26,138
passes/h (+50 % vs 17,406, outside); Choice 34 % slower (inside). Nothing in SPEC changes. Marks:
EXPECTATIONS_20261128_MARKED.md; logs/diag/mark_expectations_all.json.
