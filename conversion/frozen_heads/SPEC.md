# vcdm_typed — frozen interface spec (v1, 2026-11-28)

Typed video calibrated decision model on frozen Tarsier2-7B: Route 1 (token readout) and Route 2 (calibration head)
for three decision types — Noul (yes/no claim), Choice (one of K options), Score (ordered levels).
This package IMPORTS from `../vlm2vcdm` (the delivered Milestone 2 code) and NEVER edits it. Never edit the Tarsier2
code folder. All outputs and caches go under `<data root>/...` (never under $HOME). Changing anything in §§1–6
after extraction starts requires re-extraction; ask the supervisor first.

Paths
- Package: `<data root>/14-csc478-ai-tools-and-frameworks/semester-project/vcdm_typed/`
- Milestone 2 code: `.../semester-project/vlm2vcdm/` (readout.py, views.py, frames.py, route2.py, ladder_v2.py, ...)
- Tarsier code (PYTHONPATH for GPU and decoding): `<data root>/01-video-language-models/tarsier2/code/tarsier`
- Tarsier python (torch 2.1, transformers 4.47, decord): `<data root>/01-video-language-models/tarsier2/venv/tarsier2_venv/bin/python`
- CPU python (numpy 2.0, scipy 1.13, pandas, pytest): `/usr/bin/python3`
- Training data: `<data root>/06-datasets/vlm2vcdm_train/<set>/` (see `../data_download/STATUS.md`, `../data_download/manifest/MANIFEST.md`)
- NExT-QA val+test videos and the existing 16-frame cache of the 1,000 test videos: `<data root>/06-datasets/nextqa/` (`videos/NExTVideo/...`, `frames16/<video>.npy|.json`)
- NExT-GQA evidence spans (test, val): `<data root>/04-benchmarks-and-evaluation/research/video_judgment_first_principles_2026-11-12/data/nextgqa_spans/gsub_{test,val}.json`
- Outputs: `vcdm_typed/data/` (items), `<data root>/06-datasets/vlm2vcdm_train/frames16/<dataset>/` (new frame caches), `vcdm_typed/runs/<run>/` (extraction), `vcdm_typed/results/` (heads, evaluation)

## 1. Items (one JSONL line per item; files `data/items_<type>_<dataset>_<split>.jsonl`)

| field | meaning |
|---|---|
| item_id | unique string, e.g. `nextqa_choice_<video>_<qid>`, `nextqa_noul_<video>_<qid>_true` / `_false`, `nextqa_count_<video>_<qid>`, `ptest_count_<video>_<qid>`, `ptest_choice_<video>_<qid>`, `lsvq_<name with / replaced by __>`, `videocon_<row>_true` / `_false` |
| type | `noul`, `choice` or `score` |
| dataset | `nextqa`, `perception_test`, `lsvq`, `videocon` |
| split | `train`, `val`, `test` (in-domain) or `transfer` (test-only, never trained or step-3-fitted on) |
| video_id, group | video id; `group` = video id (CV grouping and bootstrap unit) |
| frames_path | absolute path of the 16-frame cache `.npy` (§2) |
| prompt_kind | `qa` (Noul from a question), `claim` (Noul from a caption), `choice`, `score` |
| question, proposed, claim, options, rubric, scale | prompt fields; unused ones are null. `options` = option texts in DISPLAY order; `scale` = level labels in order (e.g. `["0","1","2","3","4"]`) |
| candidates | candidate strings in order: Noul `["No","Yes"]` (level 1 = No, level 2 = Yes); Choice the letters `["A","B",...]` for the K options; Score = `scale` |
| label | 0-based index into `candidates` (Noul: 1 = the claim is true) |
| source | dict with the raw label: Choice `{"answer_orig": i, "perm": [...]}`; Score counts `{"count": n}`; LSVQ `{"mos": x}`; plus `qtype`, `area`, etc. when the source has them |

Selection (deterministic: SHA-256 of `"vcdm1|<role>|<id>"`; no RNG state):
- **NExT-QA** (`06-datasets/vlm2vcdm_train/nextqa_train/annotations/{train,val,test}.csv`, 5 options):
  - test: exactly the 600 questions behind `../vlm2vcdm/data/claims_nextqa_fresh.jsonl` → 600 Choice items; Noul = those 1,200 claims with the SAME claim ids, question, proposed text and labels (so Milestone 2 views and windows stay comparable).
  - train: 3,000 questions from train.csv (one per video at most, stratified by `type`) → Choice; the first 2,000 of them by hash → Noul (1 true + 1 false claim; false option = a wrong option chosen by hash, the rule of `make_claims_nextqa_fresh.py`).
  - val: 600 questions from val.csv (one per video) → Choice + 1,200 Noul claims.
  - Choice display order: a permutation of the 5 options by hash of item_id; label = new index of the right option.
- **Score, counts**: NExT-QA questions of type `DC` whose five options are all numbers (digits or English number words), and Perception Test MC questions whose text starts with "How many" (case-insensitive) and whose options are all numbers. Label = the numeric right answer, clipped at 4 (raw count kept in `source.count`). PRINT the raw-count histogram per source and split before writing (counts above 4 are expected). Splits: NExT-QA by its own split; Perception Test train → train; Perception Test valid → split ONCE by video hash into val (40 %) and test (60 %) (the same video split is used for the Choice transfer set). Scale `["0","1","2","3","4"]`; rubric = question + `"\nScale: 0, 1, 2, 3, 4 (4 means four or more)."`
- **Score, LSVQ** (`lsvq/labels/labels_train_test.csv`; videos `lsvq/videos/<name>.mp4`): train 2,000 from `is_test` False; val 600 and test 1,000 (disjoint) from `is_test` True; by hash. Levels: 5 equal-width MOS intervals between the min and max MOS of ALL LSVQ train rows (Q-Align); labels `"1"`–`"5"`; MOS kept. Rubric: `"Rate the visual quality of this video.\nScale: 1 = bad, 2 = poor, 3 = fair, 4 = good, 5 = excellent."`
- **VideoCon** (transfer, Noul): 600 rows of `videocon/annotations/videocon_llm_entailment.csv` with `split == "train"` and source in {msr-vtt, vatex} whose video exists (msr-vtt: `videocon/msrvtt/videos/MSR-VTT/train_val_videos/TrainValVideo/<basename>`; vatex: `videocon/vatex/videos/<basename>`); each row → claim = caption (true) and claim = neg_caption (false); store `misalignment`.
- **Perception Test Choice** (transfer): 600 MC questions of the valid TEST part (video split above), not count items; options as given (3), display permutation by hash.

## 2. Frames

- 16 frames per video with Tarsier's v1 sampler, exactly as `../vlm2vcdm/frames.py` (`SAMPLER`, `sample_video`); cache `<frames16 root>/<dataset>/<video_id>.npy` = uint8 [16, H, W, 3] + `.json` (`frame_indices`, `fps`, `total_frames`, `duration_s`, `height`, `width`, `sampler`). NExT-QA test videos reuse `06-datasets/nextqa/frames16/` as is.
- Perception Test: if the video is in `perception_test/annotations/cut_frame_mapping_{train,valid}.json`, sample only frames [0, cut) — cut frame excluded.
- A video with fewer than 16 decodable frames: skip its items; log them in `data/skipped.jsonl`.

## 3. Views (positions in the 16-frame base sequence F)

| view | positions | loss weight |
|---|---|---|
| full_d | 0–15 | 1.0 |
| full_m | 0,2,…,14 | 1.0 |
| full_s | 0,4,8,12 | 1.0 |
| left_d | 0–7 | 0.5 |
| left_m | 0,2,4,6 | 0.5 |
| left_s | 0,4 | 0.5 |
| right_d | 8–15 | 0.5 |
| right_m | 8,10,12,14 | 0.5 |
| right_s | 8,12 | 0.5 |
| none | (no frames) | 1.0 |

- Every item, every split: the 10 views above.
- Test-only (splits `test` and `transfer`): `win4_0`, `win4_1` = `vlm2vcdm.views.view_positions("win4", vlm2vcdm.views.view_seed(item_id_for_seed, "win4", d))` for d = 0, 1, where item_id_for_seed is the Milestone 2 claim id for NExT-QA Noul test claims (so the windows match Milestone 2 exactly) and the item_id otherwise; `rand_a`, `rand_b` = sorted random even-size subsets, size from {4, 6, 8, 10, 12} and positions chosen by SHA-256 of `"vcdm1|<item_id>|<view>"`.
- View record: `vlm2vcdm.views.view_record(positions, meta)`; head input r = `vlm2vcdm.route2.record_vector(record)` = (n_frames/16, covered_share, mean_gap_seconds or 0, is_none).

## 4. Prompts and candidate tokens (Route 1)

- Noul from a question: `vlm2vcdm.readout.qa_prompt(question, proposed)` (unchanged).
- Noul from a claim: `"Claim: {claim}\nIs the claim true for this video? Answer with Yes or No."`
- Choice: `"Question: {question}\nOptions:\nA. {o1}\nB. {o2}\n...\nAnswer with the letter of the correct option."`
- Score: `"{rubric}\nAnswer with one number."`
- Readout at the last prompt position (after the generation prefix), full-vocabulary log-softmax in float64:
  - Noul: Yes = the 6 spellings of `readout.YES_SPELLINGS`, No = `readout.NO_SPELLINGS` (single tokens only, as `readout.single_token_ids`); mass per side = sum of its spellings.
  - Choice / Score: each candidate's mass = full-vocabulary probability of its plain spelling plus its space-prefixed spelling (single tokens only; a candidate with no single-token spelling is an error).
  - cand_logp = log(mass_i / Σ mass) in candidate order; kept_mass = Σ mass; Noul also s = log mass_Yes − log mass_No.

## 5. What is saved

- Answer position (last prompt position): hidden states of layers 21 and 28 (hidden_states[21], hidden_states[28]; 28 = after the final RMSNorm), float16 → `h` store [n_rows, 2, 3584].
- Choice only: at the LAST token of each option's text in the prompt (the token before the newline that ends `"<letter>. <option text>"`), layers 21 and 28, float16 → `optend` store [n_choice_rows, 5, 2, 3584], zero-padded beyond K, plus `n_opts`.
- The `none` row exists for every item.

## 6. Row schema (per shard: `<stem>.jsonl` + `<stem>_h.npy` + `<stem>_optend.npy` + `<stem>_index.json` + `<stem>_runinfo.json`)

One JSON line per (item, view): `key` = `"<item_id>|<view>"`, item_id, type, dataset, split, video_id, view, positions, record, r, weight, candidates, cand_logp, cand_mass, kept_mass, s (Noul) or null, label, n_visual_tokens, seq_len, fwd_s, h_row, optend_row (Choice) or null. Resumable and append-only like `vlm2vcdm/run_views.py` (torn-tail truncation, planned h rows, atomic index).

## 7. Heads (Route 2) and loss

- Inputs: z = cand_logp; x = standardized PCA-64 of the layer-28 answer-position state (PCA and scaling fitted on the TRAIN rows of that type, all views); r (§3).
- Ordered form (Noul, Score), levels l = 1..L: s_k = log P_raw(level ≥ k) − log P_raw(level < k), k = 2..L (Noul: s_2 = log p(Yes) − log p(No)).
  - Head D (main): u_k = (a0 + v·x)·s_k + b0 + w·x.
  - Head A (fallback, record only): u_k = (a0 + a·r)·s_k + b0 + b·r.
  - P(level ≥ k) = σ(u_k); p(l) = P(≥ l) − P(≥ l+1). At prediction the slope is floored at 0.05 (max(slope, 0.05)) so the probabilities never go negative; report the share of floored rows.
- Choice: ℓ_i = (a0 + v·x)·z_i + c_pos(i) + d_pos(i)·(1 − n_frames/16); p = softmax(ℓ) (head D); head A uses (a0 + a·r) instead of (a0 + v·x). Stretch variant O: + u·e_i, e_i = PCA-32 of the layer-28 option-end state, one shared u.
- Loss: weighted mean of −log p(right answer) (Score: sum over k of the binary log loss of "level ≥ k"); row weight = view weight (§3) × a per-dataset factor that gives every dataset the same total weight within a type; + (λ/2)(|v|² + |w|²) (+ |u|²); λ ∈ logspace(−3, 1, 9) by 5-fold inner CV grouped by video on train rows. All fits are convex for fixed λ (the floor acts only at prediction); Newton with step halving (as `ladder_v2.fit_logistic`) or L-BFGS with a tight gradient tolerance.
- Step 3 (per type): one temperature T and one bias c fitted by NLL on the `val` rows (human labels only): ordered u_k → u_k/T + c; Choice ℓ_i → ℓ_i/T.
- Baselines: Route 1 raw; one global temperature per type (fitted on train); a temperature per view name (fitted on train).

## 8. Evaluation

Per type × set (in-domain test, transfer; Noul also film and Test B from the stored Milestone 2 runs) × view: accuracy, log loss, Brier, ECE (top-label confidence, 10 equal-width bins), AUROC (Noul); Score also Spearman of the expected level against the raw label (count or MOS), ranked probability score, exact-level accuracy. Differences between heads with a 1,000-resample video bootstrap. Evidence test on NExT-QA test (Noul and Choice): (a) halves — left/right labelled hit/miss with NExT-GQA spans, clean pairs only (all evidence inside one half; boundary halfway between frames 7 and 8), paired Δconfidence vs Δaccuracy; (b) the Milestone 2 win4 pairs (`../final_plan_2026-11-24/scripts/evidence_window_check.py` logic). Fixed-family check: grid views vs the never-trained views win4_*/rand_*.

## 9. Gates (first GPU work; supervisor runs them)

- G-match: Noul full_d on 100 fresh claims with the existing cache: |s_new − s_stored| ≤ 0.375 (whole bf16 steps), g nodes only.
- G-score: full_d on 300 LSVQ + 300 count items: median kept_mass ≥ 0.9; report Spearman(expected level, label).
- G-time: passes per hour per type on the grid.
- 20 items per type end to end (extract → fit → evaluate) before any mass run.
