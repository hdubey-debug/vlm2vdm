# film15_eval: interface (fixed 2026-12-04 00:15 CST, before any code or benchmark row)

Goal: an overnight GPU readout of the film15 benchmark (500 clips, 4,260 items) on a five-rung frame ladder:
- run A: frozen Tarsier2-7B;
- run B: the Experiment 2 LoRA.

It is then scored on CPU with frozen parameters only. Everything lives under
`semester-project/film15_eval/` (scratch). These are imported or read read-only and never modified: `vcdm_typed/`,
`vlm2vcdm/`, `vcdm_lora/`, `exp1_wrapup_20261130/`, `benchmark/release/`, `benchmark/selection/`. Nothing goes to
`$HOME`: set every cache, tmp folder and log in scratch.

## 1. Items (coder A) -> `data/items_<type>_film15_bench.jsonl`, type = noul | choice | score
- **Source:** `benchmark/release/film15/data/items.jsonl` (sha256 8380c269...) and `clips.jsonl` (986a289e...).
  - Exactly 4,260 items: noul 1,914, choice 1,507, score 839.
  - All 839 score items are counts 0-4 (838 have operator count, 1 has transition).
- **Schema:** the vcdm_typed SPEC §1 item schema, so `vcdm_typed` readout code accepts the rows unchanged.
  - dataset "film15", split "bench", video_id = clip_id (the frame-cache key).
  - Extra key `"bench"`: release item_id, clip_id, youtube_id, start_s, primitive, scope, operator, evidence_span,
    key_times, pair_id, brief_version.
- **Prompts:** exactly vcdm_typed SPEC §4, built by the same functions vcdm_typed uses.
  - Noul (from a claim): claim = release prompt_text; label yes or no.
  - Choice: question = prompt_text; options in the release order A, B, C, D, 4 candidates. Do NOT apply Exp 1's
    hashed option order: the release already balanced the letters. label = index of the release answer letter.
  - Score: rubric = prompt_text + `COUNT_RUBRIC_SUFFIX` from `vcdm_typed/build_items.py`
    ("\nScale: 0, 1, 2, 3, 4 (4 means four or more)."), the Exp 1 count template. scale "0".."4"; label = answer.
    Use the same E9 "Answer: " prefill as Exp 1. The item's own rubric words are not used.
- **Check:** re-read counts equal the release counts; every Choice label equals the release answer letter.

## 2. Frames (coder A) -> `frames/n16/film15/<clip_id>.{npy,json}` and `frames/n30/film15/<clip_id>.{npy,json}`
- **Source video:** `<VIDEO_DIR>/<youtube_id>.mp4`, with VIDEO_DIR as in `benchmark/tools/decode_frames.py`. Its sha256
  must equal `local_sha256` in `benchmark/selection/local_videos.json`.
- **"The video" is the clip window**, the frames of the source that fall in [start_s, start_s + 15).
  - State the exact frame-range rule once and use it for n16 and n30.
  - The cache JSON describes the window as if it were the whole video: `frame_indices` count from the window start
    (0 = first window frame), and `total_frames` = number of window frames. This gives full_d covered_share 1.0 and
    start_share 0, the same as in training.
  - Also store: `source_frame_indices` (absolute), `window_start_frame`, `fps`, `duration_s`, `height`, `width`,
    `sampler`, and `t_rel_s` = per-frame time from the clip start, in seconds.
- **Sampler:** Tarsier v1 (uniform, first and last), exactly as `vlm2vcdm/frames.py` (SAMPLER; see `decode_clip`).
  - n = 16 and n = 30, applied to the window.
  - Native resolution (no resize); uint8 [n, H, W, 3]; same cache format as SPEC §2.
- **Check:** 500 clips x 2 caches; n16 t_rel_s runs from about 0 to 14.9 s; H and W equal the source's.

## 3. Views (coder B)
| view | cache | positions | rung | Exp 1 status |
|---|---|---|---|---|
| v30 | n30 | 0-29 | 30 frames, about 2 fps | never trained |
| full_d | n16 | 0-15 | 16 frames, about 1 fps | = Exp 1 full_d |
| full_m | n16 | 0,2,...,14 | 8 frames, about 0.5 fps | = Exp 1 full_m |
| full_s | n16 | 0,4,8,12 | 4 frames, about 0.25 fps; frames end near 12 s | = Exp 1 full_s |
| none | none | none | 0 frames | = Exp 1 none |

- **Record:** for the 16-frame views, use `vlm2vcdm.views.view_record(positions, meta)` and then
  `vlm2vcdm.route2.record_vector`. `view_record` refuses caches whose size is not 16, so v30 uses a local copy of its
  formula on the n30 cache (n_frames 30, covered_share, start_share, mean_gap_seconds), with a test that the copy
  equals `view_record` on 16-frame inputs.
  - At v30, n_frames/16 = 1.875, outside the training range. Heads that use r or n_frames/16 (A; Choice d_pos) are
    therefore reported separately at v30.
- Each row carries `t_rel_s` of the frames shown ([] for none).

## 4. Rows (coder B) -> `runs/<run>/`, SPEC §6 schema, key "<item_id>|<view>", 21,300 rows per run
- **Run A, frozen Tarsier2:** the `vcdm_typed/readout_typed.py` readout, bitwise (same prompt building, token ids,
  float64 log-softmax). It saves the SPEC §5 states: layers 21 and 28 at the answer position, plus Choice option-end
  states. New fields per row:
  - `entropy_full`: entropy of the full-vocabulary next-token distribution at the answer position (float64, nats);
  - `prompt`: the exact prompt text;
  - `t_rel_s`.
- **Run B, Exp 2 LoRA:**
  - Model: the `vcdm_lora` model path (`model_exp2.py`, `lora.py`) with
    `vcdm_lora/checkpoints/train_20261130/ckpt_row17500.pt` (sha256 e922af25...), using Exp 2's eval readout.
  - Saves cand_logp, cand_mass, kept_mass, s (Noul), entropy_full, prompt, t_rel_s.
  - Also saves `p_e2`: Exp 2's step-3 probabilities, one T per type, from
    `vcdm_lora/results/eval_exp2/eval_train_20261130/results.json`, in the form its `settings.readings.step3_form`
    states.
  - No hidden states.
- Rows are resumable, skip-existing and atomic, as in `vlm2vcdm/run_views.py` / `vcdm_typed/run_typed.py`.

## 5. Sanity gate: one Slurm job, g node, time limit 0.5 h -> `runs/sanity/gate.json`; exit 0 only if every check passes
- **Regression, run A:** re-run 10 or more stored Exp 1 rows per type (`vcdm_typed/runs/mass_*`). Match cand_logp
  and s within whole bf16 steps (|diff| <= 0.375), the tolerance used for the cross-run checks.
- **Regression, run B:** LoRA off must equal frozen, bitwise, on 10 or more rows (as Exp 2's G1/G2). Also match 10 or
  more stored Exp 2 eval rows (`vcdm_lora/runs/eval_train_20261130`) within the same tolerance.
- **Benchmark rows:** 8 or more items per type x all 5 rungs, on both backbones.
  - Peak VRAM: fail above 70 GiB.
  - Rows per second per rung and backbone give the projected maximum shard time: fail above 0.75 h.
  - kept_mass per type x rung: report it; fail only if the median at full_d is below 0.5 for some type.
- g nodes only (`-p gpu`: H100 PCIe, the card kind of Exp 1 and Exp 2).

## 6. Slurm chain (coder B writes it; I submit it)
- **Order:** sanity, then (afterok) 4 shards for run A + 4 shards for run B, one GPU each, time limit 0.9 h each.
  - The sum of limits is 0.5 + 8 x 0.9 = 7.7 GPU-h, within the 8 GPU-h cap.
  - No `--requeue`, since a requeue would spend cap.
  - Balanced shards: all five views of an item go in the same shard.
- **Evaluation:** a CPU job (`-p compute --exclude=compute[005-007]`) that starts afterany on all 8 shards.
  - If either run has fewer than 21,300 rows, it writes `results/INCOMPLETE` with the missing counts and produces no
    tables.
- **Scratch only:** HF_HOME, HF_HUB_CACHE, TRANSFORMERS_CACHE, TORCH_HOME, XDG_CACHE_HOME, TMPDIR and
  PYTHONPYCACHEPREFIX point under `film15_eval/.cache` or `film15_eval/tmp`; Slurm logs go to `film15_eval/logs/`;
  PYTHONDONTWRITEBYTECODE=1.

## 7. CPU evaluation (coder C) -> `results/`
- **Variants per type:**
  - raw;
  - 1-Temp (Exp 1 T_global);
  - per-view T (Exp 1 T_view: defined for full_d, full_m, full_s and none; NA at v30);
  - Exp 1 A_s3 and D_s3;
  - same-split control D_s3 (Exp 2 control);
  - E2_s3 (run B);
  - Score only: the Step 1 head Lc_s3.
  - All variants use run A rows, except E2 (run B rows).
  - **Lc criterion, fixed now before any benchmark number:** the lowest held-out grid log loss on the estimable held-out
    sets in `exp1_wrapup_20261130/STEP1_RESULTS_20261130.md` (Lc beats or ties D there; L is worse than D). Use Step
    1's full-train fit of Lc. If only leave-one-out fits exist, drop Lc and say so.
- **Frozen parameters only:** nothing is fitted on benchmark rows.
  - Head D's PCA (and any option-end PCA) is recomputed from Exp 1's stored train rows. It is accepted only if the
    recomputed heads reproduce the stored probability arrays:
    - Exp 1: `vcdm_lora/results/control_same_split/probs_exp1_*.npz`;
    - control: `probs_{choice,noul,score}.npz` in the same folder;
    - Step 1: its stored outputs.
  - The tolerance is 1e-6 on probabilities; report the maximum difference.
  - No benchmark number is produced before this gate passes.
- **Metrics per type x rung**, also pooled over all rungs and over the four trained rungs:
  - accuracy; AUROC (Noul); MAE and Spearman of the expected level against the label (Score);
  - adaptive ECE (top label, 10 equal-mass bins); signed bias = mean confidence - accuracy; worst-rung ECE (maximum
    over the 5 rungs, and over the 4 trained rungs);
  - log loss; Brier (Noul binary; Choice multiclass); RPS (Score, same definition as `vcdm_typed/eval_typed.py`);
  - Murphy decomposition UNC - RES + REL on the same equal-mass bins, with the binning residual reported. Noul uses
    p(yes); Choice uses top-label confidence against correctness; Score sums over the 4 cumulative "level >= k"
    events.
  - 95 % CIs from a 1,000-resample bootstrap over clips: for each metric, and for the differences E2 - control D_s3,
    D_s3 - A_s3 and each variant - raw.
- **Fixed-FPS evidence diagnostic at full_m (8f) and full_s (4f):**
  - (a) Global vs Local (scope): accuracy, mean confidence, ECE and signed bias per variant.
  - (b) Hit vs Miss, local items only (global and Score spans cover the whole clip). Hit means some frame time
    t_rel_s of the view lies in [evidence_first - 1/fps, evidence_last + 1/fps]. Report cell sizes first.
  - full_s frames end near 12 s, so late local items always miss there; say so beside its table.
- **Score by answer level (0-4):** log loss, mean p(true level) and expected level per variant.
- **Outputs:**
  - `results/results.json` and `results/tables.md`;
  - reliability figures per type, with variants as rows and rungs as columns;
  - `results/preds_<type>.npz`: per-row probabilities of every variant, plus row keys, for CPU filtering after the
    audit.

## 8. Expectations (written before any benchmark row exists)
- **Score, E2:** expect it to be poor on the 191 answer-0 items. Exp 2 trained with no count-0 labels: Perception Test
  count-0 log loss was 4.39, and p(0) was .014.
- **Choice and Noul:** expect E2 to be sharper and more accurate than the frozen heads at full_d, as on NExT-QA. On
  out-of-domain film clips, the 11-29 contamination finding means Exp 1 heads fitted on NExT-QA train may be
  overconfident.
- **Hit vs Miss:** at 8f, frames are about 2 s apart and local spans are 1-6 s, so the miss cell will be small. At 4f,
  many local items miss.
- **v30:** expect raw accuracy at or above full_d. Heads A and D (Choice d_pos) extrapolate in n_frames/16 there.

## Errata (supervisor rulings after the interface was fixed)
- **E1 (2026-12-04 00:31 CST), §2 source check.** `local_sha256` in `benchmark/selection/local_videos.json` is the sha256 of the
  selection embedding file, not of the mp4, so the original check could never pass. The replacement:
  - Record each mp4's own sha256 in every cache JSON (`source_mp4_sha256`) and in `frames/source_hashes.json`.
  - Content anchor: on source frames shared with the benchmark's own 2 fps frames (`benchmark/frames/<clip_id>/`, what
    the annotators saw), the per-clip mean absolute pixel difference must be at most 3.0 levels. A clip that fails is
    an error, and no cache is written for it.
  - Run the production decode under the Tarsier venv interpreter, where PyAV + `to_rgb` was shown to be bitwise equal
    to Exp 1's decord path. A test checks that bitwise equality on 20 or more clips (n16).
- **E2 (2026-12-04 00:31 CST), §1/§4 validators.** `run_typed.validate_item` / `load_items` refuse dataset "film15" and split
  "bench", and `build_items.validate_item` refuses the extra "bench" key. The film15 runner and evaluation therefore
  load items with a local loader. It applies every other vcdm_typed validation rule, and leaves vcdm_typed unmodified.
