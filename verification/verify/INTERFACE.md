# paper/verify: shared interface for the number-verification scripts (frozen 2026-12-06 ~21:30 CST)

Two coders write scripts here in parallel. **Coder F**: the 500-clip benchmark, plus the full-clip-only 1-Temp check.
**Coder P**: public benchmarks, configuration and selection facts, the merger, the tables and the term lint. This
file is the contract between them. Paths below are relative to
`<project root>/` (the original project folder) unless absolute.

## 0. Ground rules (both coders)
- **Read-only everywhere except** `paper/verify/` (scripts, `out/`, `logs/`), `paper/latex/tables/` (Coder P) and
  `paper/VERIFIED_NUMBERS.md` (written only by Coder P's merger). Never modify any other file.
- **CPU only.** Anything heavier than reading a JSON runs on a compute node:
  `srun --partition=compute --exclude='compute[005-007]' -c 8 --mem=32G -t 90 /usr/bin/python3 ...`
  (system python3 has numpy and scipy). No GPU, no downloads, no `pip install`, no plots.
- **Every value comes from an artifact file** (stored predictions, results JSON, item files, configs, logs). The tree's
  values (`paper/MASTER_TREE_LOCKED_2026-12-06.md`) and memory are only the comparison column. A tree number with no
  artifact behind it gets `"match": "unsourced"` and a note on where you looked.
- Reuse the project's own functions read-only (import, do not copy and edit) wherever a metric or a prediction already
  has an implementation: `vcdm_typed/eval_typed.py` (metrics, equal-width ECE, video bootstrap),
  `film15_eval/eval_bench.py` (benchmark metrics, adaptive ECE, clip bootstrap), `film15_eval/frozen_heads.py`
  (frozen predictions), `vcdm_typed/heads_typed.py` (head fits, temperatures). If you must re-implement, first show
  that your version reproduces the stored value exactly and say so in the entry's `note`.
- Expectations were frozen before you start: `paper/verify/EXPECTATIONS_CPU_CHECKS_20261206.md` (read-only, sha in
  the `.sha256` beside it). Its **MUST** anchors are hard asserts in your scripts: fail loudly if one is not
  reproduced, and report it. Do not tune a script until an anchor passes.
- Deterministic: fixed seeds (bootstrap seed 0, 1,000 resamples, the existing resample code), sorted keys.

## 1. Number entry schema (each coder writes JSON lists of these)
```json
{
  "id": "bench.choice.headD.pool016.log_loss",
  "value": 1.046118,
  "n": 6028, "k": null,
  "ci95": [1.031, 1.062], "ci_unit": "clip",
  "paper_term": "Head D, Choice, 500-clip benchmark, pooled 0f-16f, log loss",
  "source": "film15_eval/results/preds_choice.npz",
  "source_keys": "p__D_s3; views full_d, full_m, full_s, none",
  "script": "paper/verify/bench_checks.py",
  "recipe": "mean of -log p(label), p clipped at 1e-12, over the 6,028 rows of the four trained rungs",
  "status": "pre-registered | measured | post hoc | config",
  "section": "§5.3",
  "tree_value": "1.046",
  "note": ""
}
```
- `value`: unrounded (float or int). Shares are fractions in [0, 1] with `k` = numerator and `n` = denominator.
- `ci95`/`ci_unit`: null when there is no interval. Units: `clip`, `video`, `none`.
- `paper_term`: paper vocabulary only (Section 3 below). Code aliases (`D_s3`, `full_d`, `win4`, `T_global`, ...)
  are allowed **only** in `source`, `source_keys`, `recipe` and `note`.
- `status`: `pre-registered` = a number the frozen expectations or SPEC fixed in advance; `measured` = an outcome of a
  run whose analysis was fixed in advance but not its value; `post hoc` = computed after seeing results (all new checks);
  `config` = a design or configuration fact.
- `tree_value`: the number exactly as printed in the tree (string), or null if the tree does not cite it.
- The merger, not the coders, computes `display` and `match`.

## 2. Ids (lowercase, dotted, paper terms only; never a banned alias)
`<scope>.<structure>.<dataset-or-variant ...>.<cell>.<metric>`; free-form ids for facts are fine
(`bench.items.yesno`, `config.lora.rank`), as long as they use no banned string (Section 4).
- structures: `yesno`, `choice`, `score`
- datasets: `nextqa` (NExT-QA test), `pt` (Perception Test multiple choice, transfer), `videocon`, `lsvq`,
  `nextqa_counts`, `pt_counts`, `pt_counts_lodo` (leave-one-dataset-out, Perception Test held out), `bench`
  (the 500-clip benchmark)
- variants: `direct` (raw readout), `temp1` (1-Temp, full-train, the stored reference temperature), `headA`, `headD`,
  `kllora`, `mtemp1` (matched 1-Temp, KL-LoRA's softmax form, same split), `mheadD` (matched Head D, same split),
  `pvtemp` (per-view temperature, supplement only), `softtemp1` (Score only: categorical softmax temperature, if that
  object exists), `fulltemp1` (new: 1-Temp fitted on 16-frame full views only), `const` (oracle constant guess)
- cells, benchmark: `f30`, `f16`, `f8`, `f4`, `f0`, `pool016` (the four trained rungs pooled), `poolall` (all five
  rungs), `worst016` (worst rung over the four trained rungs), `worstall`
- cells, public: `grid` (the pooled 10-view number exactly as the stored tables define their pooled part; say how in
  `recipe`), `f16`, `f8`, `f4`, `f0` (16-frame full / 8-frame full / 4-frame full / no-frame views), others as needed
- metrics: `log_loss`, `ece` (the unified equal-width ECE), `ece_em` (equal-mass), `bias` (mean confidence minus
  accuracy), `mean_conf`, `accuracy`, `brier`, `auroc`, `mae`, `spearman`, `rps`, `yes_rate`, `n_items`, `n_rows`

### 2.1 Frozen ids for table cells (do not rename)
- **Table 3 (Coder F)**, for s in {yesno, choice, score}, v in {const, direct, temp1, headA, headD, kllora}:
  `bench.<s>.<v>.pool016.{log_loss, ece, bias, accuracy}`, `bench.<s>.<v>.f30.{log_loss, ece, accuracy}`,
  `bench.<s>.<v>.worst016.ece`; plus `bench.yesno.<v>.pool016.{auroc, yes_rate}`,
  `bench.score.<v>.pool016.{spearman, mae}`. For `const`: log_loss always; other metrics only where defined
  (e.g. its accuracy = share of the most frequent label); omit undefined ones rather than inventing them.
  Also `bench.<s>.mheadD.pool016.log_loss` (the pre-registered same-split control).
- **Table 2 (Coder P)**, Block A, for (s, d) in {(choice, nextqa), (choice, pt), (yesno, nextqa), (yesno, videocon),
  (score, lsvq), (score, nextqa_counts), (score, pt_counts), (score, pt_counts_lodo)} and v in {const, direct, temp1,
  headA, headD}: `pub.<s>.<d>.<v>.grid.{log_loss, ece}`; Block B, for the same (s, d) minus `pt_counts_lodo` and v in
  {mtemp1, mheadD, kllora}: `pub.<s>.<d>.<v>.grid.{log_loss, ece}`.
- **Table 1 (Coder P)**: ids `split.<regime>.<structure>.<part>.{videos, items}` with regimes `fulltrain`,
  `kllora`, `matched`, `bench` and parts `fit`, `rescale`, `test_id`, `test_ood`, `holdout`; Coder F supplies
  `bench.clips`, `bench.items.{yesno, choice, score, all}`.

## 3. Paper vocabulary (code alias -> paper term)
raw / Route 1 / readout -> **direct readout**; T_global -> **1-Temp**; T_view -> **per-view temperature**; A_s3 ->
**Head A** (sampling-aware); D_s3 -> **Head D** (state-aware); E2_s3 / LoRA -> **KL-LoRA**; ctrl_D_s3 / control D_s3 ->
**matched Head D**; "readout+T" / control temperature -> **matched 1-Temp**; step 3 -> **held-out validation
rescaling**; Noul -> **Yes/No**; full_d -> **16-frame full view** (16f); full_m -> 8f; full_s -> 4f; none -> 0f;
v30 -> 30f; left_d/right_d -> left/right half, dense; win4 -> **4-frame hit/miss windows**; LODO-S3 ->
**leave-one-dataset-out (Perception Test held out)**; Exp 1 -> frozen post-hoc heads; Exp 2 -> KL-LoRA; film15 ->
**the 500-clip benchmark**.

## 4. Banned strings (lint fails on these in any .tex file, comments included, and in `paper_term`/`id`)
`Experiment 1`, `Experiment 2`, `Exp 1`, `Exp 2`, `Milestone`, `Route 1/2/3`, `Noul`, `VCDM`, `Step 3`, `step 3`,
`readout+T`, `win4`, `full_d`, `full_m`, `full_s`, `LODO-S3`, `T_view`, `T_global`, `L_s3`, `Lc_s3`, `A_s3`, `D_s3`,
`E2_s3`, `ctrl_D_s3`, `film15`, `credence`, `bounded evidential probability`, `Empirical Certainty`,
`Epistemic Risk`. Warn-only: the forbidden verbs (forces, blocks, solves, prevents, ensures, proves, confirms,
leverages, utilizes) and diversity words (Vendi, Stirling, eigenvalue, D_1, VS_1) outside `sec/4_2_selection.tex`.

## 5. Display and match rules (implemented once, in the merger)
- metrics 3 decimals ("0.808"); signed differences with sign and 3 decimals ("+0.016", "-0.021"); shares as percent
  with 1 decimal plus the count ("53.1 % (256/482)"); counts with thousands separators ("2,949"); temperatures 2
  decimals.
- match: round the value to the tree's printed precision; equal -> `match`, else `changed`; no tree value -> `new`;
  no artifact -> `unsourced`. A percentage in the tree is compared as a percent. The merger lists every `changed`
  and `unsourced` entry at the top of VERIFIED_NUMBERS.md.

## 6. Output files
- Coder F: `out/bench_numbers.json`, `out/fullclip_temp_numbers.json`, plus readable tables
  `out/bench_checks_report.md` and `out/fullclip_temp_report.md`; logs in `logs/`.
- Coder P: `out/public_numbers.json`, `out/config_numbers.json`, `out/selection_numbers.json`,
  `out/public_report.md`; the merger `build_verified_numbers.py` (reads every `out/*_numbers.json`, refuses duplicate
  ids, writes `out/VERIFIED_NUMBERS.json` and `paper/VERIFIED_NUMBERS.md`); `make_tables.py` (reads only
  `out/VERIFIED_NUMBERS.json`, writes `paper/latex/tables/tab1_splits.tex`, `tab2_public.tex`,
  `tab3_benchmark.tex`; a missing id renders as `--` and is listed on stderr); `check_terms.py` (Section 4; exit 1 on a
  banned string).
- `run_all.sh`: runs every script in order via srun and then the merger, tables and lint; exits non-zero on any failure.
