# eval_ladder/

Purpose: evaluate every method on the 500-clip benchmark (`../benchmark/`) at five frame budgets (30f, 16f, 8f, 4f,
0f) with frozen parameters only; nothing is fitted on benchmark rows. Run A is frozen Tarsier2-7B (Direct, 1-Temp,
View-Head, State-Head); run B is KL-LoRA.

Archived as run; paths are relative to the original project layout.

Run order
1. `build_bench_items.py` turns the benchmark items into readout items (CPU).
2. `decode_bench_frames.py` decodes the 16- and 30-frame caches of each clip window (CPU) and checks each decoded
   clip against the reference stills the items were written from; the videos come from YouTube and are not
   redistributed.
3. `gate_frozen.py` checks that the stored calibrator parameters reproduce their stored predictions (CPU).
4. `sanity_gate.py` is one short GPU job before the shards; the shards start only if every check passes.
5. `run_bench.py --run {a,b}` runs the readout in resumable GPU shards (`views_bench.py` holds the views).
6. `eval_bench.py --run_a runs/run_a --run_b runs/run_b --out results` scores all methods with the frozen
   parameters of `frozen_heads.py` (CPU).
7. `report/supplementary_stats.py` computes the paired frame-budget differences and confidence summaries (CPU).

Inputs: the benchmark item and clip files, the clip videos (fetched by the user), the Tarsier2-7B weights and code,
the stored calibrator parameters from `../frozen_heads/` and the KL-LoRA checkpoint from `../kl_lora/`. Outputs: run
rows, per-row predictions per structure (the source of the released `preds_*.npz`), result JSONs and tables.

Specification: `INTERFACE.md` (fixed before any code or row, with dated errata).

Edited in this copy (no logic change): `decode_bench_frames.py` reads the Tarsier2 virtual-environment root from
`VLM2VDM_ROOT` (default `.`); in `build_bench_items.py` the compute-node to login-node mount mapping now comes from
`VLM2VDM_COMPUTE_PREFIX` and `VLM2VDM_LOGIN_PREFIX` (no mapping when unset; the original mapping when set to the
original prefixes).
