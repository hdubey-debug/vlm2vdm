# frozen_heads/

Purpose: read Tarsier2-7B's answer probabilities for Yes/No, Choice and Score/Count items under a grid of frame
views (16f, 8f, 4f full and partial views plus 0f), save the layer-28 answer-position states, then fit the CPU
calibrators on them: 1-Temp (one temperature), View-Head (a learned head on the view record) and State-Head (a
learned head on the hidden state). Direct is the raw readout.

Archived as run; paths are relative to the original project layout.

Run order
1. `build_items.py plan` selects the items (deterministic hashes) and lists the videos to decode.
2. `decode_frames.py` writes the 16-frame cache of every video (CPU array job).
3. `build_items.py final` writes the item files.
4. `run_typed.py` runs the GPU readout over items x views in resumable shards (`readout_typed.py` holds the prompts
   and the readout, `views_grid.py` the views).
5. `gate_match.py` checks the new readout against the stored earlier-milestone scores before results are used.
6. `eval_typed.py --run <run>` fits the calibrators of `heads_typed.py` on the training rows (step 3 on
   validation rows) and scores the test and transfer sets (CPU).

Inputs: NExT-QA, Perception Test, LSVQ and VideoCon videos and annotations (downloaded separately), the Tarsier2-7B
weights and code. Outputs: item files, frame caches, per-shard readout rows and states, fitted parameters, and
result JSONs.

Specification: `SPEC.md` + `SPEC.sha256`, `EXPECTATIONS_20261128.md` + `.sha256` (frozen before the first GPU run;
the expectations verbatim), `SPEC_ERRATA.md` (dated errata) and `EXPECTATIONS_20261128_MARKED.md` (the expectations marked after the
run). In this public copy the 8 absolute cluster paths in `SPEC.md` are shortened to `<data root>/...` (no other
change to it), so it no longer matches `SPEC.sha256`, which is the hash of the file as frozen before the first GPU run.

Edited in this copy (no logic change): `decode_frames.py` and `eval_typed.py` read their data root from
`VLM2VDM_ROOT` (default `.`) instead of an absolute path.
