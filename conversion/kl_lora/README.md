# kl_lora/

Purpose: train KL-LoRA, a hand-written LoRA (`lora.py`, no peft) on the language model of Tarsier2-7B, with proper
scoring losses on Yes/No, Choice and Score/Count items plus a masked forward-KL anchor to the same model with every
LoRA branch off; select one checkpoint on a validation panel; evaluate it with LoRA on.

Archived as run; paths are relative to the original project layout. File names keep their original internal suffix;
each pattern below matches exactly one file.

Run order
1. `build_items_*.py` builds the video split and the item and role files (CPU).
2. `gate_*.py` is the first GPU job (checks G1-G4: the LoRA starts as the identity, the LoRA-off readout reproduces
   the stored frozen readout, 120 training steps run, the projected GPU-hours fit); training starts only if all pass.
3. `train_*.py --run <name>` trains (GPU, resumable; `model_*.py` loads the model and attaches the LoRA).
4. `eval_rows_*.py` runs the final forward passes with the selected checkpoint (GPU, two shards).
5. `control/same_split_control.py` fits the same-split frozen control on stored frozen-model rows (CPU).
6. `eval/eval_*.py` scores everything and applies the frozen decision rules of `eval/verdicts.py` (CPU);
   `control/*_common.py` holds the shared split, roles and metric helpers.

Inputs: NExT-QA (val videos), LSVQ and NExT-QA count items, the Tarsier2-7B weights and code, and the item, view and
readout modules of `../frozen_heads/`. Outputs: checkpoints (the released adapter is the row-17,500 checkpoint, see
the Model Zoo in the top-level README), per-row probabilities and result JSONs.

Specification: `SPEC_*.md` + `.sha256` and `EXPECTATIONS_*.md` + `.sha256` (frozen before the first GPU run;
the expectations verbatim) and `ERRATA_*.md` (dated errata). In this public copy the 2 absolute cluster paths in
`SPEC_EXP2.md` are shortened to `<data root>/...` (no other change to it), so it no longer matches `SPEC_EXP2.sha256`,
which is the hash of the file as frozen before the first GPU run.

Edited in this copy (no logic change): `control/*_common.py` reads its CSV root from `VLM2VDM_ROOT` (default `.`).
