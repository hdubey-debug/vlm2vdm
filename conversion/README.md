# conversion/

The scripts that produced the paper's results, archived as run. Paths are relative to the original project layout,
so the scripts do not run from this folder as they are; they document exactly what was computed.

| Folder | What it produced |
|---|---|
| [`frozen_heads/`](frozen_heads/) | Frozen Tarsier2-7B readout over the frame-view grid, then the CPU calibrators fitted on it: 1-Temp, View-Head, State-Head (Direct is the uncalibrated readout). |
| [`kl_lora/`](kl_lora/) | KL-LoRA: a LoRA on the language model of Tarsier2-7B trained with proper scoring losses and a KL anchor to the frozen model. |
| [`eval_ladder/`](eval_ladder/) | The 500-clip benchmark evaluation: every method at 30f, 16f, 8f, 4f and 0f, with frozen parameters only. |

Each folder keeps its frozen specification (`SPEC*.md`, `EXPECTATIONS*.md`) and the `.sha256` files written
before the first GPU run; those files are byte-identical to the originals and still match their hashes.
Two of them, `frozen_heads/SPEC.md` and `kl_lora/SPEC_*.md`, name absolute paths of the original cluster; they are
left as they were because they are hashed.

What changed in the copies: absolute cluster paths became an environment-variable root,
`os.environ.get("VLM2VDM_ROOT", ".")`, which stands for the folder that held the datasets, the Tarsier2 code and the
virtual environment; one mount-prefix mapping became two optional variables (`eval_ladder/README.md`). No logic was
changed. Unit tests, launch scripts, logs, run outputs and checkpoints were not copied.

The code imports an earlier milestone package of the original project (the Tarsier2 readout, view and frame
helpers), which is not part of this release, and `kl_lora/` and `eval_ladder/` import `frozen_heads/` modules by the
original folder name. Tarsier2-7B itself is not redistributed.
