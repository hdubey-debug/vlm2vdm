<div align="center">

<img src="assets/brand/mint-logo.png" alt="MINT Lab logo" width="170">

# VLM2VDM

**Evidence-conditional calibration that turns a video-language model into a video decision model.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-106f2f?style=flat-square&labelColor=222222)](https://hdubey-debug.github.io/vlm2vdm/)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hdubey-debug/vlm2vdm/blob/main/notebooks/vlm2vdm_quickstart.ipynb)
[![Model Zoo v0.1.0](https://img.shields.io/badge/Model%20Zoo-v0.1.0-106f2f?style=flat-square&labelColor=222222)](https://github.com/hdubey-debug/vlm2vdm/releases/tag/v0.1.0)
[![License: MIT code, CC BY 4.0 annotations](https://img.shields.io/badge/License-MIT%20code%20%C2%B7%20CC%20BY%204.0%20annotations-106f2f?style=flat-square&labelColor=222222)](#license)

Harsh Dubey · MINT Lab (Multimodal Intelligence Lab), South Dakota State University

</div>

**VLM2VDM: Evidence-Conditional Calibration for Converting Video-Language Models into Decision Models**

A video-language model's answer tokens are not decisions yet: their probabilities need calibration, and the calibration has to hold as the evidence changes, across frame budgets from 30f down to 0f.
We convert a frozen Tarsier2-7B into a video decision model for Yes/No, Choice and Score/Count questions with five methods (Direct, 1-Temp, View-Head, State-Head, KL-LoRA) and test them in-domain and on a new 500-clip film benchmark.
No method wins everywhere, so the guide below names the best method for each answer structure.

## Which method should I use?

Log loss of the best method per answer structure (lower is better; from the paper's Table 4).

| Structure | In-domain: NExT-QA test (Score/Count: NExT-QA counts) | Out-of-domain: 500-clip benchmark, pooled 0f, 4f, 8f, 16f |
|---|---|---|
| Choice | **KL-LoRA** 0.700 (next: View-Head 0.745) | **View-Head, State-Head, KL-LoRA**, tied at 1.046 |
| Yes/No | **KL-LoRA** 0.402, by point estimate only (next: State-Head 0.417) | **1-Temp** 0.672, by point estimate only (next: State-Head 0.681, KL-LoRA 0.682) |
| Score/Count | **KL-LoRA** 0.829 (next: State-Head 0.970) | **No method** beats the constant guess (1.265, post hoc); least bad: 1-Temp 1.435 |

- In-domain numbers are pooled over the 10 training views. No confidence intervals are stored for them, so every in-domain pick is by point estimate.
- Out-of-domain Yes/No: 1-Temp's 95 % CI [0.660, 0.686] overlaps State-Head's [0.670, 0.692] and KL-LoRA's [0.670, 0.694], and no paired test is stored, so its lead is by point estimate only.
- Out-of-domain Choice: the three tied methods have 95 % CIs [1.016, 1.075] (View-Head), [1.019, 1.071] (State-Head) and [1.016, 1.073] (KL-LoRA).
- The constant guess is an oracle reference: it predicts the test rows' own label shares.

<details>
<summary>All five methods and the constant guess (log loss)</summary>

| Method | Yes/No, in | Choice, in | Score/Count, in | Yes/No, out | Choice, out | Score/Count, out |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 0.690 | 1.321 | 1.459 | 0.892 | 1.605 | 1.834 |
| 1-Temp | 0.523 | 0.808 | 1.206 | **0.672** | 1.104 | **1.435** |
| View-Head | 0.474 | 0.745 | 1.115 | 0.703 | **1.046** | 1.605 |
| State-Head | 0.417 | 0.746 | 0.970 | 0.681 | **1.046** | 2.194 |
| KL-LoRA | **0.402** | **0.700** | **0.829** | 0.682 | **1.046** | 2.253 |
| Constant guess (oracle, post hoc) | 0.693 | 1.607 | 1.324 | 0.693 | 1.386 | 1.265 |

In = NExT-QA test, pooled over the 10 training views (Score/Count: NExT-QA counts). Out = the 500-clip benchmark, pooled over 0f, 4f, 8f and 16f.

Bold marks the lowest method value per column (ties at display precision are all bold). Every result number in this README comes from [`verification/VERIFIED_NUMBERS.md`](verification/VERIFIED_NUMBERS.md).

</details>

## Methods and colours

| Method | What it does |
|---|---|
| ![Direct](https://img.shields.io/badge/Direct-%23222222-222222?style=flat-square) | The model's own candidate-token probabilities, unchanged. |
| ![1-Temp](https://img.shields.io/badge/1--Temp-%23009E73-009E73?style=flat-square) | One temperature per answer structure. |
| ![View-Head](https://img.shields.io/badge/View--Head-%2356B4E9-56B4E9?style=flat-square) | Sampling-aware head: the readout plus four view facts (frame count, covered share of the clip, mean gap between frames, zero-frame flag). |
| ![State-Head](https://img.shields.io/badge/State--Head-%230072B2-0072B2?style=flat-square) | State-aware head: the readout plus a compressed hidden state of the model. |
| ![KL-LoRA](https://img.shields.io/badge/KL--LoRA-%23D55E00-D55E00?style=flat-square) | LoRA fine-tuning with proper scoring losses and a KL anchor to the frozen model. |

Both learned heads (View-Head, State-Head) end with one rescaling fitted on held-out validation rows. Method colours are Okabe-Ito; ![Evidence span](https://img.shields.io/badge/Evidence%20span-%23c1a00a-c1a00a?style=flat-square) marks the evidence span, the stretch of a clip that holds the evidence for the answer.

## Quickstart

```bash
git clone https://github.com/hdubey-debug/vlm2vdm && cd vlm2vdm && pip install -e .
```

```python
from vlm2vdm import zoo, metrics
zoo_dir = zoo.download_zoo()                  # fetches the Release v0.1.0 assets and checks their SHA-256
preds = zoo.load_preds("choice", zoo_dir)     # also "yesno" and "score"
print(metrics.log_loss(preds.probs["State-Head"], preds.label))
```

`preds.frames` gives each row's frame budget (30f, 16f, 8f, 4f or 0f), so you can pool the rungs you want; the guide above pools 0f, 4f, 8f and 16f. No GPU is needed for the predictions. With a GPU and your own copy of Tarsier2-7B, `zoo.load_frozen_heads(zoo_dir)` returns the fitted calibrators and `zoo.apply_kllora(model, path)` attaches the KL-LoRA adapter. Or run everything in the [Colab notebook](https://colab.research.google.com/github/hdubey-debug/vlm2vdm/blob/main/notebooks/vlm2vdm_quickstart.ipynb), or browse the results in the [live demo](https://hdubey-debug.github.io/vlm2vdm/).

## Model Zoo (Release v0.1.0)

| File | Contents | Size | SHA-256 (first 16) |
|---|---|---|---|
| [`kllora_row17500_bf16.safetensors`](https://github.com/hdubey-debug/vlm2vdm/releases/download/v0.1.0/kllora_row17500_bf16.safetensors) | KL-LoRA adapter for Tarsier2-7B (bf16; LoRA weights only) | 80.8 MB | `488ee58572399e7b` |
| [`frozen_params.npz`](https://github.com/hdubey-debug/vlm2vdm/releases/download/v0.1.0/frozen_params.npz) | Frozen calibrator arrays (state maps for State-Head, matched State-Head) | 11.2 MB | `ecfb695798ccce8e` |
| [`frozen_params.json`](https://github.com/hdubey-debug/vlm2vdm/releases/download/v0.1.0/frozen_params.json) | Frozen calibrator parameters (1-Temp, View-Head, State-Head, matched State-Head, KL-LoRA held-out rescaling) | 35.5 kB | `cebc6f25283f3b45` |
| [`preds_yesno.npz`](https://github.com/hdubey-debug/vlm2vdm/releases/download/v0.1.0/preds_yesno.npz) | Benchmark predictions of every method at every frame budget: Yes/No | 931.4 kB | `74353c648c75a984` |
| [`preds_choice.npz`](https://github.com/hdubey-debug/vlm2vdm/releases/download/v0.1.0/preds_choice.npz) | Benchmark predictions of every method at every frame budget: Choice | 1.6 MB | `2528dffafbd93568` |
| [`preds_score.npz`](https://github.com/hdubey-debug/vlm2vdm/releases/download/v0.1.0/preds_score.npz) | Benchmark predictions of every method at every frame budget: Score/Count | 1.3 MB | `9b5caf24f74e0949` |

`SHA256SUMS.txt` in the release holds the full hashes (`sha256sum -c SHA256SUMS.txt` checks a manual download); `zoo.download_zoo()` checks every file's SHA-256 and size against the same values, built into `vlm2vdm/zoo.py`. The adapter has LoRA rank 16 and alpha 32 and is the checkpoint selected at training row 17,500; it contains no base-model weights.

## Repository map

```text
vlm2vdm/        Python loader: Model Zoo download and SHA-256 check, predictions, metrics, frozen heads, KL-LoRA attach
tests/          Tests of the loader
notebooks/      Colab quickstart (vlm2vdm_quickstart.ipynb)
docs/           The GitHub Pages demo
benchmark/      The 500-clip benchmark: item and clip files, fetch/export/validate tool, metrics, tests
conversion/     The scripts that produced the results, archived as run: frozen_heads/, kl_lora/, eval_ladder/
verification/   VERIFIED_NUMBERS.md and the scripts that checked every number and drew every figure
assets/brand/   MINT logo (see its README for use)
pyproject.toml  Package metadata for pip install -e .
LICENSE, LICENSE-ANNOTATIONS   MIT (code) and CC BY 4.0 (benchmark annotations)
```

## The benchmark

[`benchmark/`](benchmark/) holds 4,260 items on 500 short film clips: 1,914 Yes/No, 1,507 Choice and 839 Score/Count items, with 423 clips carrying all three structures. Each item asks about one relation over time (order, roles, change, cause or count).

- **No videos are redistributed.** The files give YouTube ids and start times only; `film15 fetch` downloads the clips for you (needs yt-dlp and ffmpeg; the films and uploads belong to their rights holders).
- **Who wrote the items.** Claude Haiku 5.5 (`claude-haiku-5-5`, high effort) wrote every item from 30 stills per clip at 2 fps. A program checked them (balanced Yes/No and Choice answers, scheduled zero counts on Score/Count); no person has checked them yet, so the metadata says `validated = false`.
- `film15` is a working name and the data is a draft: items may still be corrected or removed. See [`benchmark/README.md`](benchmark/README.md) for the data format, evaluation protocol and metrics.

## AI-use disclosure

AI systems helped in three bounded parts of this work:

- **Benchmark items:** drafted by `claude-haiku-5-5` from video stills under versioned authoring briefs ([`benchmark/docs/`](benchmark/docs/)), with balance enforced by code; not yet audited by a person.
- **Code:** coding agents (`claude-opus-5-5`) implemented the data pipelines, training and evaluation runners, verification scripts and figure code from written specifications, checked by unit tests and independent zero-diff checks. This release (README, loader, notebook and demo) was also prepared with coding agents.
- **Writing and review:** AI assistants helped organise the paper, check citations against the primary papers, inspect figures and check the text against the verified numbers.

The author designed the research question, the conversion methods, the pre-registration rules and the benchmark criteria, made the empirical rulings, supervised all runs and is responsible for every claim.

## Limitations

- **One backbone.** Every result uses one 7B model, Tarsier2-7B; other video-language models are untested.
- **Unvalidated benchmark.** The items were written by a model and checked by a program, not yet by people.
- **Out of domain, Score/Count is unsolved.** No method beats the constant guess, and the Yes/No lead is by point estimate only.
- **Evidence, not just frame count.** Four-frame hit-versus-miss tests show that calibration to the number of frames only partly tracks what the frames actually show.

## Citation

```bibtex
@misc{dubey2026vlm2vdm,
  author       = {Harsh Dubey},
  title        = {{VLM2VDM}: Evidence-Conditional Calibration for Converting Video-Language Models into Decision Models},
  year         = {2026},
  howpublished = {\url{https://github.com/hdubey-debug/vlm2vdm}},
  note         = {MINT Lab, South Dakota State University}
}
```

## License

MIT for the code ([`LICENSE`](LICENSE)) and CC BY 4.0 for the benchmark annotations ([`LICENSE-ANNOTATIONS`](LICENSE-ANNOTATIONS)). Videos are not part of this repository, and the MINT logo is not covered by either licence ([`assets/brand/README.md`](assets/brand/README.md)).

## Acknowledgements

The Tarsier2-7B weights ([omni-research/Tarsier2-7b-0115](https://huggingface.co/omni-research/Tarsier2-7b-0115)) are not redistributed here; download them from the upstream release and use them under the upstream licence. Training and in-domain evaluation used NExT-QA, Perception Test, LSVQ and VideoCon, which are likewise not redistributed. The films in the benchmark belong to their rights holders. Built at the MINT Lab, South Dakota State University.
