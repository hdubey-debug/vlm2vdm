# film15 (working name)

**Draft 0.1.0, not yet validated.** "film15" is a working name and will change. The data is a draft
(`"validated": false` in `film15/data/metadata.json`): a further validation pass is planned, and items may still
be corrected or removed.

A benchmark of questions about **what happens over time in short film clips**. Each question is about a
15-second clip of a film scene and tests one relation over time: what happens before what, who does what,
how something changes, what causes what, or how many times something happens.

## What it is

- **Clips.** Up to 500 clips of 15 seconds from film scenes uploaded to YouTube by the Movieclips channel. A
  clip is a YouTube id plus a start second; it ends 15 seconds later (`end_s = start_s + 15`). The clips were
  chosen to be diverse. Only clips with at least one item are in the release; `film15 info` prints the counts.
- **Items.** Up to 10 per clip, of three kinds (`primitive`):
  - `noul`: a yes/no claim. Claims come in pairs that share a `pair_id`: one true (answer `yes`) and one false
    (answer `no`), where the false claim swaps the relation of the true one.
  - `choice`: a question with four options, letters `A` to `D`; one is right.
  - `score`: a question answered on a 0-4 scale described by a rubric (mostly counts, such as "how many
    times ..."; for some the true answer is 0).
- **What each item tests** (`operator`): `order`, `role`, `transition`, `causal` or `count`.
- **Where the evidence is** (`scope`): `local` items are decided by one stretch of 1 to 6 seconds
  (`evidence_span`); `global` items need several moments far apart in the clip (`key_times`, when given).
- **How the items were made.** An AI model (Claude Haiku 5.5) wrote the items from 30 frames per clip, taken at
  2 frames per second, under a written brief (three versions, below). Deterministic checks then validated every item
  (format, evidence on the frame grid, no frame numbers or clock times in the text), and code, not the model, set
  the option letters and the order of the true and false claims, so that answer positions are balanced. The brief
  asked the annotator to name people by how they look, never by character or actor name. The further validation
  pass is still to come.
- **Three versions of the brief.** The brief was revised during annotation, so each item was written under one of
  three versions: v3, v4 or v5b. v4 is v3 plus one section, "Items that need no link across cuts" (items that do
  not depend on recognising the same person in two shots), and a sentence in the procedure that points to it. v5b
  is v4 with the "fewer than 6 items" sentence reworded (write every item that meets the rules, even when only a
  few can be found) plus one section, "Include other relations than order" (it asks for `transition`, `role` and
  `causal` items as well as `order` items when the clip has them). The item field `brief_version` (`"v3"`, `"v4"`
  or `"v5b"`) says which brief an item was written under; `metadata.json` counts the items of each. The briefs are
  in `docs/`, unchanged: `docs/annotation_brief_v3.md`, `docs/annotation_brief_v4.md` and
  `docs/annotation_brief_v5b.md`. Their placeholders (`CLIP_ID`, `ZERO_REQUIRED`, `TOOLS`, `RUN_DIR`) were given
  values for each clip; the annotation tools they point to are not part of this release.

## Quick start

```bash
python -m pip install .                    # no dependencies; Python >= 3.8
film15 fetch --out media --frames          # clips and frames from YouTube; needs yt-dlp and ffmpeg
film15 export --out prompts.jsonl          # one prompt per item
```

Run your model on each line of `prompts.jsonl`, with `media/clips/<clip_id>.mp4` or the frames in
`media/frames/<clip_id>/`, write one prediction per line (format below), then:

```bash
film15 validate predictions.jsonl
film15 evaluate predictions.jsonl --out report.json
```

`film15 info` prints the counts; `python examples/baselines.py` prints the scores of a random and a majority
baseline (the chance levels). Without installing, use `python -m film15 ...` from the repository root.

## Commands

| command | what it does |
|---|---|
| `film15 info` | name, version, validation status, counts by kind, scope, relation and answer |
| `film15 export [--out FILE]` | model-ready prompts as JSONL (standard output by default) |
| `film15 fetch --out DIR [--frames] [--jobs N] [--clips ID ...]` | downloads each video once with yt-dlp, cuts `[start_s, start_s + 15)` with ffmpeg, optionally writes the 30 frames |
| `film15 validate PRED.jsonl` | checks a predictions file (exit code 1 if it has problems) |
| `film15 evaluate PRED.jsonl [--out report.json]` | prints the metrics as a table; `--out` also writes them as JSON |

Every command takes `--data-dir DIR` to use another data folder instead of the bundled one.

**fetch** writes `DIR/clips/<clip_id>.mp4` (H.264, re-encoded so the cut is exact) and, with `--frames`,
`DIR/frames/<clip_id>/frame_00.0s.jpg ... frame_14.5s.jpg`. It needs `yt-dlp` and `ffmpeg` on `PATH` (and
`ffprobe`, which comes with ffmpeg, for `--frames`); if one is missing it says how to install it and exits with
code 2. It downloads each video once (at most 720p), skips clips that are already complete, so it can be stopped
and started again, and deletes a full download once all its clips are done. A video that cannot be downloaded is
recorded in `DIR/fetch_report.json` and the other clips go on; the exit code is 1 if any clip is incomplete.
Keep yt-dlp up to date (`python -m pip install -U yt-dlp`); YouTube changes often.

## Data format

Bundled in `film15/data/`: `clips.jsonl`, `items.jsonl` (one JSON object per line) and `metadata.json` (name,
version, `validated`, build time, counts, sha256 of the two data files). In Python:

```python
import film15
clips = film15.load_clips()
items = film15.load_items()
report = film15.evaluate(predictions)    # a list of {"item_id", "answer", optional "probs"} dicts
```

**clips.jsonl**

| field | meaning |
|---|---|
| `clip_id` | clip identifier (`c001`, ...) |
| `youtube_id` | YouTube video id |
| `start_s`, `end_s` | the clip is seconds `[start_s, end_s)` of the video; `end_s = start_s + 15` |
| `film_title`, `video_title` | the film, and the title of the YouTube upload |
| `url` | `https://www.youtube.com/watch?v=<youtube_id>&t=<start_s>s` |

**items.jsonl**

| field | meaning |
|---|---|
| `item_id` | `<clip_id>-N01` (noul), `-C01` (choice), `-S01` (score), ... |
| `clip_id`, `youtube_id`, `start_s`, `end_s` | the clip the item is about |
| `primitive` | `noul`, `choice` or `score` |
| `scope` | `local` or `global` |
| `operator` | `order`, `role`, `transition`, `causal` or `count` |
| `prompt_text` | the claim (noul) or the question (choice, score) |
| `options` | choice: `{"A": ..., "B": ..., "C": ..., "D": ...}`; score: the rubric `{"0": ..., ..., "4": ...}`; noul: `null` |
| `answer` | noul: `"yes"` or `"no"`; choice: a letter; score: an integer 0-4 |
| `evidence_span` | `[t0, t1]` in seconds from the clip start: the stretch that decides a local item; `[0.0, 15.0]` for global items |
| `key_times` | for global items, moments (seconds from the clip start) the answer rests on; may be empty |
| `pair_id` | noul only: the two claims of a pair share it |
| `falsification` | for the false claim of a pair and for choice items: how the wrong claim or options change the relation |
| `annotator_comments` | the annotator's note on the evidence and its doubts (free text) |
| `annotator` | `{"model": ..., "effort": ...}` of the AI annotator |
| `brief_version` | the brief the item was written under: `"v3"`, `"v4"` or `"v5b"` (`docs/annotation_brief_<version>.md`) |
| `schema_version` | version of the item format |

Times in `evidence_span` and `key_times` are on the frame grid: 0.0, 0.5, ..., 14.5 seconds from the clip start.

**Frames.** `frame_00.0s.jpg ... frame_14.5s.jpg` (30 files): `frame_<t>s.jpg` is the frame displayed at
`start_s + t` seconds of the video, that is the last frame whose presentation time is at or before
`start_s + t`. These are the frames the items were written from (the annotators saw 1280x720 frames; a fresh
download may differ slightly in quality).

## Evaluation protocol

- **Input**: the 15-second clip, or its 30 frames at 2 fps in time order, plus the prompt; not the rest of the
  video and not the titles. The items were written from the frames alone, without sound.
- **One item at a time**: each prompt is answered on its own, without the other items of the clip. The two claims
  of a noul pair contradict each other, so seeing both would give the answer away.
- **Standard prompts**: use the text that `film15 export` writes; each row has `item_id`, `clip_id`,
  `youtube_id`, `start_s`, `end_s`, `frames` (the 30 file names), `prompt` and `answer_space`. The templates are:

  noul
  ```text
  Claim: <prompt_text>
  Is this claim true? Answer yes or no.
  ```
  choice
  ```text
  <prompt_text>
  A. <option A>
  B. <option B>
  C. <option C>
  D. <option D>
  Answer with the letter.
  ```
  score
  ```text
  <prompt_text>
  0 = <rubric 0>
  1 = <rubric 1>
  2 = <rubric 2>
  3 = <rubric 3>
  4 = <rubric 4>
  Answer with a single number from 0 to 4.
  ```
  If you change the prompts (a system message, a different wording), say so when you report results.
- **Predictions**: a JSONL file, one object per item:

  ```json
  {"item_id": "c001-N01", "answer": "yes"}
  {"item_id": "c001-C01", "answer": "B", "probs": {"A": 0.1, "B": 0.7, "C": 0.1, "D": 0.1}}
  {"item_id": "c001-S01", "answer": 2, "probs": {"0": 0.05, "1": 0.2, "2": 0.5, "3": 0.2, "4": 0.05}}
  ```

  `answer` must be in the item's answer space: `"yes"`/`"no"`, a letter `"A"`-`"D"`, or an integer 0-4 (not a
  string, not `2.0`). `probs` is optional: probabilities over the answer space (keys as text, so `"2"` for
  score), each at least 0, summing to 1 within 1e-6; answers left out count as probability 0. Other keys are
  ignored. Every `item_id` must be an item of the benchmark, and at most once.

## Metrics

`film15 evaluate` prints a table and, with `--out`, writes the same numbers as JSON.

- **Accuracy**, overall and by `primitive`, `scope` and `operator`. A missing prediction counts as wrong (the
  denominator is all items of the group); **coverage** is the share of items that have a prediction.
- **Noul pair accuracy**: a pair counts as right only when both of its claims are answered correctly.
- **Score**: exact accuracy and within-one accuracy (|answer - truth| <= 1) over all score items, missing
  predictions counting as wrong; mean absolute error (MAE) over the score items that have a prediction.
- **With `probs`** (computed over the items that carry `probs`; their number and coverage are reported):
  - **log loss**: mean of -ln p(true answer), with p floored at 1e-15;
  - **Brier score**: mean over items of the sum, over the answer space, of (p - 1[answer is true])^2; it ranges
    from 0 to 2 (for yes/no items it is twice the one-sided form (p_yes - y)^2);
  - **ECE**, expected calibration error on the top-label confidence: the top label is the most probable answer
    in `probs` (the first in answer order on ties, which may differ from `answer`), its confidence is that
    probability; 10 equal-width bins (0, 0.1], (0.1, 0.2], ..., (0.9, 1.0]; ECE = sum over bins of
    (items in bin / items) x |accuracy in bin - mean confidence in bin|;
  - **RPS**, ranked probability score, score items only: sum over k = 0..3 of (P(answer <= k) - 1[truth <= k])^2,
    divided by 4, so it ranges from 0 to 1.
  These are reported overall (log loss, Brier, ECE) and by primitive (RPS for score).

Chance levels for a uniform guess: noul 0.5, noul pairs 0.25, choice 0.25, score 0.2 (exact).
`python examples/baselines.py` scores a random and a majority baseline on the data (the majority baseline reads
the answer frequencies, so it is a reference, not a model).

## Limitations

- **Videos may disappear** from YouTube or change. `fetch` records unavailable videos in `fetch_report.json`;
  results on different subsets of clips are not directly comparable, so report coverage.
- **Draft**: the annotations have passed deterministic checks only; the planned further validation pass may
  correct or remove items, and the counts will change.
- **The annotator is an AI model** working from 30 frames per clip, so some items may be wrong or ambiguous.
  Events shorter than half a second can fall between frames; the brief asked for decisive moments that last at
  least two frames.
- **One source of film scenes** (Movieclips uploads), so the clips share its selection of films and genres.

## License

- code: MIT (`LICENSE`);
- annotations (`film15/data/`): CC BY 4.0 (`LICENSE-ANNOTATIONS`);
- videos are **not** redistributed: the benchmark gives only YouTube ids and times. The films and the uploads
  belong to their rights holders; downloading them is subject to YouTube's terms and your local law.

## Citation

To be added. Placeholder:

```bibtex
@misc{film15_draft_2026,
  title  = {film15 (working name): questions about what happens over time in 15-second film clips},
  author = {To be added},
  year   = {2026},
  note   = {Draft 0.1.0, not yet validated}
}
```

## Working name

The name is the constant `NAME` in `film15/__init__.py`, which the command line, the reports and the data build
use. To rename the benchmark, change that constant, rename the `film15/` folder, and update `pyproject.toml`
(project name, console script, and the package-data entry), the imports in `examples/` and `tests/`, and this
README.

## Tests

```bash
python -m pytest tests
```

The tests need pytest and no network; `fetch` is tested with stand-ins for yt-dlp and ffmpeg.
