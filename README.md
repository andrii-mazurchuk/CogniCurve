# CogniCurve

Predicting the difficulty arc of a lecture from a brain-encoding model's response to its audio.

CogniCurve runs Meta's [TRIBE v2](https://huggingface.co/facebook/tribev2) on a lecture's audio
to predict cortical activity second by second, and trains a model that maps that predicted brain
response to a **difficulty arc**: a curve over lecture time showing where the material gets harder
and where it eases off. No scanner and no participants: the "brain" is TRIBE's prediction.

This repository is the code-only rebuild of a university project (PJATK, Machine Learning, 2026)
that originally ran its modelling in Dataiku DSS. The rebuild reproduces the original numbers
exactly, documents what was wrong with them, and replaces them with an honest evaluation.

![Final model on held-out test lectures](results/figures/final_test_arcs.png)
*Final model on held-out lectures. Black: actual arc. Dashed red: model. Grey: a baseline that
only knows the position in the lecture. Each panel title shows the correlation of the model (r)
and of the baseline (t).*

---

## Results

**What is predicted.** The target is a proxy for language difficulty: GPT-2 perplexity of the
last 60 seconds of transcript, z-scored within each lecture. The original project's label averaged
this with a visual-complexity score; the brain features track the two halves in opposite
directions, so the average cancels most of the signal (see [findings](#what-the-rebuild-found)).

**How it is scored.** The claim is about the *shape* of the arc, not exact values, so the main
metric is the Pearson r between the predicted and the actual arc of each held-out lecture, both
smoothed with a 5-minute moving average, summarised as the median over lectures. Every number
is compared with a time-only baseline, because position in the lecture alone already predicts part
of the arc.

### Final model, held-out test set (62 lectures, 26 of them 30 min or longer)

| Model | Long lectures: median arc r | Time-only | Beats time-only, per lecture | All lectures: median arc r | Per-second R² |
|---|---|---|---|---|---|
| **Final:** GPT-2 target, 20 PCs of 148 brain parcels | **0.237** | 0.140 | **65%** | 0.273 | 0.001 |
| Report-style: combined label, report's 9 features | 0.171 | 0.155 | 65% | 0.263 | 0.029 |

Repeated cross-validation over all 312 lectures (5 folds × 3 repeats) gives the same picture:
0.255 ± 0.006 on long lectures for the final configuration against 0.137 for time-only
([`results/cv_summary.json`](results/cv_summary.json)).

**Reading it honestly.** The model recovers part of the timing of a lecture's harder and easier
stretches, clearly better than chance (about 0.05) and better than position alone on two thirds of
long lectures. It does not recover the size of the swings, and per-second values carry essentially
no information (R² ≈ 0). Doubling the number of long lectures (82 → 137) did not raise the ceiling,
so the limit is the inputs (TRIBE run on audio only, a proxy label), not the amount of data.

**Correction (phase 2, December 2026): the GPT-2 signal is mostly speech rate.** Phase 1 never
compared against a baseline that knows how fast the lecturer speaks. In the same kind of CV at
minute resolution, words per minute plus position predicts the GPT-2 arc better than the brain
features do (median arc r 0.305 vs 0.209), and adding the brain to speech rate barely changes it
(0.310). TRIBE ran on audio only and its output largely encodes speech rate, and GPT-2 surprisal
falls when speech is fast (r −0.22). So the result above shows that the brain features carry
speech rate, not that they carry language difficulty. GPT-2 surprisal also does not track where
viewers replay the video (r ≈ 0). Phase 2 therefore moves to a different target, an open LLM
judge's per-minute difficulty rating. Replays follow it (r +0.15, the same with speech rate
removed), and the brain predicts it better than speech rate alone does (0.427 vs 0.389).
Details: [`pipeline/target_validity.py`](pipeline/target_validity.py),
[`results/target_validity.json`](results/target_validity.json).

### The original report, reproduced and corrected

| | Gradient boosting | Random forest | Ridge |
|---|---|---|---|
| Reported (Dataiku SESSION5) | 0.192 | 0.285 | 0.004 |
| Faithful replica (this repo, same rows) | 0.193 | 0.293 | 0.004 |
| Same test set without the leaked lecture | −0.183 | −0.093 | −0.009 |
| Clean split, de-duplicated | −0.113 | −0.057 | 0.001 |

Per-second R² on the test set. The reported scores come entirely from one lecture that was in
both the training and the test set; the report's showcase arc ("R² = 0.809") is that lecture.
[`results/figures/dataiku_test_arcs.png`](results/figures/dataiku_test_arcs.png) shows the
reported model's own predictions on every long test lecture.

## What the rebuild found

Matching the Python port row by row against the four Dataiku exports showed:

- **Leakage.** Lecture `13_007` was in both train and test and made up 48% of the scored test
  rows. On it the random forest scores R² 0.998; on the rest, below zero.
- **Wrong split sizes.** 154 train / 37 test lectures, not the documented 200 / 38; two train
  lectures were included twice.
- **Duplicated rows.** Every source CSV contained ~27,800 exact duplicate rows, and Dataiku's left
  joins multiplied them (one lecture grew to 48,512 rows).
- **Expanding z-scores.** Dataiku normalised each second against the lecture *so far*, not the
  whole lecture as documented, and in five lectures over a scrambled row order.
- **Audio-only TRIBE.** The original notebook skipped TRIBE's video encoder, so all brain features
  come from the audio track (the docs said video and audio).
- **Unscored lectures.** 28 lectures had no text label because transcript words such as "None"
  were parsed as missing values and crashed the scoring scripts.
- **Stale data.** The public copy of the main dataset had 216 lectures; Dataiku used 241.

All of it is reproducible: [`scripts/recover_faithful_split.py`](scripts/recover_faithful_split.py),
[`scripts/verify_build.py`](scripts/verify_build.py), [`pipeline/train.py`](pipeline/train.py).
The rebuild also processed the 73 lectures the original never ran through TRIBE, so the dataset
now has **314 lectures** (120 of them HIGH-difficulty, long-form).

## Pipeline

```
YouTube playlists ─ scripts/download_lectures.py ─► MP4 + Whisper transcripts (HF, private)
   │
   ├─ pipeline/tribe_inference.py   TRIBE v2, audio only → activations [seconds × 20,484 vertices]
   │     └─ 7 ROI means, 148 Destrieux parcels (pipeline/extract_features.py)
   ├─ pipeline/compute_nlp_scores.py        readability, 60 s window
   ├─ pipeline/compute_gpt2_perplexity.py   GPT-2 perplexity, 60 s window      ← target
   └─ pipeline/compute_visual_complexity.py frame entropy, edges, optical flow
   │
   ├─ pipeline/build_dataset.py   joins, within-lecture z-scores, label; --mode faithful | clean
   ├─ splits/clean.csv            lecture-level, band-stratified 80/20, one id per video
   ├─ pipeline/train.py           faithful replica of the report's models
   ├─ pipeline/experiments.py     feature / target / normalisation grid, arc metric
   ├─ pipeline/cv_eval.py         repeated grouped CV, XGBoost + GRU
   ├─ pipeline/final_model.py     final model → models/final/
   └─ pipeline/predict.py         new video → arc.csv + arc.png
```

## Use the model on a lecture

```bash
# with a GPU and tribev2 installed (see install() in pipeline/tribe_inference.py)
uv run pipeline/predict.py lecture.mp4 --out arc/

# or from TRIBE activations computed earlier (no GPU needed)
uv run pipeline/predict.py --npy activations_raw/17_002_J7DzL2_Na80.npy --out arc/
```

TRIBE takes about 5 seconds of T4 GPU time per minute of audio. Free GPUs work: the
`kaggle/` folder and [`scripts/kaggle_notebook.py`](scripts/kaggle_notebook.py) build a
Kaggle notebook that runs any pipeline script.

## Reproduce

Requirements: Python ≥ 3.10 and [uv](https://github.com/astral-sh/uv). Every script declares its
own dependencies, so `uv run <script>` is enough.

```bash
uv run scripts/fetch_data.py                       # source CSVs + Dataiku exports from Hugging Face
uv run pipeline/build_dataset.py --mode faithful   # the Dataiku flow, quirks included
uv run scripts/verify_build.py                     # diff against the Dataiku exports
uv run pipeline/train.py --datasets faithful       # reproduce 0.192 / 0.285 / 0.004
uv run pipeline/build_dataset.py --mode clean
uv run pipeline/build_dataset.py --mode clean --z whole
uv run pipeline/final_model.py                     # final model and test-set metrics
uv run scripts/export_splits.py                    # every lecture's split and fold, for inspection
```

`pipeline/cv_eval.py` and `pipeline/experiments.py` also run locally but are faster on a GPU.
[`notebooks/inspect_splits.ipynb`](notebooks/inspect_splits.ipynb) walks through the splits.

## Data and licences

- **Code:** MIT ([LICENSE](LICENSE)).
- **TRIBE v2** weights are licensed [CC BY-NC 4.0](https://huggingface.co/facebook/tribev2):
  running it, and the activations it produces, are for non-commercial use.
- **Lecture videos** come from public YouTube playlists ([`playlists.yaml`](playlists.yaml)) and
  are not redistributed. Derived data (activations, scores, features) is on Hugging Face:
  [`AndriiMazurchuk/TribeV2-Lectures`](https://huggingface.co/datasets/AndriiMazurchuk/TribeV2-Lectures).

## Limitations

- The target is a **proxy**: GPT-2 surprisal of the transcript, not measured cognitive load, and
  TRIBE's output is a model's prediction of brain activity, not a recording. Its brain signal is
  largely speech rate (see the correction under Results).
- Band labels (LOW / MEDIUM / HIGH) are assigned per playlist, and long lectures come from five
  courses; splits are grouped by lecture, not by course, so the same lecturer can appear on both
  sides.
- Whisper transcription still lives only in the original notebook
  ([`archive/course-2026/pipeline.ipynb`](archive/course-2026/pipeline.ipynb)); transcripts for the
  314 lectures exist, but rebuilding the dataset from new videos needs that step ported.
  `predict.py` does not need transcripts.
- [`archive/course-2026/`](archive/course-2026/) holds the course report, presentation and docs as
  submitted. They contain the leaked results; where they disagree with this README, the README is
  correct.

---

*Originally a PJATK Machine Learning (PUM) course project, 2026. Rebuilt as code in December 2026.*
