# CogniCurve

Predicting the difficulty arc of a lecture from a brain-encoding model's response to its audio.

CogniCurve runs Meta's [TRIBE v2](https://huggingface.co/facebook/tribev2) on a lecture's audio
to predict cortical activity second by second, and trains a model that maps that predicted brain
response to a **difficulty arc**: a curve over lecture time showing where the material gets harder
and where it eases off. No scanner and no participants: the "brain" is TRIBE's prediction.

This repository is the code-only rebuild of a university project (PJATK, Machine Learning, 2026)
that originally ran its modelling in Dataiku DSS. The rebuild reproduces the original numbers
exactly, documents what was wrong with them, and replaces them with an honest evaluation.

![Final model on frozen test lectures](results/figures/final_v2_test_arcs.png)
*Final model on frozen test lectures. Black: the judge's difficulty arc. Dashed red: the model,
from TRIBE's predicted brain response only. Grey: a baseline that knows only speech rate and
position. Each panel title shows the model's correlation (r) and the baseline's (w).*

---

## Results

**What is predicted.** How difficult each minute of a lecture is, as rated by an open LLM judge
(Qwen2.5-7B-Instruct, G-Eval-style probability-weighted 1–5 scores) on four rubric dimensions:
new material, abstraction, prerequisite load and density. The ratings are averaged and z-scored
within each lecture. This target replaced GPT-2 surprisal in phase 2 because it was the only
candidate that tracks real viewers: YouTube's "most replayed" curve rises on minutes the judge
rates harder (within-lecture r +0.15, 95% CI 0.12–0.18), and no other target did.

**How it is scored.** The claim is about the *shape* of the arc, not exact values. Per held-out
lecture, Pearson r between the predicted and actual arc, both smoothed with a 5-minute moving
average; median over lectures. Two baselines: position in the lecture alone, and position plus
**speech rate** (words per minute). TRIBE ran on audio only and its output encodes speech rate
strongly, so a brain model only counts if it beats speech rate.

### Final model, frozen test split (44 lectures of 10+ minutes, 26 of them 30+)

| Model | Long lectures: median arc r | All lectures | Long: beats words/min | Long: beats position |
|---|---|---|---|---|
| **Final:** 200 PCs of all 20,484 vertices, XGBoost | **0.394** | **0.441** | **77%** | **85%** |
| Position + words/min | 0.263 | 0.354 | | |
| Position only | 0.115 | 0.244 | | |

Repeated cross-validation over 221 lectures (5 folds × 3 repeats) gives 0.497 (all) / 0.382 (long)
against 0.389 / 0.302 for speech rate and 0.347 / 0.237 for position
([`results/vertex_final_cv.json`](results/vertex_final_cv.json)). The vertex PCA is randomised, and
the same configuration scored 0.408 on long lectures in an earlier run, so treat ±0.03 as noise.
The model was chosen by a rule fixed before the test split was scored: the higher CV long-lecture
score of XGBoost and a GRU on the same inputs (0.382 vs 0.335)
([`results/final_v2_metrics.json`](results/final_v2_metrics.json)).

**Reading it honestly.** The brain response predicts the timing of harder and easier stretches
clearly better than speech rate does, on about three in four long test lectures. It does not
predict how large the swings are, as the flat dashed lines in the figure show. The target is one
7B model's judgement; viewers follow it only weakly, and a second judge agreed with it at r 0.47
on a 10-lecture pilot. Vertices are z-scored over the whole lecture, so the model needs the full
recording.

### How phase 2 got here

- **Target validity** ([`pipeline/target_validity.py`](pipeline/target_validity.py)). At minute
  resolution, speech rate alone predicts the phase-1 GPT-2 target better than the brain features
  do (0.305 vs 0.209), and adding the brain to speech rate barely changes it. GPT-2 surprisal,
  visual complexity and readability do not track replays. The judge does, and it is the target
  the brain predicts best.
- **Full brain response** ([`pipeline/vertex_bins.py`](pipeline/vertex_bins.py),
  [`pipeline/vertex_model.py`](pipeline/vertex_model.py)). Keeping all 20,484 vertices beats the
  148-parcel average once they are compressed with PCA (paired gain +0.031, 95% CI 0.011–0.049).
  A network that learns its own projection from the raw vertices overfits and ends up level with
  speech rate ([`results/vertex_model.json`](results/vertex_model.json),
  [`results/vertex_controls.json`](results/vertex_controls.json)). Adding words/min to the brain
  features changes nothing on this target.

### Phase 1 model (superseded)

| Model | Long lectures: median arc r | Time-only | Beats time-only, per lecture | All lectures: median arc r | Per-second R² |
|---|---|---|---|---|---|
| GPT-2 target, 20 PCs of 148 brain parcels | 0.237 | 0.140 | 65% | 0.273 | 0.001 |
| Report-style: combined label, report's 9 features | 0.171 | 0.155 | 65% | 0.263 | 0.029 |

Phase 1 predicted GPT-2 surprisal per second from parcel features
([`results/final_metrics.json`](results/final_metrics.json), model in `models/final/`). It never
compared against speech rate. Phase 2 showed that this baseline explains the result: the signal
the brain features carried was speech rate, not language difficulty.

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
   ├─ pipeline/final_model.py     phase-1 model → models/final/ (superseded)
   │
   ├─ pipeline/judge_difficulty.py   LLM judge per transcript minute (Kaggle GPU)      ← target
   ├─ scripts/fetch_heatmaps.py      YouTube "most replayed" curves (validation)
   ├─ pipeline/target_validity.py    which target tracks viewers and the brain
   ├─ pipeline/vertex_bins.py        all vertices → 10 s bins (Kaggle)
   ├─ pipeline/vertex_model.py       CV of vertex models, frozen test → models/final_v2/
   └─ pipeline/predict.py            new video → arc.csv + arc.png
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
uv run pipeline/final_model.py                     # phase-1 model and test-set metrics
uv run pipeline/target_validity.py                 # phase 2: target comparison (needs judge scores)
# phase 2 on Kaggle (scripts/kaggle_notebook.py builds the notebooks):
#   judge_difficulty -> vertex_bins (CPU) -> vertex_model (GPU; final model + frozen test)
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

- The target is a **proxy**: an LLM's rating of each transcript minute, not measured cognitive
  load, and TRIBE's output is a model's prediction of brain activity, not a recording. TRIBE ran
  on audio only, so its output is dominated by speech rate; every result here is compared against
  a speech-rate baseline for that reason.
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
