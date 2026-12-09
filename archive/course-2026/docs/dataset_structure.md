# Dataset Structure — Cognitive Load Arc via TRIBE v2
*PJATK — PUM (Machine Learning) Course Project | Finalized: 2026-06-21*

> **See also:**
> - `dataiku_pipeline.md` — everything inside Dataiku: recipe sequence, feature engineering, model training, session history
> - `PROJECT_LIFECYCLE.md` — full project history and decision rationale
> - `PROJECT_RESULTS.md` — final model results, SHAP findings, presentation framing

---

## Task Summary

**Type:** Regression
**Target:** `multimodal_label` — per-second float combining GPT-2 perplexity (semantic novelty) and visual complexity (frame entropy + edge density + optical flow), both within-lecture z-scored before combining at equal weights (0.5 / 0.5).
**Granularity:** One row per second of video (1 Hz, matching TRIBE v2 output)
**Final dataset size:** 770,241 rows total — 671,543 train / 98,698 test
**Lectures:** 238 total — 200 train / 38 test, across 17 YouTube sources

---

## Data Collection

**Source:** YouTube lectures across 3 difficulty bands, downloaded via `yt-dlp` with automated Chrome cookie extraction.

| Band | Example sources | Role |
|---|---|---|
| LOW | TED-Ed, Kurzgesagt, Crash Course History/Biology | Simple content, short videos |
| MEDIUM | 3Blue1Brown, Veritasium, Khan Academy, MIT 6.00SC | Intermediate content |
| HIGH | MIT 6.006, MIT 8.01, Yale PHIL 176, MIT 18.06 | Dense academic lectures |

**Pipeline:**
1. `scripts/download_lectures.py` — downloads MP4 + generates Whisper TSV transcript, uploads both to HuggingFace `AndriiMazurchuk/PUM-clips`
2. `pipeline.ipynb` (Google Colab, T4 GPU) — runs TRIBE v2 inference, extracts ROI activations, produces `cognitive_load_dataset_full.csv`
3. `scripts/compute_nlp_scores.py`, `compute_gpt2_perplexity.py`, `compute_visual_complexity.py` — produce score CSVs, uploaded to `AndriiMazurchuk/TribeV2-Lectures`

**Counts at each stage:**
- 324 lectures downloaded and transcribed
- 238 lectures successfully processed by TRIBE v2 and retained in the final model dataset (remainder of 324: corrupted MP4s, Colab timeouts, missing audio)
- 238 lectures in final model dataset (200 train / 38 test, band-stratified GroupShuffleSplit)

---

## Source Files

Four CSVs are produced externally and imported into Dataiku:

### `cognitive_load_dataset_full.csv`
Produced by TRIBE v2 inference in `pipeline.ipynb`. One row per second.

```
lecture_id | second | lecture_minute | second_normalized | duration_s |
nlp_float_label | band | topic |
speech_rate_wpm | speech_density | mean_pause_s | ttr | rare_word_rate |
mPFC_activation | dlPFC_activation | broca_activation | stg_activation |
dmn_activation | insula_activation | global_activation |
broca_dmn_ratio | lang_cog_ratio | composite_load
```

### `nlp_scores.csv`
Produced by `scripts/compute_nlp_scores.py`. One row per second.
```
lecture_id | second | nlp_windowed
```

### `visual_scores.csv`
Produced by `scripts/compute_visual_complexity.py`. One row per second, one frame extracted per second.
```
lecture_id | second | entropy | edge_density | optical_flow
```

### `gpt2_scores.csv`
Produced by `scripts/compute_gpt2_perplexity.py`. One row per second.
```
lecture_id | second | gpt2_perplexity
```

---

## Column Reference

### Identity / Metadata

| Column | Description |
|---|---|
| `lecture_id` | Unique identifier for the lecture. Groups all per-second rows for the same video. Critical for lecture-level train/test splitting. |
| `second` | Absolute time index in seconds, starting at **3** (first 3 seconds trimmed — TRIBE warmup artifact). |
| `lecture_minute` | `second // 60`. Primary axis for arc visualization. |
| `second_normalized` | Position within lecture normalized to [0, 1], independent of total duration. **Model feature.** |
| `duration_s` | Total lecture duration in seconds. Dropped from model — acts as a proxy for difficulty band (longer = MIT/Yale = harder), which inflates R² without genuine predictive signal. |
| `topic` | Source description (e.g. `"MIT 6.006 Algorithms"`). EDA only, not a model feature. |
| `band` | LOW / MEDIUM / HIGH — derived from `nlp_float_label`. Used for stratified train/test split only, not a model feature. |

### Regression Target

| Column | Description |
|---|---|
| `multimodal_label` | **Regression target.** Per-second composite: `0.5 × gpt2_perplexity_z + 0.5 × visual_complexity_z`. Both components within-lecture z-scored before combining. Built in Dataiku Prepare recipe, not imported as a file. |

### Text Complexity Features

| Column | Description |
|---|---|
| `nlp_windowed` | Flesch-Kincaid grade level over a 60-second trailing transcript window, updated per second. Captures text surface readability. **Model feature.** |
| `nlp_float_label` | Lecture-level FK grade average (one constant per lecture). Demoted from the original regression target — now a model feature providing lecture-level difficulty context. |
| `gpt2_perplexity` | GPT-2 cross-entropy perplexity over a 60-second trailing window. Captures conceptual novelty. **Not a model feature** — it is a component of `multimodal_label` (circular). |

### Visual Complexity Features

| Column | Description |
|---|---|
| `entropy` | Shannon entropy of the grayscale frame histogram. High = dense visual content (equations, diagrams). |
| `edge_density` | Fraction of pixels classified as edges (Canny). High = structural complexity on screen. |
| `optical_flow` | Mean optical flow magnitude between consecutive frames. High = fast animation or slide transitions. |

All three are **not model features** — they are components of `visual_complexity_z` → `multimodal_label` (circular). They appear in the dataset as intermediate columns, deleted in the Dataiku Filter recipe before model training.

### Speech Style Features

| Column | Description |
|---|---|
| `speech_rate_wpm` | Words per minute for the full lecture. |
| `speech_density` | Fraction of total duration that is speech vs. silence. |
| `mean_pause_s` | Mean inter-word/inter-sentence pause duration. |
| `ttr` | Type-token ratio: unique words / total words. Proxy for vocabulary diversity. |
| `rare_word_rate` | Fraction of words outside a ~3,000-word common vocabulary. Proxy for jargon density. |

All five are per-lecture constants (same value for every second in the same lecture). Present in the pipeline but absent from the final SESSION5 model configuration — dropped during feature selection after low SHAP contribution.

### TRIBE v2 ROI Features

TRIBE v2 outputs a `[T, 20484]` float32 matrix per lecture — 20,484 cortical surface vertices on the fsaverage5 mesh, one row per second. Atlas: Destrieux (nilearn `fetch_atlas_surf_destrieux`), nearest-neighbor resampled to fsaverage5. Each ROI feature is the mean activation across all vertices assigned to that region.

In the model, these are used as within-lecture z-scores (`{col}_z`), computed in the Dataiku Window recipe partitioned by `lecture_id`.

| Column | Brain Region | Plain English | Direction Under High Load |
|---|---|---|---|
| `mPFC_activation` | Medial prefrontal cortex | Executive office — planning, decision-making, managing mental effort | Increases |
| `dlPFC_activation` | Dorsolateral prefrontal cortex | Working memory — keeps information active while processing | Increases |
| `broca_activation` | Broca's area / IFG | Language processing engine — parses complex sentence structures and technical vocabulary | Increases |
| `stg_activation` | Superior temporal gyrus | Speech comprehension — decodes spoken language in real time | Increases |
| `dmn_activation` | Default mode network | Mind-wandering network — suppressed under cognitive load (inverse signal) | Decreases |
| `insula_activation` | Insula | Salience detector — rises when content is challenging or novel | Increases |
| `global_activation` | Whole cortex | Mean across all 20,484 vertices — global engagement baseline | Baseline |

### Dropped Engineered Columns

| Column | Formula | Why Dropped |
|---|---|---|
| `broca_dmn_ratio` | `broca / (dmn + ε)` | Near-zero correlation with target in EDA |
| `lang_cog_ratio` | `(broca + stg) / (mPFC + dlPFC + ε)` | Same — ratios of low-signal features add noise |
| `composite_load` | `(mPFC + dlPFC + broca + stg + insula - dmn) / 6` | Derived from model input features — circular. Kept as a validation column only: if model predictions correlate with it post-training, the model independently rediscovered neuroscience theory. |

---

## Normalization

Within-lecture z-scoring is done in Dataiku's Window recipe, partitioned by `lecture_id`, before the train/test split. This is not a sklearn scaler — it is a Dataiku formula recipe that computes mean and stddev per lecture group and applies them row-by-row.

```
{col}_z = ({col} - {col}_avg) / if({col}_stddev > 0.000001, {col}_stddev, 1)
```

The epsilon guard (`> 0.000001`) prevents division by zero for lectures where a signal has no variance (e.g. a static slide producing constant entropy).

---

## Trimming Rule

First 3 seconds of every lecture's TRIBE output are discarded. TRIBE v2 uses a ~100-second context window — at the start of each input, the model has seen too little context and predictions are lower quality. `second` starts at 3.

---

## Train / Test Split

Split at the lecture level, not the row level. All seconds of the same lecture must appear in the same split — row-level splitting causes severe data leakage (the model exploits shared lecture-level activation patterns).

**Method:** `GroupShuffleSplit` on `lecture_id`, stratified by `band`, applied externally. Results encoded as two Dataiku datasets (`lecture_train_filtered`, `lecture_test_filtered`) containing the lecture_id lists. Final dataset is produced by joining the full prepared dataset with each list — clean, guaranteed lecture-level separation.

**Final split:**

| Split | Lectures | Rows |
|---|---|---|
| Train | 200 | 671,543 |
| Test | 38 | 98,698 |
| **Total** | **238** | **770,241** |

Band balancing was applied during split construction — some lectures were dropped to prevent the HIGH band (longest lectures, most rows) from dominating the training set. The effective row count reflects this.

---

## Phase 0 Sanity Check — Historical

Completed early in the project to verify the TRIBE pipeline was producing meaningful signal before scaling up.

Pair: LOW = `03_009_bO7FQsCcbD8` (Crash Course US History) vs MEDIUM = `06_014_PFDu9oVAE-g` (3Blue1Brown Eigenvectors).

| Check | Result | Note |
|---|---|---|
| `broca_activation` MEDIUM > LOW | PASS | Language processing higher for math content |
| `stg_activation` MEDIUM > LOW | FAIL | Speech rate confound — 3B1B is slow and deliberate |
| `dmn_activation` MEDIUM < LOW | FAIL | Narrative engagement in history content keeps DMN active |
| `composite_load` MEDIUM > LOW | PASS | Overall signal direction correct |

**Conclusion:** Pipeline is correct. STG and DMN failures are content-type artifacts, not bugs. STG is controlled by speech style features in the model. SHAP confirmed STG has low importance in the final model, consistent with the confound identified here.

---

## What Was Considered and Rejected

### 60-second clips as the dataset unit
Originally planned: 136 clips × 60s from 17 playlists. Rejected: no temporal structure within a clip, label is a constant per source (model learns source identity, not cognitive load), output is a single difficulty score not an arc.

### 1–9 integer difficulty labels
First label design. Rejected: model predicts a fixed integer per source and has no incentive to learn within-lecture variation. All MIT lectures = 8, all TED-Ed = 2 — the model is classifying source, not measuring cognitive load.

### `nlp_float_label` as regression target
Second label. Text-only, ignores TRIBE's visual encoding. Model would fit language-correlated activations and treat visual signals as noise.

### `composite_load` as regression target
Derived from the same ROI features used as model input. Trivially circular — the model would learn to predict a linear combination of its own inputs.

### Predicting NLP score via lecture-level activation means
An intermediate experiment in Dataiku: grouped dataset by `lecture_id`, computed mean + stddev per activation, predicted the lecture-level NLP score. The model found a correlation with word count. After removing word count: near-zero or negative R². Confirmed that lecture-level aggregation strips out the temporal variation that carries the cognitive load signal. Led directly to the per-second multimodal target design.

### Raw 20,484-vertex columns
Technically possible but produces a CSV with 20,484+ feature columns. Not viable in Dataiku. ROI averaging to 7 features preserves the neuroscientifically meaningful signal.

### `duration_s` as a model feature
Present in SESSION3, removed in SESSION4. Acts as a proxy for difficulty band — longer lectures are systematically from harder sources (MIT, Yale). R² inflated to 0.818 in SESSION3 partly because of this. Removed permanently.
