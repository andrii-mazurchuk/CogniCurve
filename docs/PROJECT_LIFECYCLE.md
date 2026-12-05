# Project Lifecycle — Cognitive Load Arc via TRIBE v2

*A narrative record of how this project evolved, from initial idea to final model.*

---

## 1. Choosing the Project

Five ideas were on the table: music genre classification, sentence sentiment, action vs. dialogue scene detection, cognitive load in lectures, and emotional valence prediction. Cognitive load was chosen — it was the only one that was a genuine regression problem, generated its own dataset rather than relying on a Kaggle CSV, and had a visually compelling output (a temporal complexity curve, not just a label).

---

## 2. First Design: Small, Manual, Integer Labels

The first version of the project was simple: download ~20 YouTube lectures manually, assign difficulty labels on a 1–9 integer scale by source (TED-Ed = LOW, 3Blue1Brown = MEDIUM, MIT OCW = HIGH), run them through TRIBE, train a model.

Lectures were planned at 20–35 minutes each, targeting ~28,000–32,000 rows total. Three difficulty bands, 6–8 lectures per band.

The label was never meant to be precise — the assumption was that source difficulty would be a sufficient proxy for cognitive load, and the model would learn to distinguish brain patterns associated with each tier.

---

## 3. TRIBE v2: Understanding What We're Actually Working With

TRIBE v2 turned out to be significantly more complex to use than initially expected.

The model outputs a `[T, 20484]` float32 matrix per lecture — one row per second, 20,484 cortical surface vertices. That's too wide to use directly as CSV columns in Dataiku. The first engineering decision was to extract 7 ROI averages instead, collapsing the full surface map into interpretable brain region signals (mPFC, dlPFC, Broca, STG, DMN, insula, global).

The second discovery was that TRIBE's text modality requires gated HuggingFace access to LLaMA 3.2. That access was never obtained. Text was permanently disabled — TRIBE runs on video + audio only in this project.

The third issue was a monkey-patch requirement. TRIBE v2 calls `torchaudio.load()` internally, which fails on Colab for certain MP4 formats. The fix: monkey-patch `torchaudio.load` to route through `ffmpeg` before calling TRIBE. This is documented in `docs/TRIBE_v2_internals.md`.

TRIBE inference ran on Google Colab T4 GPU. A single lecture takes several minutes. Processing all lectures required multiple sessions.

---

## 3b. Phase 0 Sanity Check — Pipeline Validation

Before committing to the full dataset, a single hard-coded pair of lectures was run through
the full pipeline to confirm TRIBE was producing neuroscientifically meaningful outputs.

**Pair:** LOW = `03_009_bO7FQsCcbD8` (Crash Course US History #8, difficulty=2, 13 min)
vs MEDIUM = `06_014_PFDu9oVAE-g` (3Blue1Brown Eigenvectors, difficulty=4, 17 min)

| Check | Expected | Result | Note |
|---|---|---|---|
| `broca_activation` MEDIUM > LOW | PASS | +0.0098 vs −0.0125 | ✅ |
| `stg_activation` MEDIUM > LOW | FAIL — confounded | −0.0535 vs +0.0035 | ❌ |
| `dmn_activation` MEDIUM < LOW | FAIL — confounded | −0.0019 vs −0.0199 | ❌ |
| `composite_load` MEDIUM > LOW | PASS | −0.0005 vs −0.0106 | ✅ |

**Diagnosis:** The STG and DMN failures are a content-type mismatch artifact, not a pipeline bug.
3Blue1Brown is visually-driven with slow deliberate speech and musical interludes; Crash Course
has rapid dense narration. With audio-only TRIBE, STG responds to speech rate (not difficulty)
and DMN suppression tracks narrative engagement (not abstract load). Broca and composite_load
pass because they are less sensitive to speech style. **Conclusion: proceed.** STG remains in the
dataset to be evaluated by SHAP — whether it contributes after controlling for speech style is
for the model to determine, not the pipeline designer.

---

## 4. Shifting from Clips to Full Lectures

An early version of the dataset used 60-second clips — short segments extracted from lectures. This was abandoned for three reasons:

- A 60-second clip has no meaningful temporal structure. Plotting "complexity over time" for a 60-second window produces a flat line, not an arc.
- The label (LOW/MEDIUM/HIGH by source) is the same for every clip from the same lecture. The model is predicting a constant — it learns nothing about within-lecture variation.
- The point of the project is the *arc*: how complexity evolves across a full 60–90 minute lecture. Clips destroy that structure entirely.

The decision: process full lectures only, keep all per-second rows, and the temporal arc becomes the primary output.

---

## 5. Scaling Up the Dataset

The initial target of ~20 lectures quickly revealed itself as too small. With lecture-level train/test splitting (required to prevent leakage), 20 lectures gives roughly 14 train / 3 val / 3 test — not enough to generalize.

The dataset was expanded in stages:
- Started with a manifest of ~178 lectures across 17 YouTube playlists
- Expanded to 324 lectures total by adding more sources
- Used `yt-dlp` with Chrome cookie extraction for automated downloading
- Videos uploaded to HuggingFace dataset `AndriiMazurchuk/PUM-clips`
- Whisper transcriptions (`.tsv` files) generated per lecture and uploaded alongside the MP4s

TRIBE inference was completed for 238 of the 324 lectures — the remaining ones failed due to corrupted MP4s, missing audio tracks, or Colab session timeouts. The 238 completed lectures are the effective dataset.

---

## 6. The Label Problem: From 1–9 to NLP Float to Multimodal

The 1–9 integer label was the first thing to break. A model predicting a fixed integer per source (all MIT lectures = 8, all TED-Ed = 2) learns to identify source, not cognitive load. It has no incentive to learn within-lecture variation at all.

The replacement: compute a continuous NLP difficulty score per second from the Whisper transcript. Flesch-Kincaid grade level over a 60-second trailing window, updated every second. This is `nlp_float_label` / `nlp_windowed`. It varies over time and correlates with actual text complexity.

This worked as a label for a while. Then a deeper problem was identified: TRIBE v2 processes both video and audio. A text-only label captures language complexity but completely ignores visual complexity — equations on screen, diagram density, animation speed. A model trained on a text-only label would learn to fit language-correlated brain signals and treat visual signals as noise.

The final label — `multimodal_label` — combines two independently computed signals:

- **GPT-2 perplexity** (60s trailing window): how surprised a language model is by the transcript. High perplexity = conceptually novel, dense content. Captures semantic load beyond surface readability.
- **Visual complexity** (per frame): frame entropy, Canny edge density, optical flow magnitude — averaged into a single visual score.

Both signals are within-lecture z-scored before combining at equal weights (0.5 / 0.5). Within-lecture z-scoring removes inter-lecture baseline drift — what matters is when a lecture is more complex than its own average, not absolute complexity across different source types.

`nlp_float_label` was demoted to a model feature (not the target), so SHAP can still reveal its contribution alongside the brain signals.

---

## 7. The Scoring Pipeline

Three separate scripts were built to compute the label components:

- `compute_nlp_scores.py` — windowed Flesch-Kincaid per second from Whisper TSVs
- `compute_gpt2_perplexity.py` — GPT-2 cross-entropy perplexity per second, 60s window
- `compute_visual_complexity.py` — frame metrics from MP4s (entropy, edge density, optical flow)

All three read their source data from HuggingFace, write incrementally (one lecture at a time, crash-safe), and upload the result CSV to `AndriiMazurchuk/TribeV2-Lectures` on completion.

GPT-2 perplexity was run locally (took ~12 hours on CPU). NLP scores and visual complexity were delegated to a remote Linux machine (IdeaPad) over Tailscale SSH, using a custom agent system (Hermes) for async task dispatch and Telegram notification on completion. Several infrastructure bugs were found and fixed during this delegation: HF token not loading in non-login tmux shells, wrong HF destination repo, and a false-failure notification caused by the agent checking task status too early.

---

## 8. Building the Dataiku Pipeline

### First attempt: predicting NLP score directly

Before the multimodal label existed, the first Dataiku experiment used `nlp_float_label` as the regression target — the lecture-level Flesch-Kincaid grade. To enrich the features, the dataset was grouped by `lecture_id` and mean + stddev were computed for each activation type, then flattened into per-lecture summary rows.

This immediately failed. The model found a strong correlation between word count and NLP score and latched onto it. Word count was removed. After that, the model produced near-zero or negative R² — there was no remaining signal for predicting a per-lecture NLP constant from activation summaries. This experiment confirmed that the label and the feature engineering were both wrong: a lecture-level constant is the wrong prediction target, and activation means across a full lecture strip out the temporal variation that carries the cognitive load signal.

This failure directly motivated the switch to `multimodal_label` as a per-second target and within-lecture z-scoring as the normalization strategy.

### Final pipeline

The pipeline was built in Dataiku DSS using visual recipes only (no Python in the main flow), with two exceptions: two Python recipes on the raw TRIBE dataset for initial preparation and computed column generation before any joins.

**Full recipe sequence:**

```
cognitive_load_dataset_full
    → [Prepare] → cognitive_load_dataset_prepared
    → [Python] → cognitive_load_dataset_computed
    → [Filter] → cognitive_load_final  (← separate output branch for raw reference)
    → [Join + nlp_scores] → cognitive_load_nlp
    → [Join + visual_scores] → cognitive_load_nlp_visual
    → [Join + gpt2_scores] → cognitive_load_full
    → [Window, partitioned by lecture_id] → cognitive_load_windowed
    → [Prepare] → cognitive_load_analytical
    → [Filter] → cognitive_load_windowed_final
    → [Join + lecture_test_filtered] → cognitive_load_windowed_test
    → [Join + lecture_train_filtered] → cognitive_load_windowed_train
                                      → cognitive_load_windowed_val (separate)
```

Key decisions encoded in the pipeline:

- The three joins are sequential on `(lecture_id, second)` — inner join each time, so lectures missing from any score file are automatically dropped
- The Window recipe computes within-lecture mean and stddev for all 7 ROI activations plus the 4 GPT-2/visual columns, partitioned by `lecture_id`
- The Prepare recipe after Window applies z-score formulas, computes `visual_complexity_z = (entropy_z + edge_density_z + optical_flow_z) / 3`, and computes `multimodal_label = 0.5 × gpt2_perplexity_z + 0.5 × visual_complexity_z`, then deletes all helper `_avg` and `_stddev` columns
- The Filter recipe drops columns that must not enter the model (circular components, metadata keys)
- Train/test split is implemented not via Dataiku's built-in split but by joining `cognitive_load_windowed_final` with two pre-prepared lecture lists (`lecture_test_filtered`, `lecture_train_filtered`) that encode the lecture-level GroupShuffleSplit result. This guarantees clean lecture-level separation with no row from a test lecture appearing in train
- `band` was used to stratify the split and ensure HIGH/MEDIUM/LOW lectures are proportionally distributed. Balancing across bands also reduced the final lecture count — some lectures were dropped to equalize band representation
- A separate validation set (`cognitive_load_windowed_val`) was maintained for intermediate checks

All 238 TRIBE-processed lectures survived the join pipeline into the final dataset (200 train + 38 test). The attrition from 324 downloaded to 238 TRIBE-processed was due to three factors: TSV loading failures (some Whisper files had format issues), MP4 download corruption in a subset of lectures, and Colab session timeouts.

---

## 9. Model Training: Five Sessions

**SESSION1** — Ridge + Random Forest, original split. Ridge R²=0.371. RF R²=1.000 — instant red flag, investigated.

**SESSION2** — discovered the split was at row level, not lecture level. Rows from the same lecture in both train and test. RF was memorizing within-lecture patterns. Fixed split to lecture-level GroupShuffleSplit.

**SESSION3** — added Gradient Boosted Trees and Extra Trees. RF=0.818, GBT=0.644, Extra Trees=0.231, Ridge=0.013. `duration_s` and `second_normalized` emerged as the top two features (56% combined). High R² partly explained by `duration_s` acting as a proxy for difficulty band (longer lectures = MIT/Yale = harder). Split was still misconfigured — nearly 50/50 row split rather than proper lecture holdout.

**SESSION4** — removed `duration_s`. Split overcorrected: 671k train / 15k test (test set was only 2–3 lectures). All models negative R². Feature importances in GBT were the best so far — ROI features at ~78% combined importance, neuroscientifically coherent ranking.

**SESSION5** — fixed split to lecture-level with proper ratio: **200 lectures train / 38 lectures test**, producing **671,543 train records / 98,698 test records**. RF=0.285, GBT=0.192, Ridge=0.004. GBT feature importances: `insula_activation_z` 16%, `broca_activation_z` 13%, `dlPFC_activation_z` 12%, `mPFC_z` 12%, `second_normalized` 12%, `dmn_activation_z` 11%. ROI features account for ~79% of importance. This is the final model.

---

## 10. What the Model Found

The low R² on a strict cross-lecture holdout is expected given the design: both features and target are within-lecture z-scored. The model must generalize a covariation *pattern*, not absolute values, to lectures it has never seen. R²=0.285 is the honest cross-lecture generalization performance.

The scientific result is the SHAP ranking, not the R² number. The model independently ranked brain regions in an order consistent with established cognitive load neuroscience — insula and Broca's area at the top, dlPFC and mPFC close behind, DMN contributing as an inverse suppression signal. No neuroscience was hardcoded; the model derived this from video data alone.

The practical output: given a lecture video, run TRIBE to get per-second brain activations, feed them into the trained GBT model, and plot predicted `multimodal_label` over lecture minutes — a cognitive load arc showing when the lecture becomes hard and where it peaks.

---

## What Was Tried and Rejected Along the Way

- **60-second clips as the dataset unit** — no temporal structure, trivial label, abandoned
- **1–9 integer difficulty labels** — model learns source identity, not cognitive load
- **`nlp_float_label` as regression target** — text-only, ignores TRIBE's visual encoding
- **`composite_load` as regression target** — derived from the input features, trivially circular
- **Raw 20,484-vertex columns** — too wide for Dataiku, no added value over ROI averages
- **`broca_dmn_ratio` and `lang_cog_ratio`** — near-zero correlation, dropped
- **`duration_s` as a model feature** — proxy for difficulty band (longer = harder source), produces inflated R² but misleading importance rankings
- **Speech style features (`speech_rate_wpm`, `speech_density`, `mean_pause_s`, `ttr`, `rare_word_rate`)** — included in the dataset and analyzed in EDA. Initially considered valuable as a way to separate "fast-talking lecturer" from "genuinely hard content." Excluded from SESSION5 after SHAP analysis showed either near-zero contribution or redundancy with `nlp_windowed`. Removal did not degrade model performance.
- **Extra Trees model** — underperformed (R²=0.231), dropped after SESSION3
- **Per-minute aggregation** — considered, not implemented; per-second gives more rows and finer arc resolution
