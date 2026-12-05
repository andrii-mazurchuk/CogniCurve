# CogniCurve — Per-Second Cognitive Load from Lecture Videos

Predicts how cognitively demanding each second of a lecture is, using Meta's
[TRIBE v2](https://github.com/facebookresearch/vjepa2) brain encoding model — no brain scanner,
no human subjects.

The output is a **cognitive load arc**: a curve over lecture time showing when content peaks
in difficulty and where it recovers.

![Cognitive Load Arc — HIGH / MEDIUM / LOW lectures](images/plot_arc_predicted_vs_actual_comparison.png)

---

## How It Works

```
YouTube playlists
    → scripts/download_lectures.py         # download MP4s → HuggingFace
    → pipeline/pipeline.ipynb              # Whisper transcription + TRIBE v2 (Colab GPU)
    → pipeline/compute_nlp_scores.py       # Flesch-Kincaid grade per second
    → pipeline/compute_gpt2_perplexity.py  # GPT-2 perplexity per second
    → pipeline/compute_visual_complexity.py # visual entropy / edge density / optical flow
    → Dataiku DSS                          # feature engineering + regression model
    → cognitive load arc
```

TRIBE v2 processes each lecture video and outputs predicted cortical surface activations
(`[T × 20484]` matrix, one row per second). Seven brain region averages (ROIs) are extracted:
mPFC, dlPFC, Broca's area, STG, DMN, insula, and global mean. These, combined with NLP
and visual complexity scores, serve as features for a Gradient Boosted Trees regression model
trained to predict a per-second `multimodal_label` (composite of GPT-2 perplexity and visual
complexity, within-lecture z-scored).

---

## Prerequisites

- Python ≥ 3.10 — scripts use [uv](https://github.com/astral-sh/uv) inline dependency
  declarations (`# /// script` blocks) so no manual installs are needed per script
- Google Colab (Pro recommended, T4 GPU) for `pipeline.ipynb`
- [Dataiku DSS](https://www.dataiku.com/) for model training
- HuggingFace account with a token that has **write** access to your target dataset repos

---

## Setup

```bash
git clone https://github.com/AndriiMazurchuk/CogniCurve
cd CogniCurve

# Set your HuggingFace token (required by all pipeline scripts)
export HF_TOKEN="hf_..."

# Optional: override which HF repos are used (defaults shown)
export HF_SOURCE_REPO="AndriiMazurchuk/PUM-clips"
export HF_OUTPUT_REPO="AndriiMazurchuk/TribeV2-Lectures"
```

---

## Step 1 — Download Lectures

Downloads lecture MP4s from YouTube playlists and uploads them directly to HuggingFace.
Resume-safe: lectures already on HF are skipped entirely.

```bash
uv run scripts/download_lectures.py
```

Edit the `PLAYLISTS` list inside the script to point at your own YouTube playlists.
Set `CLIPS_DIR` to a local scratch directory for temporary storage during upload.

**Output:** MP4 files in `HF_SOURCE_REPO`, `enriched_manifest.csv` updated.

---

## Step 2 — TRIBE v2 Inference + Whisper (Colab)

Open `pipeline/pipeline.ipynb` in Google Colab with a T4 GPU runtime.

The notebook:
1. Downloads each MP4 from `HF_SOURCE_REPO`
2. Runs Whisper (small model) → saves `.tsv` transcript per lecture back to HF
3. Runs TRIBE v2 → `[T × 20484]` activation matrix per lecture, saved as `.npy`
4. Averages activations within 7 ROIs → per-second rows
5. Assembles `cognitive_load_dataset_full.csv` and uploads to `HF_OUTPUT_REPO`

Resume-safe: lectures with an existing `.npy` on HF are skipped.

**Output:** `.npy` files + `cognitive_load_dataset_full.csv` in `HF_OUTPUT_REPO`.

---

## Step 3 — Compute Feature Scores

These three scripts are independent and can run in any order or in parallel.
Each reads from `HF_SOURCE_REPO` and writes results to `HF_OUTPUT_REPO`.
Resume-safe: already-processed lectures are skipped.

```bash
# Flesch-Kincaid grade level — 60-second trailing window from Whisper TSVs
uv run pipeline/compute_nlp_scores.py

# GPT-2 cross-entropy perplexity — 60-second trailing window (CPU; ~12h for 238 lectures)
uv run pipeline/compute_gpt2_perplexity.py

# Visual complexity: entropy, Canny edge density, optical flow — one frame per second
uv run pipeline/compute_visual_complexity.py
```

**Output:** `nlp_scores.csv`, `gpt2_scores.csv`, `visual_scores.csv` in `HF_OUTPUT_REPO`.

---

## Step 4 — Dataiku

Import `cognitive_load_dataset_full.csv` and the three score CSVs from HuggingFace into
Dataiku DSS. The full recipe sequence, feature engineering steps, and training sessions are
documented in [`docs/dataiku_pipeline.md`](docs/dataiku_pipeline.md).

---

## HuggingFace Datasets

| Dataset | Contents |
|---|---|
| [`AndriiMazurchuk/PUM-clips`](https://huggingface.co/datasets/AndriiMazurchuk/PUM-clips) | 324 lecture MP4s, Whisper TSV transcripts, `enriched_manifest.csv` |
| [`AndriiMazurchuk/TribeV2-Lectures`](https://huggingface.co/datasets/AndriiMazurchuk/TribeV2-Lectures) | TRIBE v2 `.npy` activations, score CSVs, final dataset (238 lectures) |

---

## Results

**Final model:** Gradient Boosted Trees — Dataiku DSS SESSION5
**Split:** 200 train lectures / 38 test lectures (lecture-level GroupShuffleSplit)

| Metric | Value |
|---|---|
| Test R² | 0.192 |
| Test MAE | — |
| Train lectures | 200 |
| Test lectures | 38 |

**Top SHAP features:**

| Feature | Importance | Interpretation |
|---|---|---|
| `insula_activation_z` | 16% | Salience and cognitive effort |
| `broca_activation_z` | 13% | Language processing, complex syntax |
| `dlPFC_activation_z` | 12% | Working memory, executive function |
| `mPFC_z` | 12% | Higher-order reasoning |
| `second_normalized` | 12% | Temporal accumulation of load |
| `dmn_activation_z` | 11% | Default mode suppression under load |

![SHAP Feature Importances](images/plot_13_shap_gbt.png)

Full results and interpretation: [`docs/PROJECT_RESULTS.md`](docs/PROJECT_RESULTS.md)

---

## Repository Structure

```
pipeline/
  pipeline.ipynb                   # TRIBE v2 inference — run on Colab
  compute_nlp_scores.py            # Whisper TSVs → FK grade per second
  compute_gpt2_perplexity.py       # Whisper TSVs → GPT-2 perplexity per second
  compute_visual_complexity.py     # MP4s → visual complexity per second

scripts/
  download_lectures.py             # YouTube playlists → HuggingFace
  upload_to_tribe_dataset.py       # push local artifacts to HF
  html_to_pptx.py                  # screenshot presentation.html → presentation.pptx

generators/
  generate_plots.py                # reproduce all images/ from data/ CSVs
  generate_html_presentation.py    # reproduce presentation.html from data/ CSVs
  generate_docx.py                 # reproduce FINAL_REPORT_v7.docx from docs/
  generate_arc_predicted.py        # reproduce arc comparison plots

docs/
  PROJECT_LIFECYCLE.md             # how the project evolved, all decisions
  PROJECT_RESULTS.md               # final model results and SHAP analysis
  TRIBE_v2_internals.md            # TRIBE v2 call chain, monkey-patch, ROI mapping
  dataiku_pipeline.md              # full Dataiku recipe sequence
  dataset_structure.md             # dataset schema and column definitions
  DEPENDENCIES.md                  # Colab environment setup
  FINAL_REPORT_DRAFT.md            # full written report (Markdown)

images/                            # all generated plots (30 files)
data/arc_high.json                 # best-arc lecture metadata
```

---

## Documentation Index

| Document | Description |
|---|---|
| [`docs/PROJECT_LIFECYCLE.md`](docs/PROJECT_LIFECYCLE.md) | Full project history — what was tried, what failed, why |
| [`docs/PROJECT_RESULTS.md`](docs/PROJECT_RESULTS.md) | Results, SHAP analysis, arc interpretation |
| [`docs/TRIBE_v2_internals.md`](docs/TRIBE_v2_internals.md) | TRIBE v2 internals, monkey-patch fix, ROI mapping |
| [`docs/dataiku_pipeline.md`](docs/dataiku_pipeline.md) | Dataiku recipe sequence and feature engineering |
| [`docs/dataset_structure.md`](docs/dataset_structure.md) | Column-level schema for all CSVs |
| [`docs/DEPENDENCIES.md`](docs/DEPENDENCIES.md) | Colab environment, package versions, known issues |
| [`docs/FINAL_REPORT_DRAFT.md`](docs/FINAL_REPORT_DRAFT.md) | Full written report with all charts |
| [`docs/PRESENTATION_SCRIPT.md`](docs/PRESENTATION_SCRIPT.md) | Presentation script (English) |
| [`docs/PRESENTATION_SCRIPT_PL.md`](docs/PRESENTATION_SCRIPT_PL.md) | Skrypt prezentacji (Polish) |

---

*PJATK — Machine Learning (PUM), Semester 6, 2026*
*Andrii Mazurchuk · Hubert Żukowski*
