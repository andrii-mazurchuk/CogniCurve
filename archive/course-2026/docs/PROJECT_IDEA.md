# Cognitive Load Arc Prediction via Brain Simulation — Project Concept

**Course:** PUM (Machine Learning) — PJATK semester 6  
**Task type:** Regression  
**Model:** TRIBE v2 (Meta, open-source, CC-BY-NC)

---

## The Problem

A lecture that starts simple can become cognitively overwhelming by minute 20. Students don't
know when that happens. Professors don't know where they lost their audience.

Measuring this normally requires an fMRI scanner and a controlled lab study — neither feasible
at scale. TRIBE v2 makes it possible without a scanner.

---

## What TRIBE v2 Is

A foundation model trained on 500+ hours of real fMRI data from 700+ subjects. Given any
video or audio content, it predicts how a human brain would respond — second by second.

- **Input:** video file + audio (text modality optional, currently disabled — requires gated HF approval)
- **Output:** `[T, 20484]` float32 matrix — predicted cortical activation across 20,484 surface
  points on the fsaverage5 mesh, one row per second of input
- Trained on naturalistic stimuli: podcasts, movies, lectures
- Recovers known functional landmarks: Broca's area, language network, default mode network,
  prefrontal cortex — all without any fine-tuning

---

## The Project — Cognitive Load Arc in Lectures

**What we build:** a regression model that takes predicted brain activation features from a
lecture segment and outputs `multimodal_label` — a per-second composite of GPT-2 perplexity
(conceptual novelty) and visual complexity (frame entropy, edge density, optical flow),
both within-lecture z-scored.

**What this enables:** run any lecture through TRIBE v2, feed each second's activation features
into the model, and plot a per-minute cognitive load curve over the full lecture arc. The output
is a curve that shows when the lecture becomes hard, where load peaks, and whether it recovers.

**Use case:** educational technology — help professors identify where their lecture loses the
audience; help students know which sections demand the most attention; help platforms flag
content that is cognitively overwhelming for a given audience level.

**Why it works:**  
High cognitive load → increased prefrontal cortex (mPFC/dlPFC) activity, suppressed default
mode network (DMN).  
Dense technical language → elevated language cortex (Broca, STG) activation.  
TRIBE v2 predicts both effects from video/audio content alone, second by second.

---

## The Recipe

1. Download full lectures from YouTube (20–30 min each), across difficulty bands
2. Assign difficulty labels (1–9) by source — each lecture has one label
3. Run each lecture through TRIBE v2 → get `[T, 20484]` activation matrix (T = minutes × 60)
4. Extract mean activation per brain ROI per second → one CSV row per second
5. Train regression model: ROI features → difficulty score
6. At inference on a new lecture: predict difficulty per second → plot the arc over time

**The temporal output** is what distinguishes this from simple content classification.
The model learns what "cognitively hard" activation looks like. Applied second-by-second
to a full 30-minute lecture, it produces a complexity curve — not a single number.

---

## Brain Regions Used as Features

| Feature | Region | What it signals |
|---|---|---|
| `mPFC_activation` | Medial prefrontal cortex | Executive function, cognitive control |
| `dlPFC_activation` | Dorsolateral prefrontal cortex | Working memory load |
| `broca_activation` | Broca's area / IFG | Language processing effort |
| `stg_activation` | Superior temporal gyrus | Speech/language comprehension |
| `dmn_activation` | Default mode network | Suppressed under high load (inverse signal) |
| `insula_activation` | Insula | Arousal, salience |
| `global_activation` | Whole brain | Baseline reference |

---

## Dataset

Full lectures from YouTube across 3 difficulty bands. Mixing CS, math, history, philosophy,
and economics prevents topic from confounding the difficulty signal — the model must learn
cognitive load patterns, not subject matter.

| Band | Example sources |
|---|---|
| LOW | TED-Ed, Kurzgesagt, Crash Course History/Biology |
| MEDIUM | 3Blue1Brown, Veritasium, MIT 6.00SC, Khan Academy |
| HIGH | MIT 6.006, MIT 8.01, Yale PHIL 176, MIT 18.06 |

**Final scale:** 324 lectures downloaded, 238 processed by TRIBE v2 and included in the final model dataset
(200 train / 38 test). Attrition from 324 due to MP4 corruption, missing audio tracks, and Colab session timeouts.
Dataset: 770,241 rows total (671,543 train / 98,698 test).

Each lecture processed as a continuous video so TRIBE has full temporal context.
Per-second rows give sufficient sample count for regression without sacrificing temporal structure.

---

## Why This Is a Good ML Assignment

- No fMRI scanner needed — TRIBE v2 simulates the brain response
- Standard numeric matrix output → plugs into any sklearn/Dataiku model
- Features have neuroscientific interpretability → strong for explainability section
- Regression task with continuous target → covers a different problem type than classification
- Generates its own dataset rather than using a pre-packaged Kaggle CSV
- Output is a temporal curve, not just a number — presentable and visually compelling
- Directly relevant to learning science and educational technology

---

## Other Ideas Considered (from original brief)

| Idea | Task | Modality | Chosen? |
|---|---|---|---|
| 1 — Music Genre | Classification | Audio | No |
| 2 — Sentence Sentiment | Binary classification | Text | No |
| 3 — Action vs. Dialogue Scene | Binary classification | Video + Audio | No |
| **4 — Cognitive Load in Lectures** | **Regression** | **Video + Audio** | **Yes** |
| 5 — Emotional Valence | Regression / classification | Video + Audio | No |

---

## Results

**Final model:** Gradient Boosted Trees (137 trees, max depth 9)
**Test performance:** R²=0.192 (GBT), R²=0.285 (Random Forest) on 38 held-out lectures

**SHAP feature importances (GBT):**

| Feature | Importance | Interpretation |
|---|---|---|
| `insula_activation_z` | 16% | Cognitive effort, salience |
| `broca_activation_z` | 13% | Language processing, complex syntax |
| `dlPFC_activation_z` | 12% | Working memory |
| `mPFC_z` | 12% | Higher-order reasoning |
| `second_normalized` | 12% | Complexity accumulates over time |
| `dmn_activation_z` | 11% | Default mode suppression under load |
| `nlp_windowed` | 10% | Text readability |
| `global_activation_z` | 8% | Whole-brain engagement |
| `stg_activation_z` | 7% | Speech comprehension |

TRIBE brain activation features account for ~79% of SHAP importance. The model independently ranked brain regions in an order consistent with cognitive load neuroscience — without that knowledge hardcoded.

Full pipeline details: `dataiku_pipeline.md`
Full results and presentation framing: `docs/PROJECT_RESULTS.md`
