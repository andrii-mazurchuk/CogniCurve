# Dataiku Pipeline — Cognitive Load Arc
*PJATK — PUM Project | Finalized: 2026-06-21*

Everything that happens inside Dataiku DSS — from imported source CSVs to trained models and split datasets. Data collection and TRIBE inference are covered in `dataset_structure.md`. Project history and decision rationale are in `PROJECT_LIFECYCLE.md`.

---

## Source Datasets (Imported)

Four CSVs are uploaded into Dataiku as source datasets:

| Dataset | Produced by | Content |
|---|---|---|
| `cognitive_load_dataset_full` | `pipeline.ipynb` (Colab) | TRIBE ROI activations + speech style features, one row per second, 238 lectures |
| `nlp_scores` | `scripts/compute_nlp_scores.py` | Windowed Flesch-Kincaid grade per second |
| `visual_scores` | `scripts/compute_visual_complexity.py` | Frame entropy, edge density, optical flow per second |
| `gpt2_scores` | `scripts/compute_gpt2_perplexity.py` | GPT-2 perplexity per second |

All four use `(lecture_id, second)` as their join key.

---

## Recipe Sequence

```
cognitive_load_dataset_full
    │
    ├─[Prepare]──────────────────► cognitive_load_dataset_prepared
    │                                        │
    │                                   [Python]
    │                                        │
    │                                        ▼
    │                              cognitive_load_dataset_computed
    │                                        │
    │                              [Filter]──┼──► cognitive_load_final  (raw reference branch)
    │                                        │
    │                             [Join + nlp_scores]
    │                                        │
    │                                        ▼
    │                                cognitive_load_nlp
    │                                        │
    │                            [Join + visual_scores]
    │                                        │
    │                                        ▼
    │                              cognitive_load_nlp_visual
    │                                        │
    │                             [Join + gpt2_scores]
    │                                        │
    │                                        ▼
    │                                cognitive_load_full
    │                                        │
    │                          [Window, by lecture_id]
    │                                        │
    │                                        ▼
    │                              cognitive_load_windowed
    │                                        │
    │                                  [Prepare]
    │                                        │
    │                                        ▼
    │                              cognitive_load_analytical
    │                                        │
    │                                  [Filter]
    │                                        │
    │                                        ▼
    │                            cognitive_load_windowed_final
    │                                   │         │
    │              [Join + lecture_test_filtered]  [Join + lecture_train_filtered]
    │                          │                              │
    │                          ▼                              ▼
    │             cognitive_load_windowed_test   cognitive_load_windowed_train
    │
    └── cognitive_load_windowed_val  (separate validation set)
```

---

## Recipe Details

### Prepare — `cognitive_load_dataset_full` → `cognitive_load_dataset_prepared`

Drops columns that showed near-zero correlation and add no predictive value:
- `broca_dmn_ratio` — ratio of two low-signal features, produces noise
- `lang_cog_ratio` — same; both showed Pearson r ≈ 0.00 in early EDA

Also drops `composite_load` here — it is derived from the ROI features and would be circular as a model input. Retained in `cognitive_load_final` for post-training validation only.

### Python — `cognitive_load_dataset_prepared` → `cognitive_load_dataset_computed`

Handles null values in speech style feature columns (`speech_rate_wpm`, `speech_density`, `mean_pause_s`, `ttr`, `rare_word_rate`) for the small number of lectures where Whisper TSVs were missing or incomplete. Lectures without any speech features are excluded at this stage.

### Filter → `cognitive_load_final`

Branches off a clean copy of the TRIBE-only dataset (activations + speech features, no score joins) for reference and validation use. Not used in model training.

### Joins — sequential on `(lecture_id, second)`

Three inner joins, one per score file:
1. `cognitive_load_dataset_computed` + `nlp_scores` → `cognitive_load_nlp`
2. `cognitive_load_nlp` + `visual_scores` → `cognitive_load_nlp_visual`
3. `cognitive_load_nlp_visual` + `gpt2_scores` → `cognitive_load_full`

Inner join semantics: lectures missing from any score file are automatically excluded. All 238 TRIBE-processed lectures are represented across all four score files and survive the joins into the final 238-lecture dataset.

### Window — `cognitive_load_full` → `cognitive_load_windowed`

Partitioned by `lecture_id`. Computes within-lecture mean and standard deviation for each of the following columns:

**ROI activations (7):**
`mPFC_activation`, `dlPFC_activation`, `broca_activation`, `stg_activation`, `dmn_activation`, `insula_activation`, `global_activation`

**Score columns (4):**
`gpt2_perplexity`, `entropy`, `edge_density`, `optical_flow`

Output: adds `{col}_avg` and `{col}_stddev` columns for each.

**Why within-lecture normalization:** TRIBE outputs absolute predicted activation values that drift between lectures — a fast-paced lecture produces systematically higher raw activations than a quiet one, independent of cognitive difficulty. Z-scoring within each lecture removes this inter-lecture baseline and converts all values to "standard deviations above this lecture's own mean," making all 238 lectures comparable on the same scale.

### Prepare — `cognitive_load_windowed` → `cognitive_load_analytical`

Applies z-score formulas for all 11 columns:
```
{col}_z = ({col} - {col}_avg) / if({col}_stddev > 0.000001, {col}_stddev, 1)
```

Computes two derived columns:
```
visual_complexity_z = (entropy_z + edge_density_z + optical_flow_z) / 3
multimodal_label    = 0.5 × gpt2_perplexity_z + 0.5 × visual_complexity_z
```

Deletes all `_avg` and `_stddev` helper columns.

### Filter — `cognitive_load_analytical` → `cognitive_load_windowed_final`

Drops columns that must not enter the model:
- `gpt2_perplexity_z`, `entropy_z`, `edge_density_z`, `optical_flow_z`, `visual_complexity_z` — direct components of `multimodal_label`, circular as features
- `lecture_id`, `second`, `lecture_minute` — keys/metadata
- `topic`, `band` — EDA/stratification only
- Raw (un-z-scored) activation columns — superseded by `_z` versions

### Train/Test Split — join with lecture lists

The train/test split is not done via Dataiku's built-in split recipe. Instead, two pre-prepared datasets encode the lecture-level split result:
- `lecture_train_filtered` — list of 200 `lecture_id` values assigned to training
- `lecture_test_filtered` — list of 38 `lecture_id` values assigned to test

`cognitive_load_windowed_final` is joined with each list to produce:
- `cognitive_load_windowed_train` — **671,543 rows**, 200 lectures
- `cognitive_load_windowed_test` — **98,698 rows**, 38 lectures

Lecture assignment was determined externally using `GroupShuffleSplit` on `lecture_id`, stratified by `band` to ensure HIGH/MEDIUM/LOW complexity lectures are proportionally represented in both sets. Band balancing also reduced the total lecture count — some lectures were dropped to prevent the HIGH band (longest lectures, most rows) from dominating.

A separate `cognitive_load_windowed_val` validation set exists for intermediate checks during development.

---

## Final Dataset Schema

Columns present in `cognitive_load_windowed_train` and `cognitive_load_windowed_test`:

| Column | Role | Source |
|---|---|---|
| `mPFC_z` | Model feature | TRIBE ROI, within-lecture z |
| `dlPFC_activation_z` | Model feature | TRIBE ROI, within-lecture z |
| `broca_activation_z` | Model feature | TRIBE ROI, within-lecture z |
| `stg_activation_z` | Model feature | TRIBE ROI, within-lecture z |
| `dmn_activation_z` | Model feature | TRIBE ROI, within-lecture z |
| `insula_activation_z` | Model feature | TRIBE ROI, within-lecture z |
| `global_activation_z` | Model feature | TRIBE ROI, within-lecture z |
| `second_normalized` | Model feature | TRIBE metadata |
| `nlp_windowed` | Model feature | nlp_scores.csv |
| `nlp_float_label` | Model feature | TRIBE metadata (lecture-level FK average) |
| `multimodal_label` | **Regression target** | Computed in Prepare recipe |

Speech style features (`speech_rate_wpm`, `speech_density`, `mean_pause_s`, `ttr`, `rare_word_rate`) were present in earlier sessions but absent from SESSION5's 10-feature configuration — dropped during feature selection after showing low SHAP importance relative to ROI features.

---

## Model Training

All models trained in Dataiku's Lab against `cognitive_load_windowed_train`, evaluated on `cognitive_load_windowed_test`.

### SESSION5 — Final Models

| Model | R² (test) | Train time |
|---|---|---|
| Random Forest | **0.285** | 4h 34min |
| Gradient Boosted Trees | 0.192 | 2h 52min |
| Ridge L2 | 0.004 | ~2min |

**Chosen model: Gradient Boosted Trees (SESSION5)**

Selected over Random Forest despite lower R² because its feature importance distribution is more balanced and neuroscientifically coherent — ROI features account for 79% of SHAP importance vs. RF's 50%, which still leans on `second_normalized` and `nlp_windowed`.

### GBT SESSION5 — Hyperparameters

| Parameter | Value |
|---|---|
| Trees | 137 |
| Learning rate | 0.405 |
| Max depth | 9 |
| Hyperparameter search size | 5 |

### GBT SESSION5 — SHAP Feature Importances

| Feature | Importance | Neuroscience interpretation |
|---|---|---|
| `insula_activation_z` | 16% | Salience, cognitive effort, arousal |
| `broca_activation_z` | 13% | Language processing, complex syntax |
| `dlPFC_activation_z` | 12% | Working memory, executive function |
| `mPFC_z` | 12% | Higher-order reasoning, metacognition |
| `second_normalized` | 12% | Temporal position — complexity accumulates over lecture |
| `dmn_activation_z` | 11% | Default mode suppression under cognitive load |
| `nlp_windowed` | 10% | Surface text readability |
| `global_activation_z` | 8% | Whole-brain engagement baseline |
| `stg_activation_z` | 7% | Speech comprehension, auditory processing |

### Why R² = 0.192–0.285 is the honest result

Both features and target are within-lecture z-scored. The model must generalize a covariation *pattern* — when activations rise relative to a lecture's own average, does complexity also rise? — to lectures it has never seen. R² of ~0.2–0.3 on a strict cross-lecture holdout is expected for this design. The scientific value is in the SHAP ranking, not the R² number.

---

## Session History

| Session | Key change | Best R² | Issue found |
|---|---|---|---|
| SESSION1 | Baseline — Ridge + RF, first split | RF=1.000 | Row-level split, complete data leakage |
| SESSION2 | Fixed to lecture-level split | RF=0.371 | Split still imperfect |
| SESSION3 | Added GBT + Extra Trees, `duration_s` included | RF=0.818, GBT=0.644 | `duration_s` proxying difficulty band; near-50/50 row split still leaky |
| SESSION4 | Removed `duration_s` | all negative | Overcorrected split: only 15k test rows (2–3 lectures) |
| SESSION5 | Fixed split to 200/38 lectures | RF=0.285 | — Final |
