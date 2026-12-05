# TRIBE v2 — Internal Architecture Reference

*PJATK PUM project — Cognitive Load Arc via Brain Simulation*
*Written from source: `tribev2/demo_utils.py`, `tribev2/model.py`, `tribev2/eventstransforms.py`, `tribev2/main.py` and pipeline.ipynb (Google Colab)*

---

## 1. TRIBE v2 Overview

TRIBE v2 (Transformers for Representing Individuals' Brain Encoding, version 2) is a foundation model for in-silico neuroscience released by Meta AI under CC-BY-NC-4.0. It was trained on real fMRI data from naturalistic stimuli — podcasts, movies, lectures — and learns to predict how an average human brain would respond to any audio/video content.

**Training data:** 500+ hours of fMRI recordings from 700+ subjects, across multiple published datasets (Algonauts 2025, Lebel 2023, Nastase 2020, Lahner 2024, and others — visible in `tribev2/eventstransforms.py → SPLIT_ATTRIBUTES`).

**What it predicts:** Group-average cortical surface activation (BOLD signal proxy), second by second.

**Temporal resolution:** 1 TR = 1 second. Each output row corresponds to one second of input content. The model accounts for hemodynamic lag (approximately 5 seconds per the README) during training but outputs are indexed directly to input time.

**Output space:** The fsaverage5 cortical surface mesh — 20,484 vertices total (10,242 per hemisphere). This is a standard neuroimaging surface template at 1/4 resolution of fsaverage.

**Output shape:** `[T, 20484]` float32 — `T` rows (one per second of kept content) × 20,484 cortical surface vertices.

**Modalities:** Video (visual), Audio (speech/sound), Text (transcribed speech with word-level timing). Text requires gated HuggingFace approval for `meta-llama/Llama-3.2-3B`. In this project, text is permanently disabled — an architectural decision, not a temporary limitation. See Section 7 for rationale.

---

## 2. Model Loading — `TribeModel.from_pretrained`

**Source:** `tribev2/demo_utils.py → TribeModel.from_pretrained`

```python
model = TribeModel.from_pretrained('facebook/tribev2', cache_folder=CACHE_FOLDER)
```

`TribeModel` inherits from `TribeExperiment`. `from_pretrained` performs the following steps:

1. **Downloads from HuggingFace Hub** (if `checkpoint_dir` is not a local path):
   - `config.yaml` — model architecture configuration
   - `best.ckpt` — checkpoint weights (~709 MB, visible in Colab cell 10 output)
   - Cached at `~/.cache/huggingface/hub/models--facebook--tribev2/`

2. **Parses config.yaml** via `ConfDict` (an Exca structured config object), sets cache folder paths for each modality's feature extractor infra.

3. **Builds the neural model** (`FmriEncoderModel`) from checkpoint's `model_build_args`, loads state dict with `strict=True`, moves to GPU, sets `.eval()`.

4. **Stores model** as `xp._model` — accessed internally by `predict()`.

### The Three Encoders

`FmriEncoderModel` (defined in `tribev2/model.py`) processes three feature streams, each produced by a dedicated upstream encoder:

| Encoder | Modality | What it processes | Notes |
|---|---|---|---|
| **V-JEPA 2** | Video | Visual frames from the video stream | Self-supervised video model (Meta); processes spatial-temporal visual context |
| **Wav2Vec-BERT** | Audio | Raw audio waveform from the video | Self-supervised speech model (Meta/Facebook); processes speech and non-speech audio |
| **LLaMA 3.2 (3B)** | Text | Transcribed word-level events with timing | Requires gated HF access to `meta-llama/Llama-3.2-3B`; disabled in our pipeline |

The encoders run upstream of the main model, extracting frozen or fine-tuned representations. These are then passed through modality-specific projector MLPs, concatenated, combined via another MLP, and fed into a TransformerEncoder for temporal modeling. The final predictor (`SubjectLayers`) maps from hidden dimension to 20,484 output vertices.

**In `FmriEncoderModel.aggregate_features`:** if a modality is absent from `batch.data`, that slot receives zero vectors:

```python
if modality not in self.projectors or modality not in batch.data:
    data = torch.zeros(B, T, self.config.hidden // len(self.feature_dims)).to(x.device)
```

This is the exact mechanism that makes our text-disabled pipeline work correctly: when no Word events exist in the events DataFrame, no text features are extracted by the data loader, and the text slot at inference time receives zeros. The model still runs — it just has no text signal.

### Which encoders run in our pipeline

| Encoder | Runs? | Reason |
|---|---|---|
| V-JEPA 2 (video) | Yes | Video events are present after `get_events_dataframe` |
| Wav2Vec-BERT (audio) | Yes | Audio events are present after chunking |
| LLaMA 3.2 (text) | **No** | Monkey-patch skips ASR → no Word events → text features are zero-padded at inference |

---

## 3. `get_events_dataframe` — Full Call Chain

**Source:** `tribev2/demo_utils.py → TribeModel.get_events_dataframe` and `get_audio_and_text_events`

```python
df = model.get_events_dataframe(video_path=Path(video_path))
```

**Step 1 — Create a seed event row.** For `video_path` input, `get_events_dataframe` builds a single-row DataFrame:

```python
event = {
    "type": "Video",
    "filepath": str(path),
    "start": 0,
    "timeline": "default",
    "subject": "default",
}
```

**Step 2 — Call `get_audio_and_text_events(pd.DataFrame([event]))`** with the default `audio_only=False`.

**The default transform pipeline (audio_only=False):**

```python
transforms = [
    ExtractAudioFromVideo(),                          # rips audio track from .mp4
    ChunkEvents("Audio", max_duration=60, min_duration=30),  # splits audio into ≤60s chunks
    ChunkEvents("Video", max_duration=60, min_duration=30),  # splits video into ≤60s chunks
    # --- text modality starts here ---
    ExtractWordsFromAudio(),   # runs WhisperX large-v3 via `uvx whisperx`, produces Word events
    AddText(),                 # attaches raw text string to Word events
    AddSentenceToWords(max_unmatched_ratio=0.05),    # groups words into sentences
    AddContextToWords(sentence_only=False, max_context_len=1024, split_field=""),  # adds LLM context window
    RemoveMissing(),           # drops events without complete annotation
]
```

**Why there is no parameter to skip ASR from the outside:** `get_events_dataframe` hard-codes the call to `get_audio_and_text_events` with no argument forwarding. It creates the event dict and calls `get_audio_and_text_events(pd.DataFrame([event]))` — `audio_only` is not exposed. There is no `audio_only=True` or `skip_text=True` parameter anywhere in `get_events_dataframe`'s signature. The only way to suppress ASR is to intercept the call before it reaches the original function — hence the monkey-patch.

**`ExtractWordsFromAudio` detail** (`tribev2/eventstransforms.py`): runs `uvx whisperx ... --model large-v3` as a subprocess, transcribes each audio chunk, caches result as a `.tsv` file next to the `.wav`. For a 30-minute lecture, this adds minutes of ASR computation on top of the TRIBE inference time, and requires WhisperX and its dependencies. Even if WhisperX ran successfully, the resulting Word events would require LLaMA 3.2 for embedding — which is gated.

---

## 4. The Monkey-Patch

**Source:** `pipeline.ipynb — Cell 13`

```python
import tribev2.demo_utils as _tribe_demo
_orig_get_audio_and_text_events = _tribe_demo.get_audio_and_text_events

def _audio_only(events, audio_only=False):
    return _orig_get_audio_and_text_events(events, audio_only=True)

_tribe_demo.get_audio_and_text_events = _audio_only
```

**What this intercepts:** The module-level name `tribev2.demo_utils.get_audio_and_text_events`. Because `get_events_dataframe` calls it as a module-level name (not a bound method), replacing it in `_tribe_demo` redirects every call that goes through `get_events_dataframe`.

**What `audio_only=True` skips** (from `get_audio_and_text_events` source):
- `ExtractWordsFromAudio()` — WhisperX ASR subprocess, produces `Word` events
- `AddText()` — attaches transcribed text string to Word events
- `AddSentenceToWords(...)` — groups words into sentence structures
- `AddContextToWords(...)` — builds LLM-style context window per word (needed by LLaMA 3.2)
- `RemoveMissing()` — drops unannotated events

**What `audio_only=True` keeps:**
- `ExtractAudioFromVideo()` — rips the audio track from the `.mp4` (essential for Wav2Vec-BERT)
- `ChunkEvents(event_type_to_chunk="Audio", max_duration=60, min_duration=30)` — splits audio into processable segments
- `ChunkEvents(event_type_to_chunk="Video", max_duration=60, min_duration=30)` — splits video frames similarly

**Why this is the correct place to patch:** Any attempt to patch at a higher level (e.g., wrapping `get_events_dataframe`) would require replicating its internal logic. Patching at the module level is minimal — one name replacement, no reimplementation. The original function is preserved and called with `audio_only=True`, so all future changes to the audio extraction code are inherited automatically.

**Why we preserve the `audio_only=False` signature parameter** in `_audio_only`: the wrapper accepts `audio_only` but ignores it, always forcing `True`. This makes the replacement a strict superset of the original interface — any caller that tries to pass `audio_only=False` still gets the audio-only behavior, which is intentional.

---

## 5. `model.predict(events=df)`

**Source:** `tribev2/demo_utils.py → TribeModel.predict`

```python
preds, _ = model.predict(events=df)
```

**What the events DataFrame must contain after the patch:**

After our patched `get_audio_and_text_events` runs, the DataFrame contains:
- `Video` events: one row per 60-second chunk of the video, with `filepath`, `start`, `duration`, `timeline`, `subject`
- `Audio` events: one row per 60-second chunk of the extracted audio (`.wav`), same metadata

There are **no** `Word`, `Sentence`, or `Context` events. This is intentional — the text encoder slot at inference receives zeros (see Section 2).

**What `predict` does internally:**

1. Calls `self.data.get_loaders(events=events, split_to_build="all")` — builds a PyTorch DataLoader that passes the events through the feature extractors (V-JEPA 2 for video chunks, Wav2Vec-BERT for audio chunks)
2. Iterates batches. For each batch:
   - Splits into TR-length segments (one TR = 1 second)
   - If `remove_empty_segments=True` (default): drops segments with no events
   - Runs `model(batch)` → shape `[B, 20484, T']` where T' is TRs per batch
   - Rearranges: `rearrange(y_pred, "b d t -> (b t) d")` → `[T, 20484]`
   - Applies the keep mask for empty segments
3. Concatenates all batches → final `preds` array

**Return values:**
- `preds`: `np.ndarray` of shape `(T, 20484)`, dtype float32 — predicted cortical activation per TR per vertex
- `all_segments`: list of segment objects aligned with `preds` rows (we discard this with `_`)

**`T` represents:** the number of kept non-empty 1-second segments. For a 30-minute video, `T ≈ 1800`, minus any empty segments at boundaries.

---

## 6. The `[T, 20484]` Output — fsaverage5 Cortical Surface

**Source:** `tribev2/main.py → n_outputs = 2 * FSAVERAGE_SIZES['fsaverage5']`; nilearn `fetch_atlas_surf_destrieux` documentation

The output is laid out on the **fsaverage5** surface mesh — a standard template in human neuroimaging representing a spherically inflated cortical surface at 1/4 of full FreeSurfer resolution.

| Property | Value |
|---|---|
| Left hemisphere vertices | indices 0–10,241 |
| Right hemisphere vertices | indices 10,242–20,483 |
| Total vertices | 20,484 |
| Original fsaverage vertices | ~163,842 per hemisphere (~327,684 total) |
| Approximate inter-vertex spacing | ~6–8mm on fsaverage5 vs ~1.5mm on full fsaverage |

**What each value represents:** the predicted BOLD (Blood-Oxygen-Level-Dependent) signal at that cortical surface point, normalized to the group-average response pattern from the training subjects. Positive values indicate activation above baseline; negative values indicate suppression. The scale is not in raw fMRI units — it is the model's internal prediction space, calibrated to correlate with real BOLD during training.

**Why fsaverage5:** it is the standard output resolution for TRIBE v2 as configured in `config.yaml`. The Nilearn Destrieux atlas (`fetch_atlas_surf_destrieux`) natively provides labels in fsaverage5 space, which is why there is a surface alignment: the model output and the atlas parcellation are on the same mesh.

---

## 7. Destrieux Atlas and ROI Mapping

**Source:** `pipeline.ipynb — Cell 11`; nilearn `fetch_atlas_surf_destrieux` documentation

### What Destrieux is

The Destrieux atlas (also called `aparc.a2009s` in FreeSurfer) is a deterministic cortical parcellation based on **sulco-gyral anatomy** — the pattern of folds and ridges on the cortical surface. It defines 76 anatomical regions per hemisphere using a consistent naming scheme (`G_` = gyrus, `S_` = sulcus). It is distributed with FreeSurfer and available via Nilearn.

Nilearn's `fetch_atlas_surf_destrieux()` returns:
- `map_left`: integer array of length 10,242 (one value per fsaverage5 left hemisphere vertex), where each value is a label index (0–75, with 0 = Unknown)
- `map_right`: same for right hemisphere
- `labels`: list of 76 region name strings (bytes decoded to str in our code)

### The resampling problem and the nearest-neighbor fix

In Cell 11:

```python
if len(labels_left) != N_VERTS // 2:
    ratio = len(labels_left) / (N_VERTS // 2)
    idx   = (np.arange(N_VERTS // 2) * ratio).astype(int)
    labels_left  = labels_left[idx]
    labels_right = labels_right[idx]
```

Nilearn's `fetch_atlas_surf_destrieux()` **already returns fsaverage5** (10,242 vertices per hemisphere). The `if` guard exists as a defensive check: if a future Nilearn version returns fsaverage (163,842 vertices), the resampling triggers automatically. The `ratio`-based indexing is nearest-neighbor resampling — it picks the vertex in the source atlas that spatially corresponds to each target vertex by uniform stride.

### Combining hemispheres

```python
all_labels = np.concatenate([labels_left, labels_right])
```

This produces a 20,484-element array where index `i` maps to the Destrieux region label of TRIBE's output vertex `i`. Left hemisphere: indices 0–10,241. Right hemisphere: 10,242–20,483. This directly aligns with TRIBE's `[T, 20484]` output.

### ROI groups and Destrieux region names

Defined in Cell 11, confirmed by output: `fetch_atlas_surf_destrieux` returned vertex counts shown at the end.

| ROI | Destrieux regions | Vertex count | Neuroscience rationale |
|---|---|---|---|
| `mPFC` | `G_and_S_cingul-Mid-Ant`, `G_rectus`, `G_and_S_frontomargin` | **508** | Mid-anterior cingulate + rectus gyrus = medial prefrontal cortex. Cognitive control, executive function, effort regulation. Increases under high load. |
| `dlPFC` | `G_front_middle`, `G_front_sup` | **1,519** | Middle and superior frontal gyri = dorsolateral prefrontal cortex. Working memory, active maintenance of information. Increases under high load. |
| `broca` | `G_front_inf-Opercular`, `G_front_inf-Triangular` | **206** | Opercular and triangular parts of inferior frontal gyrus (IFG) = Broca's area. Syntactic parsing, lexical access, language production/comprehension effort. Increases with dense or complex language. |
| `stg` | `G_temporal_sup`, `S_temporal_sup` | **905** | Superior temporal gyrus + sulcus = auditory speech processing, Wernicke-adjacent. Decodes spoken input in real time; harder with fast or jargon-heavy speech. |
| `dmn` | `G_and_S_cingul-Mid-Post`, `G_precuneus`, `G_parietal_sup` | **1,233** | Posterior cingulate + precuneus + superior parietal = core Default Mode Network hubs. DMN is suppressed under cognitive load (task-negative network). Used as inverse signal. |
| `insula` | `G_Ins_lg_and_S_cent_ins`, `G_insular_short`, `S_circular_insula_ant` | **322** | Long insular gyrus + short insular gyri + anterior circular sulcus = insula cortex. Salience, arousal, interoception. Increases with cognitively demanding or novel content. |

### Why these regions were chosen

The six ROIs collectively operationalize two well-established neuroscience signatures of cognitive load:

1. **Frontoparietal control network (mPFC + dlPFC):** consistently activated in working memory and executive function tasks. High activation = high cognitive demand.

2. **Language network (Broca + STG):** activated by speech comprehension effort. Dense technical vocabulary, complex syntax, fast speech rate all drive up activation.

3. **Default Mode Network (dmn):** a task-negative network — suppressed when cognitive resources are engaged. Low DMN = high engagement. Used as an inverse feature.

4. **Salience/interoception (insula):** responds to content that demands attention or registers as cognitively significant. Co-activates with frontoparietal networks under load.

TRIBE v2 recovers these landmarks without fine-tuning because the training data spans naturalistic content (lectures, podcasts, movies) and the fMRI ground truth captures real brain responses to cognitive variation in those stimuli.

---

## 8. Features We Chose Not to Use and Why

### Text modality (LLaMA 3.2 — disabled)

**What it would provide:** Word-level events with contextual embeddings from LLaMA 3.2 (3B parameters). The text modality encodes not just speech content but syntactic and semantic structure, enabling the model to distinguish "high information density per sentence" from simple speech rate effects.

**Why disabled — permanently, as an architectural decision for this project:**
1. `meta-llama/Llama-3.2-3B` requires explicit gated access approval on HuggingFace. Approval was never obtained.
2. Even with approval, the ASR pipeline (`ExtractWordsFromAudio` → WhisperX large-v3) adds substantial compute time and a dependency on `uvx` being available in the Colab environment.
3. Enabling text would require validating that LLaMA embeddings produce meaningful improvements over audio-only — a scope expansion beyond the course project.
4. The project instead derives text-side complexity independently via GPT-2 perplexity scores, which feed into `multimodal_label` as the regression target rather than as a TRIBE input modality. This avoids the gated access dependency entirely.

**The exact mechanism of disabling:** monkey-patch on `get_audio_and_text_events` (see Section 4). The flag `SKIP_TEXT_MODALITY = True` in Cell 4 is documentation — the actual enforcement is the patch in Cell 13, which forces `audio_only=True` regardless.

**At inference, the text encoder slot is zero-padded** (see Section 2 — `FmriEncoderModel.aggregate_features`). The model was trained with modality dropout, so it handles missing text gracefully.

### Raw vertex columns (all 20,484)

**What they would provide:** Full spatial resolution of TRIBE's output — every cortical surface point as a feature.

**Why rejected:**
1. A 20,484-column CSV is too wide for Dataiku's interactive dataset viewer and model training UI.
2. Most vertices carry correlated or low-signal information relative to the specific ROIs that theory predicts are load-sensitive.
3. ROI averaging to 6 scalars preserves the neuroscientifically meaningful structure while reducing noise, reducing dimensionality from ~20k to 6, and making SHAP interpretations directly map to named brain regions.

### Per-clip rows instead of per-second

**The previous approach:** 136 clips × 60 seconds, one row per clip (aggregated average activation over the whole clip).

**Why rejected:** too few samples for regression (~136 rows after clip-level aggregation). Also, clip-level aggregation collapses the temporal structure — you lose the ability to see how activation evolves within a clip. Per-second rows from full lectures give ~28,000–32,000 rows and preserve the temporal arc that makes the project's core use case (plotting a cognitive load curve over time) possible.

---

## 9. Known Issues and Workarounds Encountered

### No `audio_only` parameter in `get_events_dataframe`

**Problem:** `TribeModel.get_events_dataframe` always calls `get_audio_and_text_events` with `audio_only=False`. There is no parameter or flag to skip ASR from the outside — not in `get_events_dataframe`, not in `TribeModel.__init__`, not in `from_pretrained`. `config_update` in `from_pretrained` passes to the architecture config, not to the event building logic.

**Workaround:** Module-level monkey-patch on `tribev2.demo_utils.get_audio_and_text_events` before any call to `get_events_dataframe`. Must be applied in Cell 13 before Cell 14's main loop runs. See exact code in Section 4.

**Risk:** if the tribev2 package is updated to change the internal call structure of `get_events_dataframe` (e.g., calling `get_audio_and_text_events` by a different name or via a method reference), the patch would silently stop working. The fix: check that patched calls are actually intercepted by adding a `print` inside `_audio_only` during testing.

### TRIBE warmup artifact in first 3 seconds

**Problem:** TRIBE v2 uses a temporal context window (~100 TRs based on `max_seq_len = 1024` in `FmriEncoder`). At the start of a video, the model has seen too little context and produces lower-quality predictions. This manifests as anomalously low or unstable activation in the first few seconds.

**Workaround:** `extract_per_second_rows` starts at `t = 3` instead of `t = 0`. For a 25-minute lecture, rows are saved for `second = 3` through `second = T-1` (inclusive), yielding T−3 rows.

**Documented in:** `dataset_structure.md → Trimming Rule`

### fsaverage vs fsaverage5 mismatch

**Problem:** `nilearn.datasets.fetch_atlas_surf_destrieux()` currently returns fsaverage5 labels (10,242 vertices per hemisphere), matching TRIBE's output. However, this is not guaranteed — older Nilearn versions or different calls may return the full fsaverage surface (~163,842 vertices per hemisphere). TRIBE's output is always fsaverage5.

**Workaround:** the `if len(labels_left) != N_VERTS // 2:` guard in Cell 11 detects any mismatch and applies nearest-neighbor resampling via uniform-stride indexing: `idx = (np.arange(N_VERTS // 2) * ratio).astype(int)`. This maps each fsaverage5 vertex to its nearest neighbor in the original atlas by spatial correspondence index.

**Confirmed working:** Cell 11 output shows all six ROIs with non-zero vertex counts — mPFC: 508, dlPFC: 1519, broca: 206, stg: 905, dmn: 1233, insula: 322.

### Colab T4 memory budget

Not a code issue but an operational constraint: the 709MB checkpoint + V-JEPA 2 video encoder + Wav2Vec-BERT audio encoder together consume most of the T4's 15GB VRAM. Processing is done in 60-second chunks (enforced by `ChunkEvents`) to stay within memory. For lectures over 45 minutes, there is a risk of OOM at the batch accumulation stage. The manifest targets 20–35 minute lectures specifically to stay within this budget.

---

*Sources referenced:*
- `tribev2/demo_utils.py` — `get_audio_and_text_events`, `TribeModel.from_pretrained`, `TribeModel.get_events_dataframe`, `TribeModel.predict`
- `tribev2/model.py` — `FmriEncoderModel`, `FmriEncoder`, `aggregate_features`, `forward`
- `tribev2/eventstransforms.py` — `ExtractWordsFromAudio._get_transcript_from_audio`, `ExtractWordsFromAudio._run`
- `tribev2/main.py` — `TribeExperiment`, `Data.TR`, `FSAVERAGE_SIZES`
- `pipeline.ipynb` Cell 10 (model loading), Cell 11 (atlas mapping), Cell 13 (monkey-patch + `run_tribe` + `extract_per_second_rows`)
- nilearn `fetch_atlas_surf_destrieux` documentation — `map_left`, `map_right`, 76 labels/hemisphere, fsaverage5 space
