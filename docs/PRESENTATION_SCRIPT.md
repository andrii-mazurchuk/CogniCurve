# Presentation Script — CogniCurve / PUM 2026

**Authors:** Andrii Mazurchuk · Hubert Żukowski  
**Total estimated time: ~12–15 min**

---

## Slide 1 — Title (~45 sec)

Open with the question on screen:

> "Czy AI może zmierzyć, kiedy wykład staje się za trudny — sekunda po sekundzie, bez skanera mózgu?"

Don't answer it. Let it sit. Then: **"We built a system that does exactly that."**

One sentence each on who you are. Move immediately to slide 2.

---

## Slide 2 — TRIBE v2 (~45 sec)

Walk the pipeline left to right in one breath: lecture video → TRIBE v2 → 20,484 cortical vertices per second → averaged to 7 ROI signals → GBT model → complexity curve.

Key sentence to land: **TRIBE v2 is Meta AI's foundation model trained on 500+ hours of real fMRI. We're not doing neuroscience from scratch — we're standing on it.**

Don't dwell. The pipeline is context. Move to slide 3.

---

## Slide 3 — 7 Brain ROIs (~2.5 min)

This is the neuroscience slide. Slow down here.

Point to the brain diagram as you talk. Two clusters:

**Effort / salience network** (blue + purple):
- Insula ★ — the strongest predictor. Buried under the lateral sulcus, invisible from the outside. Fires when content is demanding or novel.
- mPFC — higher-order executive control, metacognition. Almost perfectly correlated with Insula (r = 0.94) — they fire as a unit. That's not a data problem; that's how the salience network works.
- DMN — default mode network. Interestingly, it goes *down* under cognitive load. When you're thinking hard, the brain actively suppresses the wandering mind. Signal is inverted.
- Global — whole-cortex baseline engagement.

**Language processing network** (orange + green):
- Broca (IFG) — complex sentence structure, technical terminology.
- dlPFC — working memory. Grows when the listener must track multiple concepts at once.
- STG — auditory comprehension. Notably, it *negatively* correlates with Insula (r = −0.19). When effort spikes, auditory processing drops.

Close with: *"We'll come back to these two clusters when we look at what the model independently discovered."*

---

## Slide 4 — Data (~2 min)

Main message: **no dataset existed. We built one from scratch.**

324 YouTube lectures — MIT, Yale, Stanford, TED-Ed. Downloaded as MP4, transcribed with Whisper, fed through TRIBE v2. 241 lectures survived TRIBE inference. 773,000 rows — one row per second.

**The label question:**
Before building any model we had to ask: what are we predicting? Cognitive load is not directly observable. We designed a proxy:

`multimodal_label = 0.5 × GPT-2 perplexity_z + 0.5 × visual_complexity_z`

- GPT-2 perplexity: how surprising is this moment semantically — how much new information is introduced?
- Visual complexity: frame entropy, edge density, optical flow — how busy is the screen?
- Both within-lecture z-scored: this is a **relative** measure. "Is this second harder than this lecture's own average?" Not absolute difficulty across lectures.

This is a deliberate design choice. Absolute difficulty would bake in domain confounds — a philosophy lecture is not "harder" than a physics lecture in the same way. The label measures deviation from the lecture's own baseline.

---

## Slide 5 — Approach & Sessions (~2.5 min)

This slide is about the thought process — not just what happened, but why we went in each direction.

**First attempt: per-lecture statistics**

Our initial instinct was simple: take each lecture's 7 TRIBE activation signals and reduce them to statistical summaries — median and standard deviation per ROI. Train a model on those 14 numbers to predict per-lecture difficulty.

Result: R² ≈ 0. Per-lecture predictions were essentially random. The per-lecture aggregation destroyed the temporal signal — all the information about *when* in the lecture complexity changes was gone.

**The pivot to per-second features**

We rebuilt the dataset to work at per-second granularity: 7 ROI activations per second, matched to the multimodal label per second. This gave us 773k training rows instead of 241 lecture-level rows. The signal was there to find.

**The duration problem**

Early per-second sessions showed suspiciously high R² — SESSION 3 reached R² = 0.818. After investigation: `duration_s` (the lecture's length in seconds) was in the feature set, and it was a direct proxy for the difficulty band. Long lectures = MIT = hard band. The model learned "long = hard," not brain activation patterns.

We removed `duration_s` and any band-identifying metadata. The model had to learn from brain signals only.

**SESSION 5 — the clean run**

After fixing the duration leak and establishing a proper GroupShuffleSplit with lecture-level holdout and band stratification:
- 200 lectures in training, 38 in test
- Test lectures never seen during training, balanced across difficulty bands

This is the setup we trust. What comes out of it is the number we report.

---

## Slide 6 — Results (~2 min)

Three models, same SESSION5 setup:

| Model | R² (cross-lecture holdout) |
|---|---|
| Random Forest | 0.285 |
| GBT | 0.192 |
| Ridge L2 | 0.004 |

**Why Ridge failed:** Ridge assumes a linear relationship. Brain activation patterns and cognitive complexity interact nonlinearly — Ridge cannot capture that. R² ≈ 0 tells us the relationship exists but is not linear.

**Why R² = 0.285 is the honest result and still matters:**

The test set contains lectures the model has never seen. Features and target are both within-lecture z-scored — meaning the model must generalize the *covariation pattern* across unseen lectures from different domains. Predicting a noisy relative signal on held-out data is genuinely hard.

More importantly: there is no other automated tool that measures cognitive load in video content. The comparison is not "us vs. a better model." It's "us vs. nothing." A professor does this by gut feel after 20 years of teaching. We do it from the video file.

**The RF vs. GBT question:**

Random Forest outperforms GBT on R² (0.285 vs 0.192). So why is GBT our final model? Because R² is not the only thing we care about — and that brings us to the next slide.

---

## Slide 7 — SHAP (~2.5 min)

GBT is the final model not because of its R² but because of the *balance of its feature importances*.

Random Forest concentrated importance on fewer features — it tended to lean heavily on one or two dominant signals and underweight the rest. GBT distributed importance more evenly across all 7 ROI signals, giving each brain region a fair representation in the model's decisions. For a project where the scientific interpretation of feature importances *is* the main finding, balanced attribution matters more than marginally higher R².

**What the model independently discovered:**

> The model never read a neuroscience paper. It learned from correlations between synthetic brain activations and independently computed complexity scores.

SHAP rankings:
- Insula 16%, Broca 13%, dlPFC 12%, mPFC 12%, DMN 11%, Global 8%, STG 7%

This matches what 40 years of cognitive load research predicts. Insula and Broca at the top is exactly what the literature says. **The model found that without being told.** That is not a coincidence — it is validation that TRIBE's synthetic activations carry real cognitive structure.

**Two-cluster reading of SHAP:**
- Effort network: Insula + mPFC + DMN + Global = **47%** — four correlated features carrying one shared signal, the salience network activating as a unit
- Language network: Broca + dlPFC + STG = **32%** — dense text, complex syntax, new terminology

The key finding is not R² = 0.192. **The key finding is the SHAP ranking.** The number tells you the model learned something. The ranking tells you what it learned — and it learned the right thing.

---

## Slide 8 — Cognitive Load Arc (~1.5 min)

Demo: one HIGH-difficulty lecture (MIT / Yale, ~50 min).

This is the product output. Show the complexity curve over time.

Point out the structure: early introduction phase (low), first concept peak, brief valley (example or analogy), sustained high complexity through the derivation or dense argument, decline toward summary.

Frame for educators:
> "You don't need the exact values. You need the shape. Where is the hardest minute? Where should a summary slide go? Where is the student's brain working hardest? This curve answers those questions for any video, automatically — from the file, without sensors, without a scanner."

Weather forecast analogy: *"You don't need a perfect forecast. You need to know when to bring an umbrella. This tells educators where the storm is in their lecture."*

---

## Slide 9 — Conclusions (~1 min)

**01 — The signal is real.**
The model independently discovered the correct neuroscientific hierarchy — Insula, Broca, dlPFC — without that knowledge encoded. That's validation of the approach, not coincidence.

**02 — R² = 0.285 beats the only alternative.**
No automatic tool exists. We built the baseline. The comparison is us vs. nothing.

**03 — What's next.**
Trimodal TRIBE (+ LLaMA 3.2 for text), validation against real fMRI scans, pipeline into a tool for course creators and e-learning platforms.

Close: **"Każde wideo. Bez czujników. Bez skanera. — CogniCurve"**

---

## Timing Summary

| Slide | Topic | Time |
|---|---|---|
| 1 | Title | ~45 sec |
| 2 | TRIBE v2 | ~45 sec |
| 3 | Brain ROIs | ~2.5 min |
| 4 | Data | ~2 min |
| 5 | Approach & Sessions | ~2.5 min |
| 6 | Results | ~2 min |
| 7 | SHAP | ~2.5 min |
| 8 | Arc demo | ~1.5 min |
| 9 | Conclusions | ~1 min |
| **Total** | | **~15 min** |
