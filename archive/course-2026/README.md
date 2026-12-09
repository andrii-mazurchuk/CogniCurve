# Course submission (PJATK PUM, June 2026)

The report, presentation, documentation, plotting scripts and original Colab notebook as they
were submitted for the course, kept unedited for the record.

**They contain the original, leaked results.** The reported R² of 0.192 (gradient boosting) and
0.285 (random forest), and the showcase arc with R² 0.809 (`data/arc_high.json`, the arc figures in
`images/`), come from lecture `13_007_B_ES5Y6qchA`, which was in both the training and the test set.
Without it every model scores below zero. Several statements in `docs/` are also wrong: inner joins
(Dataiku used left joins), a 200/38 lecture split (it was 154/37), whole-lecture z-scores (they were
expanding), and video + audio TRIBE input (it was audio only).

See the [repository README](../../README.md) for the corrected results and the full list of findings.

`pipeline.ipynb` is the original Colab notebook. Its TRIBE inference is ported to
`pipeline/tribe_inference.py`; its Whisper transcription step is not ported yet.
