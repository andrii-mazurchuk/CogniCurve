# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "huggingface_hub>=0.23"]
# ///
"""
One text window per lecture minute, from the Whisper word TSVs (private HF PUM-clips).

Minute m covers seconds [3 + 60m, 3 + 60m + 60), matching the per-second dataset (rows start at
second 3, after TRIBE's warm-up). Feeds the difficulty judges (pipeline/judge_difficulty.py).

Output: data/kaggle/source/transcript_minutes.jsonl  (private Kaggle dataset; transcripts are not
published) — one line per lecture: {"lecture_id", "title", "channel", "band", "minutes": [text, ...]}

Usage:
    uv run scripts/make_transcript_minutes.py
"""
import json
from pathlib import Path
import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
TSV = ROOT / "data" / "tsv"
OUT = ROOT / "data" / "kaggle" / "source" / "transcript_minutes.jsonl"
TRIM = 3

man = pd.read_csv(ROOT / "data" / "source" / "enriched_manifest.csv").drop_duplicates("lecture_id").sort_values("lecture_id")
TSV.mkdir(parents=True, exist_ok=True)
n = 0
with OUT.open("w", encoding="utf-8") as f:
    for row in man.itertuples():
        p = TSV / f"{row.lecture_id}.tsv"
        if not p.exists():
            try:
                hf_hub_download("AndriiMazurchuk/PUM-clips", p.name, repo_type="dataset", local_dir=TSV)
            except Exception:
                continue
        t = pd.read_csv(p, sep="\t", keep_default_na=False)  # "None" etc. are words, not NaN
        if t.empty:
            continue
        minute = ((t.start.astype(float) - TRIM) // 60).clip(lower=0).astype(int)
        words = t.text.astype(str).groupby(minute).apply(" ".join)
        n_min = int(max(row.duration_s - TRIM, 1) // 60) + 1
        f.write(json.dumps({"lecture_id": row.lecture_id, "title": row.title, "channel": row.source_name,
                            "band": row.band, "minutes": [words.get(m, "") for m in range(n_min)]}) + "\n")
        n += 1
print(f"{n} lectures -> {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
