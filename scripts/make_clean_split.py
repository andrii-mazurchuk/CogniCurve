# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy"]
# ///
"""
Clean lecture-level train/test split -> splits/clean.csv (same schema as faithful.csv).

- one lecture per YouTube video (re-uploads dropped)
- each lecture in exactly one split, once
- stratified by band: TEST_FRAC of each band's lectures go to test (seeded)

Usage:
    uv run scripts/make_clean_split.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEED, TEST_FRAC = 42, 0.2

df = pd.read_csv(ROOT / "data" / "source" / "cognitive_load_dataset_full.csv",
                 usecols=["lecture_id", "band"]).drop_duplicates("lecture_id")
df = df.sort_values("lecture_id")
keep = ~df.lecture_id.str[7:].duplicated()          # first upload of each video
rng = np.random.default_rng(SEED)
test = set()
for _, g in df[keep].groupby("band"):
    ids = g.lecture_id.to_numpy()
    test |= set(rng.choice(ids, size=round(len(ids) * TEST_FRAC), replace=False))

df["train_copies"] = (keep & ~df.lecture_id.isin(test)).astype(int)
df["test_copies"] = df.lecture_id.isin(test).astype(int)
df.to_csv(ROOT / "splits" / "clean.csv", index=False)
print(df.groupby("band")[["train_copies", "test_copies"]].sum(), "\ndropped:", (~keep).sum())
