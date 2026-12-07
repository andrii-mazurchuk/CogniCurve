# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy"]
# ///
"""
Clean lecture-level train/test split -> splits/clean.csv (same schema as faithful.csv).

- one lecture per YouTube video (re-uploads dropped)
- each lecture in exactly one split, once
- stratified by band: TEST_FRAC of each band's lectures go to test (seeded)
- lectures already in splits/clean.csv keep their assignment; only lectures new to the
  dataset (e.g. added by pipeline/tribe_inference.py) are assigned, with the same rule

Usage:
    uv run scripts/make_clean_split.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "source"
SEED, TEST_FRAC = 42, 0.2
OUT = ROOT / "splits" / "clean.csv"

frames = [pd.read_csv(SRC / "cognitive_load_dataset_full.csv", usecols=["lecture_id", "band"])]
if (SRC / "cognitive_load_dataset_extra.csv").exists():
    frames.append(pd.read_csv(SRC / "cognitive_load_dataset_extra.csv", usecols=["lecture_id", "band"]))
df = pd.concat(frames).drop_duplicates("lecture_id").sort_values("lecture_id").reset_index(drop=True)

old = pd.read_csv(OUT).set_index("lecture_id") if OUT.exists() else pd.DataFrame(columns=["train_copies", "test_copies"])
keep = ~df.lecture_id.str[7:].duplicated()          # first upload of each video
new = keep & ~df.lecture_id.isin(old.index)

rng = np.random.default_rng(SEED + len(old))        # fresh draw for each batch of new lectures
test = set(old.index[old.test_copies > 0])
for _, g in df[new].groupby("band"):
    ids = g.lecture_id.to_numpy()
    test |= set(rng.choice(ids, size=round(len(ids) * TEST_FRAC), replace=False))

df["train_copies"] = (keep & ~df.lecture_id.isin(test)).astype(int)
df["test_copies"] = df.lecture_id.isin(test).astype(int)
# unchanged lectures must keep their assignment
same = df.lecture_id.isin(old.index)
assert (df.loc[same, ["train_copies", "test_copies"]].to_numpy()
        == old.loc[df.lecture_id[same], ["train_copies", "test_copies"]].to_numpy()).all()
df.to_csv(OUT, index=False)
print(df.groupby("band")[["train_copies", "test_copies"]].sum(), "\nnew lectures:", int(new.sum()),
      "| dropped re-uploads:", int((~keep).sum()))
