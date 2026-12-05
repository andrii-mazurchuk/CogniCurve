# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy"]
# ///
"""
Recover the original (Dataiku SESSION5) train/test lecture assignment.

The exported train/test CSVs carry no lecture_id, so each row is matched back to
cognitive_load_analytical.csv by hashing the 10 model columns (rounded to 4 dp).
Per lecture we report how many copies of its rows ended up in each split: the
original lecture lists contained duplicates, so some lectures appear 2x.

Rows whose hash is shared by several lectures (re-uploaded videos) are split
proportionally between those lectures.

Output: splits/faithful.csv  (lecture_id, band, n_rows, train_copies, test_copies)

Usage:
    uv run scripts/recover_faithful_split.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "data" / "golden"
COLS = ["second_normalized", "nlp_windowed", "mPFC_z", "dlPFC_activation_z",
        "broca_activation_z", "stg_activation_z", "dmn_activation_z",
        "insula_activation_z", "global_activation_z", "multimodal_label"]


def row_hash(df):
    return pd.util.hash_pandas_object(df[COLS].round(4), index=False)


def main():
    a = pd.read_csv(GOLD / "cognitive_load_analytical.csv", usecols=["lecture_id", "band"] + COLS)
    a["h"] = row_hash(a)
    per_lec = a.groupby(["h", "lecture_id"]).size().rename("n").reset_index()
    per_lec["share"] = per_lec.n / per_lec.groupby("h").n.transform("sum")

    out = a.groupby("lecture_id").agg(band=("band", "first"), n_rows=("h", "size"))
    for split in ["train", "test"]:
        t = pd.read_csv(GOLD / f"cognitive_load_windowed_{split}.csv", usecols=COLS)
        cnt = row_hash(t).value_counts().rename("c")
        m = per_lec.join(cnt, on="h").fillna({"c": 0})
        got = (m.c * m.share).groupby(m.lecture_id).sum()
        out[f"{split}_copies"] = (got / out.n_rows).round(2)
        unmatched = len(t) - int(cnt[cnt.index.isin(a.h)].sum())
        print(f"{split}: {len(t)} rows, unmatched {unmatched}")

    out = out.reset_index()
    # Re-uploaded videos (same YouTube id) have identical rows, so one copy reads as
    # 0.5 per lecture. Give the whole copy to the first id; the training data is identical.
    for c in ["train_copies", "test_copies"]:
        frac = out[c] % 1 != 0
        first = out[frac].groupby(out.lecture_id.str[7:]).cumcount() == 0
        out.loc[frac, c] = first.map({True: 1, False: 0})
        out[c] = out[c].round().astype(int)
    out.to_csv(ROOT / "splits" / "faithful.csv", index=False)
    for split in ["train", "test"]:
        s = out[out[f"{split}_copies"] > 0.05]
        print(f"{split}: {len(s)} lectures, copies distribution {s[f'{split}_copies'].value_counts().sort_index().to_dict()}")
    print("in both:", out[(out.train_copies > .05) & (out.test_copies > .05)].lecture_id.tolist())
    print("in neither:", int(((out.train_copies <= .05) & (out.test_copies <= .05)).sum()))


if __name__ == "__main__":
    main()
