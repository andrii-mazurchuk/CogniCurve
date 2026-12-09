# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy"]
# ///
"""
build_dataset.py — Python port of the Dataiku DSS flow (archive/course-2026/docs/dataiku_pipeline.md).

Inputs (data/source/):
    cognitive_load_dataset_full.csv  TRIBE ROI activations per second (archive/course-2026/pipeline.ipynb)
    cognitive_load_dataset_extra.csv lectures added later by pipeline/tribe_inference.py (clean mode only)
    nlp_scores.csv / visual_scores.csv / gpt2_scores.csv

Modes:
    faithful  Bit-for-bit replica of what Dataiku actually did, quirks included:
              - LEFT joins on (lecture_id, second); the source files contain ~27.8k
                duplicated rows each, so duplicate keys multiply (773,470 rows).
              - z-scores use an EXPANDING window per lecture (mean/std of all rows
                up to the current one, ddof=1), not whole-lecture statistics.
              - train/test lecture assignment recovered into splits/faithful.csv
                (incl. 2 lectures duplicated in train and 1 lecture in both).
              Verified (scripts/verify_build.py): analytical row counts identical,
              test set identical row-for-row. Known deviation: in 5 lectures
              (09_015, 10_004, 13_003, 13_004, 13_009 / 14_002) Dataiku ran the
              expanding window over a scrambled, non-reproducible row order, so
              their z-scores differ. Faithful *training* therefore uses the golden
              train/test exports directly (pipeline/train.py --data golden).
    clean     Same features and label, with the bugs removed: sources de-duplicated,
              lectures assigned by splits/clean.csv (same schema; re-uploaded
              videos and excluded lectures simply get 0 copies).

Outputs (data/build/<mode>/):
    analytical.csv   all lectures, all columns (mirrors cognitive_load_analytical)
    train.csv / test.csv   model columns + lecture_id

Usage:
    uv run pipeline/build_dataset.py --mode faithful
    uv run pipeline/build_dataset.py --mode clean
    uv run pipeline/build_dataset.py --mode clean --z whole   # -> data/build/clean_whole/
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "source"
KEY = ["lecture_id", "second"]

ROI = ["mPFC_activation", "dlPFC_activation", "broca_activation", "stg_activation",
       "dmn_activation", "insula_activation", "global_activation"]
SCORES = ["entropy", "edge_density", "optical_flow", "gpt2_perplexity"]
FEATURES = ["second_normalized", "nlp_windowed", "mPFC_z", "dlPFC_activation_z",
            "broca_activation_z", "stg_activation_z", "dmn_activation_z",
            "insula_activation_z", "global_activation_z"]
TARGET = "multimodal_label"


def load(dedup: bool) -> pd.DataFrame:
    def read(name):
        df = pd.read_csv(SRC / f"{name}.csv")
        return df.drop_duplicates() if dedup else df

    df = read("cognitive_load_dataset_full")
    extra = SRC / "cognitive_load_dataset_extra.csv"  # lectures added by tribe_inference.py
    if dedup and extra.exists():  # clean mode only: the faithful replica stays exactly Dataiku's input
        df = pd.concat([df, pd.read_csv(extra).drop_duplicates()], ignore_index=True)
    df = df.drop(columns=["broca_dmn_ratio", "lang_cog_ratio", "composite_load"])
    for name in ["nlp_scores", "visual_scores", "gpt2_scores"]:
        df = df.merge(read(name), on=KEY, how="left")
    return df


def zscore(df: pd.DataFrame, expanding: bool) -> pd.DataFrame:
    # Stable sort keeps duplicate rows in file order (Dataiku's tie order is unspecified).
    df = df.sort_values(KEY, kind="stable").reset_index(drop=True)
    g = df.groupby("lecture_id", sort=False)
    for col in ROI + SCORES:
        if expanding:
            avg = g[col].expanding().mean().reset_index(level=0, drop=True)
            std = g[col].expanding().std().reset_index(level=0, drop=True)
        else:
            avg, std = g[col].transform("mean"), g[col].transform("std")
        df[f"{col}_avg"], df[f"{col}_stddev"] = avg, std
        df[f"{col}_z"] = (df[col] - avg) / std.where(std > 1e-6, 1.0)  # NaN std -> 1, like Dataiku's if()
    df = df.rename(columns={"mPFC_activation_z": "mPFC_z"})
    df["visual_complexity_z"] = df[["entropy_z", "edge_density_z", "optical_flow_z"]].mean(axis=1, skipna=False)
    df[TARGET] = 0.5 * df["gpt2_perplexity_z"] + 0.5 * df["visual_complexity_z"]
    return df


def split(df: pd.DataFrame, split_file: Path):
    s = pd.read_csv(split_file).set_index("lecture_id")
    cols = ["lecture_id", "second", "band", "duration_s"] + FEATURES + [TARGET, "gpt2_perplexity_z", "visual_complexity_z"]
    out = {}
    for name in ["train", "test"]:
        copies = df.lecture_id.map(s[f"{name}_copies"]).fillna(0).astype(int)
        out[name] = df.loc[df.index.repeat(copies), cols].reset_index(drop=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["faithful", "clean"], default="faithful")
    ap.add_argument("--z", choices=["expanding", "whole"], default="expanding",
                    help="expanding = Dataiku behaviour (causal); whole = whole-lecture mean/std")
    args = ap.parse_args()
    faithful = args.mode == "faithful"

    df = zscore(load(dedup=not faithful), expanding=args.z == "expanding")

    out_dir = ROOT / "data" / "build" / (args.mode + ("" if args.z == "expanding" else f"_{args.z}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "analytical.csv", index=False)
    for name, part in split(df, ROOT / "splits" / f"{args.mode}.csv").items():
        part.to_csv(out_dir / f"{name}.csv", index=False)
        print(f"{name}: {len(part):,} rows, {part.lecture_id.nunique()} lectures")
    print(f"analytical: {len(df):,} rows, {df.lecture_id.nunique()} lectures -> {out_dir}")


if __name__ == "__main__":
    main()
