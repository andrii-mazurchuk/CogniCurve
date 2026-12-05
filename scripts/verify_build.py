# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy"]
# ///
"""
Diff data/build/faithful/ against the golden Dataiku exports in data/golden/.

Checks: per-lecture row counts, per-column max abs difference on analytical
(rows aligned by lecture_id + second + within-key order), and multiset equality of
train/test rows on the model columns. Writes results/verification_build.json.

Usage:
    uv run scripts/verify_build.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GOLD, MINE = ROOT / "data" / "golden", ROOT / "data" / "build" / "faithful"
KEY = ["lecture_id", "second"]
MODEL = ["second_normalized", "nlp_windowed", "mPFC_z", "dlPFC_activation_z", "broca_activation_z",
         "stg_activation_z", "dmn_activation_z", "insula_activation_z", "global_activation_z",
         "multimodal_label"]


def aligned(path, cols):
    df = pd.read_csv(path, usecols=KEY + cols)
    df["k"] = df.groupby(KEY).cumcount()
    return df.sort_values(KEY + ["k"]).reset_index(drop=True)


def main():
    report = {}
    gold_cols = pd.read_csv(GOLD / "cognitive_load_analytical.csv", nrows=0).columns
    cols = [c for c in gold_cols if c not in KEY + ["band"]]
    g, m = aligned(GOLD / "cognitive_load_analytical.csv", cols), aligned(MINE / "analytical.csv", cols)
    report["analytical_rows"] = {"golden": len(g), "mine": len(m)}
    report["lecture_counts_equal"] = bool(
        g.groupby("lecture_id").size().equals(m.groupby("lecture_id").size()))
    diffs = {}
    for c in cols:
        a, b = g[c].to_numpy(float), m[c].to_numpy(float)
        both_nan = np.isnan(a) & np.isnan(b)
        d = np.abs(a - b)
        d[both_nan] = 0
        diffs[c] = {"max_abs": float(np.nanmax(np.where(np.isnan(d), np.inf, d))),
                    "rows_gt_1e-4": int((np.nan_to_num(d, nan=np.inf) > 1e-4).sum())}
    report["analytical_columns"] = diffs

    for split in ["train", "test"]:
        gs = pd.read_csv(GOLD / f"cognitive_load_windowed_{split}.csv", usecols=MODEL)
        ms = pd.read_csv(MINE / f"{split}.csv", usecols=MODEL)
        h = lambda d: pd.util.hash_pandas_object(d[MODEL].round(4), index=False).value_counts()
        diff = h(gs).sub(h(ms), fill_value=0)
        report[split] = {"golden_rows": len(gs), "mine_rows": len(ms),
                         "rows_not_matched": int(diff.abs().sum())}

    out = ROOT / "results" / "verification_build.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    worst = sorted(diffs.items(), key=lambda kv: -kv[1]["rows_gt_1e-4"])[:8]
    print(json.dumps({k: v for k, v in report.items() if k != "analytical_columns"}, indent=2))
    print("worst columns:", json.dumps(dict(worst), indent=1))


if __name__ == "__main__":
    main()
