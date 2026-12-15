# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub>=0.23", "numpy", "pandas"]
# ///
"""
vertex_bins.py — phase 2, B1: the full TRIBE output, compact enough to train on.

Streams activations_raw/<lecture_id>.npy ([T x 20484] fsaverage5, row = second, float32, ~45 GB
total) from the public HF repo one file at a time and averages it into 10-second bins aligned to
the judge minutes: bin k = seconds [3 + 10k, 13 + 10k), so bins 6m..6m+5 are minute m. A trailing
partial bin is kept if it has >= 5 seconds. Values are raw (not z-scored), so B2 picks its own
normalisation.

Output: <out>/vertex_bins/<lecture_id>.npy  float16 [n_bins x 20484]  (~2.2 GB total)
        <out>/vertex_bins/index.csv         lecture_id, seconds, n_bins
CPU only (no GPU needed). Usage:
    uv run pipeline/vertex_bins.py --limit 2      # smoke test
    uv run pipeline/vertex_bins.py                # all lectures (Kaggle: /kaggle/working)
"""
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
ON_KAGGLE = Path("/kaggle/input").exists()
REPO = "AndriiMazurchuk/TribeV2-Lectures"
TRIM, BIN, MIN_LAST = 3, 10, 5


def bin_means(x: np.ndarray) -> np.ndarray:
    x = x[TRIM:]
    n_full, rest = divmod(len(x), BIN)
    out = x[:n_full * BIN].reshape(n_full, BIN, -1).mean(1)
    if rest >= MIN_LAST:
        out = np.vstack([out, x[n_full * BIN:].mean(0, keepdims=True)])
    return out.astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, default=Path("/kaggle/working") if ON_KAGGLE else ROOT / "data" / "build")
    args = ap.parse_args()
    out = args.out / "vertex_bins"
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path("/tmp/npy") if ON_KAGGLE else ROOT / "data" / "npy"

    files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
                   if f.startswith("activations_raw/") and f.endswith(".npy"))[: args.limit]
    rows = []
    for i, f in enumerate(files):
        lid = Path(f).stem
        path = hf_hub_download(REPO, f, repo_type="dataset", local_dir=tmp)
        x = np.load(path)
        b = bin_means(x)
        assert np.isfinite(b).all(), lid
        np.save(out / f"{lid}.npy", b)
        rows.append({"lecture_id": lid, "seconds": len(x), "n_bins": len(b)})
        if ON_KAGGLE:
            os.remove(path)  # keep disk flat
        print(f"[{i + 1}/{len(files)}] {lid} {x.shape} -> {b.shape}", flush=True)
    pd.DataFrame(rows).to_csv(out / "index.csv", index=False)
    print(f"wrote {len(rows)} lectures, {sum(r['n_bins'] for r in rows):,} bins -> {out}")


if __name__ == "__main__":
    x = np.arange(3 + 25, dtype=np.float32)[:, None].repeat(2, 1)  # 25 usable seconds -> 2 full bins + 5-s tail
    b = bin_means(x)
    assert b.shape == (3, 2) and b[0, 0] == 7.5 and b[2, 0] == 25, b  # bin 0 = seconds 3..12
    main()
