# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub>=0.23", "numpy", "pandas", "pyarrow", "nilearn"]
# ///
"""
extract_features.py — richer brain features from raw TRIBE v2 activations.

Streams activations_raw/<lecture_id>.npy ([T x 20484] fsaverage5, row = second) from
HF_OUTPUT_REPO one file at a time and writes, per lecture and second:
    roi_<name>     the 7 report ROIs, recomputed (roi_vertices.npz) — verification
    p_<parcel>     mean activation in each Destrieux parcel, left/right separately (~148)

Output: <out>/brain_features.parquet  (lecture_id, second, roi_*, p_*)

Usage:
    uv run pipeline/extract_features.py --limit 2      # smoke test
    uv run pipeline/extract_features.py                # all lectures (~29 GB streamed)
"""
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
ON_KAGGLE = Path("/kaggle/input").exists()
REPO = os.environ.get("HF_OUTPUT_REPO", "AndriiMazurchuk/TribeV2-Lectures")


def roi_file() -> Path:
    if ON_KAGGLE:
        return next(Path("/kaggle/input").rglob("roi_vertices.npz"))
    return ROOT / "data" / "source" / "roi_vertices.npz"


def parcel_matrix():
    """Averaging matrix [20484 x P] for Destrieux parcels (fsaverage5, left then right)."""
    from nilearn.datasets import fetch_atlas_surf_destrieux
    atlas = fetch_atlas_surf_destrieux()
    names = [n.decode() if isinstance(n, bytes) else n for n in atlas["labels"]]
    cols, labels = [], []
    for hemi, lab in [("L", atlas["map_left"]), ("R", atlas["map_right"])]:
        offset = 0 if hemi == "L" else len(atlas["map_left"])
        for i, name in enumerate(names):
            idx = np.flatnonzero(lab == i)
            if name in ("Unknown", "Medial_wall") or len(idx) == 0:
                continue
            col = np.zeros(2 * len(lab), dtype=np.float32)
            col[idx + offset] = 1 / len(idx)
            cols.append(col)
            labels.append(f"p_{hemi}_{name}")
    return np.stack(cols, axis=1), labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path,
                    default=Path("/kaggle/working/results") if ON_KAGGLE else ROOT / "data" / "build")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
                   if f.startswith("activations_raw/") and f.endswith(".npy"))[: args.limit]
    A, parcel_names = parcel_matrix()
    rois = dict(np.load(roi_file()))
    print(f"{len(files)} lectures, {len(parcel_names)} parcels")

    parts = []
    for i, f in enumerate(files):
        path = hf_hub_download(REPO, f, repo_type="dataset", local_dir="/tmp/npy" if ON_KAGGLE else ROOT / "data" / "npy")
        x = np.load(path)
        df = pd.DataFrame(x @ A, columns=parcel_names)
        for name, idx in rois.items():
            df[f"roi_{name}"] = x[:, idx].mean(1)
        df["roi_global"] = x.mean(1)
        df.insert(0, "second", np.arange(len(x)))
        df.insert(0, "lecture_id", Path(f).stem)
        parts.append(df.astype({c: "float32" for c in df.columns[2:]}))
        if ON_KAGGLE:
            os.remove(path)  # keep disk flat: 29 GB total
        print(f"[{i + 1}/{len(files)}] {Path(f).stem} {x.shape}", flush=True)

    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(args.out / "brain_features.parquet", index=False)
    print("wrote", args.out / "brain_features.parquet", out.shape)


if __name__ == "__main__":
    main()
