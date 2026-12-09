# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub>=0.23"]
# ///
"""
Download the derived data from Hugging Face into data/ (public, no token needed).

    data/source/  per-second TRIBE ROI data, text and visual scores, manifest, atlas files
    data/golden/  the original project's Dataiku exports (to verify the faithful reproduction)
    data/build/   148-parcel brain features (brain_features*.parquet)

Usage:
    uv run scripts/fetch_data.py                  # everything (~1.9 GB)
    uv run scripts/fetch_data.py --only source build

Environment:
    HF_DATA_REPO   default AndriiMazurchuk/CogniCurve-data
"""
import argparse
import os
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="+", choices=["source", "golden", "build"])
args = ap.parse_args()

snapshot_download(
    repo_id=os.environ.get("HF_DATA_REPO", "AndriiMazurchuk/CogniCurve-data"),
    repo_type="dataset",
    local_dir=ROOT / "data",
    allow_patterns=[f"{p}/*" for p in (args.only or ["source", "golden", "build"])],
    token=os.environ.get("HF_TOKEN"),
)
print("data ready in", ROOT / "data")
