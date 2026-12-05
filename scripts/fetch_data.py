# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub>=0.23"]
# ///
"""
Download pipeline inputs from Hugging Face into data/.

    data/source/  cognitive_load_dataset_full.csv + nlp/visual/gpt2 scores, roi_vertices.npz
    data/golden/  Dataiku SESSION5 exports (analytical, windowed_train/test, predicted)

Usage:
    uv run scripts/fetch_data.py                 # source + golden
    uv run scripts/fetch_data.py --only source

Environment:
    HF_TOKEN         needed while the dataset is private
    HF_DATA_REPO     default AndriiMazurchuk/CogniCurve-goldens
"""
import argparse
import os
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--only", choices=["source", "golden"])
args = ap.parse_args()

snapshot_download(
    repo_id=os.environ.get("HF_DATA_REPO", "AndriiMazurchuk/CogniCurve-goldens"),
    repo_type="dataset",
    local_dir=ROOT / "data",
    allow_patterns=[f"{args.only}/*"] if args.only else ["source/*", "golden/*"],
    token=os.environ.get("HF_TOKEN"),
)
print("data ready in", ROOT / "data")
