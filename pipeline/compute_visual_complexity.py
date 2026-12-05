# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "huggingface_hub>=0.23.0",
#   "pandas",
#   "opencv-python-headless",
#   "numpy",
#   "python-dotenv",
# ]
# ///
"""
compute_visual_complexity.py — per-second visual complexity metrics from MP4s.

Downloads each lecture MP4 from HuggingFace, extracts one frame per second,
and computes three metrics:

  entropy       — Shannon entropy of the grayscale frame histogram.
                  High entropy = complex, dense visual (equations, diagrams).
                  Low entropy = simple visual (talking head, blank background).

  edge_density  — Fraction of pixels classified as edges by Canny detector,
                  normalized to [0, 1]. High = structural complexity on screen
                  (formulas, code, detailed diagrams).

  optical_flow  — Mean magnitude of dense optical flow between frame t and t-1.
                  High = fast animation or slide transitions. Zero at first frame.

Output: ./output/visual_scores.csv
    lecture_id | second | entropy | edge_density | optical_flow

Usage:
    uv run pipeline/compute_visual_complexity.py

Environment:
    HF_TOKEN — HuggingFace token with read access to AndriiMazurchuk/PUM-clips

Resume: lectures already present in output/visual_scores.csv are skipped.
Writes incrementally — one lecture appended at a time, crash-safe.
MP4s are downloaded one at a time and deleted immediately after processing.
On finish, uploads visual_scores.csv to HF dataset repo.
"""

import os
import sys
import tempfile
import shutil
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download, HfApi

load_dotenv()

def _load_hf_token() -> str:
    token = os.environ.get('HF_TOKEN')
    if token:
        return token
    token_file = Path.home() / '.hf_token'
    if token_file.exists():
        return token_file.read_text().strip()
    raise RuntimeError('HF_TOKEN not set and ~/.hf_token not found')

HF_TOKEN       = _load_hf_token()
HF_SOURCE_REPO = os.environ.get('HF_SOURCE_REPO', 'AndriiMazurchuk/PUM-clips')
HF_OUTPUT_REPO = os.environ.get('HF_OUTPUT_REPO', 'AndriiMazurchuk/TribeV2-Lectures')
OUTPUT_PATH     = Path('./output/visual_scores.csv')

TRIM_START   = 3
CANNY_LOW    = 50
CANNY_HIGH   = 150
FRAME_RESIZE = (320, 180)  # downsample before processing — 4x speedup, same signal

OUTPUT_COLS = ['lecture_id', 'second', 'entropy', 'edge_density', 'optical_flow']


def fetch_manifest(tmp_dir: str) -> pd.DataFrame:
    path = hf_hub_download(
        repo_id=HF_SOURCE_REPO,
        filename='enriched_manifest.csv',
        repo_type='dataset',
        token=HF_TOKEN,
        local_dir=tmp_dir,
        force_download=True,
    )
    return pd.read_csv(path)


def frame_entropy(gray: np.ndarray) -> float:
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist = hist / hist.sum()
    hist = hist[hist > 0]
    return float(-np.sum(hist * np.log2(hist)))


def frame_edge_density(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
    return float(edges.sum() / 255) / edges.size


def optical_flow_magnitude(prev_gray: np.ndarray | None,
                           curr_gray: np.ndarray) -> float:
    if prev_gray is None:
        return 0.0
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray,
        None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    return float(mag.mean())


def extract_metrics(mp4_path: str, duration_s: float) -> pd.DataFrame:
    cap = cv2.VideoCapture(mp4_path)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open {mp4_path}')

    fps       = cap.get(cv2.CAP_PROP_FPS) or 25.0
    rows      = []
    prev_gray = None

    for second in range(TRIM_START, int(duration_s) + 1):
        frame_idx = int(second * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            rows.append({
                'second': second,
                'entropy': float('nan'),
                'edge_density': float('nan'),
                'optical_flow': float('nan'),
            })
            prev_gray = None
            continue

        frame = cv2.resize(frame, FRAME_RESIZE)
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        rows.append({
            'second':       second,
            'entropy':      round(frame_entropy(gray), 4),
            'edge_density': round(frame_edge_density(gray), 6),
            'optical_flow': round(optical_flow_magnitude(prev_gray, gray), 4),
        })
        prev_gray = gray

    cap.release()
    df = pd.DataFrame(rows)
    for col in ['entropy', 'edge_density', 'optical_flow']:
        df[col] = df[col].ffill().bfill()
    return df


def append_rows(rows: pd.DataFrame, write_header: bool):
    rows.to_csv(OUTPUT_PATH, mode='a', header=write_header, index=False)


def upload_to_hf():
    api = HfApi(token=HF_TOKEN)
    api.upload_file(
        path_or_fileobj=str(OUTPUT_PATH),
        path_in_repo='visual_scores.csv',
        repo_id=HF_OUTPUT_REPO,
        repo_type='dataset',
        commit_message='Upload visual_scores.csv',
    )
    print(f'[HF] visual_scores.csv uploaded to {HF_OUTPUT_REPO}')


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    already_done: set[str] = set()
    write_header = True

    if OUTPUT_PATH.exists():
        existing     = pd.read_csv(OUTPUT_PATH, usecols=['lecture_id'])
        already_done = set(existing['lecture_id'].unique())
        write_header = False
        print(f'Resuming — {len(already_done)} lectures already scored, skipping them')

    tmp_dir = tempfile.mkdtemp(prefix='visual_scores_')
    print('Fetching manifest from HF...')
    manifest = fetch_manifest(tmp_dir)
    print(f'Manifest: {len(manifest)} lectures')

    ok = fail = skip = 0

    try:
        for idx, row in manifest.iterrows():
            lecture_id = row['lecture_id']
            duration_s = float(row['duration_s'])
            filename   = str(row['filename'])

            prefix = f'[{idx+1:>3}/{len(manifest)}] {lecture_id}'

            if lecture_id in already_done:
                print(f'{prefix}  SKIP')
                skip += 1
                continue

            print(f'{prefix}', end='  ', flush=True)

            local_mp4 = None
            try:
                local_mp4 = hf_hub_download(
                    repo_id=HF_SOURCE_REPO,
                    filename=filename,
                    repo_type='dataset',
                    token=HF_TOKEN,
                    local_dir=tmp_dir,
                    force_download=False,
                )
                metrics = extract_metrics(local_mp4, duration_s)
                metrics.insert(0, 'lecture_id', lecture_id)

                append_rows(metrics, write_header)
                write_header = False

                print(f'OK — {len(metrics)} seconds')
                ok += 1

            except Exception as e:
                print(f'FAILED — {e}')
                fail += 1

            finally:
                if local_mp4 and os.path.exists(local_mp4):
                    try:
                        os.remove(local_mp4)
                    except OSError:
                        pass

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if ok == 0 and not already_done:
        print('No rows produced. Check manifest and HF access.')
        sys.exit(1)

    print(f'\nvisual_scores.csv -> {OUTPUT_PATH}')
    print(f'ok={ok}  skip={skip}  fail={fail}')

    upload_to_hf()


if __name__ == '__main__':
    main()
