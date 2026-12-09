# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub>=0.23.0", "pandas", "textstat", "python-dotenv"]
# ///
"""
compute_nlp_scores.py — per-second windowed NLP difficulty scores from Whisper TSVs.

For each second s (from 3 to duration_s), computes Flesch-Kincaid grade level over
the 60-second trailing window of speech [s-60, s). Seconds with fewer than 10 words
in the window are left null and forward/backward-filled.

Output: ./output/nlp_scores.csv
    lecture_id | second | nlp_windowed

Usage:
    uv run pipeline/compute_nlp_scores.py

Environment:
    HF_TOKEN — HuggingFace token with read access to AndriiMazurchuk/PUM-clips

Resume: lectures already present in output/nlp_scores.csv are skipped.
Writes incrementally — one lecture appended at a time, crash-safe.
On finish, uploads nlp_scores.csv to HF dataset repo.
"""

import os
import sys
import csv
import tempfile
import pandas as pd
import textstat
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
OUTPUT_PATH     = Path('./output/nlp_scores.csv')

WINDOW_S   = 60   # trailing window size in seconds
MIN_WORDS  = 10   # minimum words needed to compute FK grade
TRIM_START = 3    # skip first N seconds — matches TRIBE output trim

OUTPUT_COLS = ['lecture_id', 'second', 'nlp_windowed']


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


def load_tsv(tsv_path: str) -> pd.DataFrame:
    # keep_default_na=False: transcript words like "None" / "null" are text, not NaN
    # (they crashed ' '.join and left 28 lectures unscored in the original run)
    df = pd.read_csv(tsv_path, sep='\t', header=0, keep_default_na=False)
    df.columns = [c.lower().strip() for c in df.columns]
    df['start_s'] = df['start'].astype(float)
    return df


def windowed_scores(tsv_df: pd.DataFrame, duration_s: float) -> pd.DataFrame:
    seconds = range(TRIM_START, int(duration_s) + 1)
    scores  = {}

    for s in seconds:
        mask  = (tsv_df['start_s'] >= s - WINDOW_S) & (tsv_df['start_s'] < s)
        words = tsv_df.loc[mask, 'text'].tolist()
        if len(words) >= MIN_WORDS:
            scores[s] = textstat.flesch_kincaid_grade(' '.join(words))
        else:
            scores[s] = None

    series = pd.Series(scores, name='nlp_windowed').ffill().bfill()
    result = series.reset_index()
    result.columns = ['second', 'nlp_windowed']
    result['nlp_windowed'] = result['nlp_windowed'].round(4)
    return result


def append_rows(rows: pd.DataFrame, write_header: bool):
    rows.to_csv(OUTPUT_PATH, mode='a', header=write_header, index=False)


def upload_to_hf():
    api = HfApi(token=HF_TOKEN)
    api.upload_file(
        path_or_fileobj=str(OUTPUT_PATH),
        path_in_repo='nlp_scores.csv',
        repo_id=HF_OUTPUT_REPO,
        repo_type='dataset',
        commit_message='Upload nlp_scores.csv',
    )
    print(f'[HF] nlp_scores.csv uploaded to {HF_OUTPUT_REPO}')


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    already_done: set[str] = set()
    write_header = True

    if OUTPUT_PATH.exists():
        existing     = pd.read_csv(OUTPUT_PATH, usecols=['lecture_id'])
        already_done = set(existing['lecture_id'].unique())
        write_header = False
        print(f'Resuming — {len(already_done)} lectures already scored, skipping them')

    tmp_dir  = tempfile.mkdtemp(prefix='nlp_scores_')
    print('Fetching manifest from HF...')
    manifest = fetch_manifest(tmp_dir)
    print(f'Manifest: {len(manifest)} lectures')

    ok = fail = skip = 0

    for idx, row in manifest.iterrows():
        lecture_id   = row['lecture_id']
        duration_s   = float(row['duration_s'])
        tsv_filename = Path(str(row['filename'])).stem + '.tsv'

        prefix = f'[{idx+1:>3}/{len(manifest)}] {lecture_id}'

        if lecture_id in already_done:
            print(f'{prefix}  SKIP')
            skip += 1
            continue

        print(f'{prefix}', end='  ', flush=True)

        try:
            local_tsv = hf_hub_download(
                repo_id=HF_SOURCE_REPO,
                filename=tsv_filename,
                repo_type='dataset',
                token=HF_TOKEN,
                local_dir=tmp_dir,
                force_download=False,
            )
            tsv_df = load_tsv(local_tsv)
            scores = windowed_scores(tsv_df, duration_s)
            scores.insert(0, 'lecture_id', lecture_id)

            append_rows(scores, write_header)
            write_header = False

            valid = scores['nlp_windowed'].notna().sum()
            print(f'OK — {len(scores)} seconds, {valid} scored')
            ok += 1

        except Exception as e:
            print(f'FAILED — {e}')
            fail += 1

    if ok == 0 and not already_done:
        print('No rows produced. Check manifest and HF access.')
        sys.exit(1)

    print(f'\nnlp_scores.csv -> {OUTPUT_PATH}')
    print(f'ok={ok}  skip={skip}  fail={fail}')

    upload_to_hf()


if __name__ == '__main__':
    main()
