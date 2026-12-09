# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "huggingface_hub>=0.23.0",
#   "pandas",
#   "torch",
#   "transformers>=4.40.0",
#   "python-dotenv",
# ]
# ///
"""
compute_gpt2_perplexity.py — per-second GPT-2 perplexity from Whisper TSVs.

For each second s (from TRIM_START to duration_s), computes GPT-2 cross-entropy
perplexity over the 60-second trailing window of speech [s-60, s). Higher perplexity
means the model found the text surprising/novel — proxy for conceptual density and
information load beyond surface readability.

Seconds with fewer than MIN_WORDS words use NaN, filled forward then backward.

Output: gpt2_scores.csv
    lecture_id | second | gpt2_perplexity

Usage:
    uv run pipeline/compute_gpt2_perplexity.py

Resume: lectures already present in gpt2_scores.csv are skipped.

GPU note: runs on CPU by default. Set DEVICE = 'cuda' for Colab GPU — ~10x faster.
"""

import os
import sys
import math
import tempfile
import pandas as pd
import torch
from pathlib import Path
from dotenv import load_dotenv
from transformers import GPT2TokenizerFast, GPT2LMHeadModel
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
OUTPUT_PATH     = Path('./output/gpt2_scores.csv')

WINDOW_S   = 60    # trailing window in seconds
MIN_WORDS  = 10    # minimum words to attempt scoring
TRIM_START = 3     # matches TRIBE output trim
MAX_TOKENS = 512   # GPT-2 context limit; long windows are truncated from the left
DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'


def load_model():
    print(f'Loading GPT-2 on {DEVICE}...')
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    model     = GPT2LMHeadModel.from_pretrained('gpt2').to(DEVICE)
    model.eval()
    return tokenizer, model


def perplexity(text: str, tokenizer, model) -> float:
    tokens = tokenizer(text, return_tensors='pt', truncation=True, max_length=MAX_TOKENS)
    input_ids = tokens['input_ids'].to(DEVICE)
    if input_ids.shape[1] < 2:
        return float('nan')
    with torch.no_grad():
        loss = model(input_ids, labels=input_ids).loss
    return math.exp(loss.item())


def load_tsv(path: str) -> pd.DataFrame:
    # keep_default_na=False: transcript words like "None" / "null" are text, not NaN
    # (they crashed ' '.join and left 28 lectures unscored in the original run)
    df = pd.read_csv(path, sep='\t', header=0, keep_default_na=False)
    df.columns = [c.lower().strip() for c in df.columns]
    df['start_s'] = df['start'].astype(float)
    return df


def windowed_perplexity(tsv_df: pd.DataFrame, duration_s: float,
                        tokenizer, model) -> pd.DataFrame:
    seconds = range(TRIM_START, int(duration_s) + 1)
    scores  = {}

    for s in seconds:
        mask  = (tsv_df['start_s'] >= s - WINDOW_S) & (tsv_df['start_s'] < s)
        words = tsv_df.loc[mask, 'text'].tolist()
        if len(words) >= MIN_WORDS:
            scores[s] = perplexity(' '.join(words), tokenizer, model)
        else:
            scores[s] = None

    series = pd.Series(scores, name='gpt2_perplexity').ffill().bfill()
    result = series.reset_index()
    result.columns = ['second', 'gpt2_perplexity']
    result['gpt2_perplexity'] = result['gpt2_perplexity'].round(4)
    return result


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


def append_rows(rows: pd.DataFrame, write_header: bool):
    rows.to_csv(OUTPUT_PATH, mode='a', header=write_header, index=False)


def upload_to_hf():
    api = HfApi(token=HF_TOKEN)
    api.upload_file(
        path_or_fileobj=str(OUTPUT_PATH),
        path_in_repo='gpt2_scores.csv',
        repo_id=HF_OUTPUT_REPO,
        repo_type='dataset',
        commit_message='Upload gpt2_scores.csv',
    )
    print(f'[HF] gpt2_scores.csv uploaded to {HF_OUTPUT_REPO}')


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    already_done: set[str] = set()
    write_header = True

    if OUTPUT_PATH.exists():
        existing     = pd.read_csv(OUTPUT_PATH, usecols=['lecture_id'])
        already_done = set(existing['lecture_id'].unique())
        write_header = False
        print(f'Resuming — {len(already_done)} lectures already scored, skipping them')

    tokenizer, model = load_model()
    tmp_dir = tempfile.mkdtemp(prefix='gpt2_scores_')
    print('Fetching manifest from HF...')
    manifest = fetch_manifest(tmp_dir)
    print(f'Manifest: {len(manifest)} lectures | device: {DEVICE}')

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
            scores = windowed_perplexity(tsv_df, duration_s, tokenizer, model)
            scores.insert(0, 'lecture_id', lecture_id)

            append_rows(scores, write_header)
            write_header = False

            valid = scores['gpt2_perplexity'].notna().sum()
            print(f'OK — {len(scores)} seconds, {valid} scored')
            ok += 1

        except Exception as e:
            print(f'FAILED — {e}')
            fail += 1

    if ok == 0 and not already_done:
        print('No rows produced. Check manifest and HF access.')
        sys.exit(1)

    print(f'\ngpt2_scores.csv -> {OUTPUT_PATH}')
    print(f'ok={ok}  skip={skip}  fail={fail}')

    upload_to_hf()


if __name__ == '__main__':
    main()
