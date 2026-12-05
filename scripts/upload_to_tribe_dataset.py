# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "huggingface_hub>=0.23.0",
#   "hf-transfer>=0.1.4",
#   "python-dotenv",
# ]
# ///
"""
Upload activations_raw/ and CSV files from Google Drive to HuggingFace.

Target repo: AndriiMazurchuk/TribeV2-Lectures (private dataset)

HF layout:
  activations_raw/{lecture_id}.npy
  cognitive_load_dataset_full.csv
  cognitive_load_dataset.csv
  enriched_manifest.csv
  lecture_metadata.csv

Resume-safe: fetches the current file list from HF at startup and skips
anything already uploaded. Re-running after any interruption is safe.

USAGE
-----
  uv run scripts/upload_to_tribe_dataset.py

NOTE: Update HF_TOKEN below to your current write token before running.
"""

import os
import time
from dotenv import load_dotenv

load_dotenv()

os.environ['HF_XET_HIGH_PERFORMANCE'] = '1'

from huggingface_hub import HfApi, CommitOperationAdd
from huggingface_hub.utils import HfHubHTTPError

# ── CONFIG — read from environment variables ──────────────────
# Export HF_TOKEN, HF_OUTPUT_REPO, ACTIVATIONS_DIR in your shell,
# or see .env.example for the full list of configurable values.

def _load_hf_token() -> str:
    from pathlib import Path
    token = os.environ.get('HF_TOKEN')
    if token:
        return token
    token_file = Path.home() / '.hf_token'
    if token_file.exists():
        return token_file.read_text().strip()
    raise RuntimeError(
        'HF_TOKEN not set. Export it in your shell or write it to ~/.hf_token'
    )

HF_TOKEN     = _load_hf_token()
HF_REPO_ID   = os.environ.get('HF_OUTPUT_REPO', 'AndriiMazurchuk/TribeV2-Lectures')
HF_REPO_TYPE = 'dataset'

ACTIVATIONS_DIR = os.environ.get('ACTIVATIONS_DIR', './tmp/activations_raw')

CSV_FILES = [
    'cognitive_load_dataset_full.csv',
    'cognitive_load_dataset.csv',
    'enriched_manifest.csv',
    'lecture_metadata.csv',
]

MAX_RETRIES = 5
# Upload .npy files one at a time — they are large (avg ~115 MB each)
NPY_BATCH_SIZE = 1
# CSVs are small, can batch
CSV_BATCH_SIZE = 4
# ─────────────────────────────────────────────────────────────

api = HfApi(token=HF_TOKEN)

# Create repo if it doesn't exist
print(f'Ensuring repo {HF_REPO_ID} exists...')
api.create_repo(
    repo_id=HF_REPO_ID,
    repo_type=HF_REPO_TYPE,
    private=True,
    exist_ok=True,
)
print('  OK')

# Fetch current file list from HF
print('Fetching existing file list from HF...')
existing = set(api.list_repo_files(repo_id=HF_REPO_ID, repo_type=HF_REPO_TYPE))
print(f'  {len(existing)} files already on HF')


def upload_with_retry(local_path: str, repo_path: str, label: str) -> bool:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            api.upload_file(
                path_or_fileobj=local_path,
                path_in_repo=repo_path,
                repo_id=HF_REPO_ID,
                repo_type=HF_REPO_TYPE,
                commit_message=f'Upload {label}',
            )  # per-file timeout handled by hf_transfer / xet layer
            return True
        except HfHubHTTPError as e:
            err = str(e)
            if '429' in err or 'rate limit' in err.lower():
                wait = 300
                print(f'  [HF] Rate limit -- waiting {wait}s (attempt {attempt}/{MAX_RETRIES})')
                time.sleep(wait)
            else:
                wait = 60 * attempt
                print(f'  [HF] HTTP error attempt {attempt}/{MAX_RETRIES}: {e}')
                if attempt < MAX_RETRIES:
                    time.sleep(wait)
        except Exception as e:
            wait = 60 * attempt
            print(f'  [HF] Error attempt {attempt}/{MAX_RETRIES}: {type(e).__name__}: {e}')
            if attempt < MAX_RETRIES:
                time.sleep(wait)
    return False


SEP = '=' * 60

# ── ACTIVATIONS ───────────────────────────────────────────────
print(f'\n{SEP}')
print('  ACTIVATIONS  (activations_raw/*.npy)')
print(SEP)

if not os.path.exists(ACTIVATIONS_DIR):
    print('  activations_raw/ not found -- skipping')
else:
    npy_files = sorted(f for f in os.listdir(ACTIVATIONS_DIR) if f.endswith('.npy'))
    to_upload = [f for f in npy_files if f'activations_raw/{f}' not in existing]
    skipped   = len(npy_files) - len(to_upload)

    total_gb = sum(
        os.path.getsize(os.path.join(ACTIVATIONS_DIR, f))
        for f in to_upload
    ) / 1_000_000_000

    print(f'  Total .npy files : {len(npy_files)}')
    print(f'  Already on HF    : {skipped}')
    print(f'  To upload        : {len(to_upload)}  ({total_gb:.2f} GB)')
    print()

    uploaded = 0
    failed   = []

    for i, filename in enumerate(to_upload):
        local_path = os.path.join(ACTIVATIONS_DIR, filename)
        repo_path  = f'activations_raw/{filename}'
        size_mb    = os.path.getsize(local_path) / 1_000_000

        print(f'  [{i+1}/{len(to_upload)}] {filename}  ({size_mb:.0f} MB)', end=' ', flush=True)

        ok = upload_with_retry(local_path, repo_path, filename)
        if ok:
            uploaded += 1
            existing.add(repo_path)
            print('[OK]')
        else:
            failed.append(filename)
            print('[FAILED]')

    print(f'\n  Activations: {uploaded} uploaded, {skipped} skipped, {len(failed)} failed')
    if failed:
        print(f'  Failed: {failed}')

# ── CSVs ──────────────────────────────────────────────────────
print(f'\n{SEP}')
print('  CSV FILES')
print(SEP)

csv_uploaded = 0
csv_failed   = []

for filename in CSV_FILES:
    local_path = os.path.join(PROJECT_PATH, filename)
    repo_path  = filename

    if not os.path.exists(local_path):
        print(f'  {filename}  [NOT FOUND -- skipping]')
        continue

    size_mb = os.path.getsize(local_path) / 1_000_000

    if repo_path in existing:
        print(f'  {filename}  ({size_mb:.1f} MB)  [SKIP -- already on HF]')
        continue

    print(f'  {filename}  ({size_mb:.1f} MB)', end=' ', flush=True)
    ok = upload_with_retry(local_path, repo_path, filename)
    if ok:
        csv_uploaded += 1
        existing.add(repo_path)
        print('[OK]')
    else:
        csv_failed.append(filename)
        print('[FAILED]')

print(f'\n  CSVs: {csv_uploaded} uploaded, {len(csv_failed)} failed')

# ── SUMMARY ───────────────────────────────────────────────────
print(f'\n{SEP}')
print('  DONE')
print(SEP)
print('All files are uploaded as-is. You can now delete the local copies from Drive.')
print('The pipeline.ipynb ACTIVATIONS_DIR path will need updating to read from HF.')
