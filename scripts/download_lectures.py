# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "yt-dlp",
#   "huggingface_hub>=0.23.0",
#   "hf-transfer>=0.1.4",
#   "pandas",
#   "pyyaml",
#   "python-dotenv",
# ]
# ///
"""
download_lectures.py — download and upload lectures to HuggingFace.

FLOW PER VIDEO
--------------
  1. Check if already on HF (via file list fetched at startup) -> skip if yes.
  2. yt-dlp download -> clips/{lecture_id}.mp4
  3. Append row (NLP columns null) to enriched_manifest.csv.
  4. Queue MP4 for HF upload; commit every UPLOAD_BATCH_SIZE videos.
  5. At end: flush remaining files, push enriched_manifest.csv to HF.

NOTE: This script collects MP4s only. Whisper transcripts (TSVs) were made by the original
notebook (archive/course-2026/pipeline.ipynb; not ported yet), TRIBE activations by
pipeline/tribe_inference.py, and text scores by pipeline/compute_*.py.

RESUME SAFETY
-------------
  Primary skip: lecture_id already in enriched_manifest.csv.
  Secondary skip: MP4 filename already in HF repo file list.
  Re-running after any interruption is safe.

USAGE
-----
  uv run scripts/download_lectures.py
"""

import os
import re
import csv
import time
from pathlib import Path

import yaml
import yt_dlp
from dotenv import load_dotenv
from huggingface_hub import HfApi, CommitOperationAdd
from huggingface_hub.utils import HfHubHTTPError

load_dotenv()  # reads .env from cwd or any parent directory

# ============================================================
# CONFIG — all values read from environment variables.
# Copy .env.example to .env and fill in your values, or
# export them in your shell before running.
# ============================================================

def _load_hf_token() -> str:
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
HF_REPO_ID   = os.environ.get('HF_SOURCE_REPO', 'AndriiMazurchuk/PUM-clips')
HF_REPO_TYPE = 'dataset'

# ============================================================
# PATHS
# ============================================================
_DEFAULT_CLIPS = str(Path(__file__).parent.parent / 'tmp' / 'downloads')
CLIPS_DIR     = os.environ.get('CLIPS_DIR', _DEFAULT_CLIPS)
MANIFEST_PATH = os.environ.get('MANIFEST_PATH', os.path.join(CLIPS_DIR, 'enriched_manifest.csv'))
COOKIES_PATH  = os.environ.get('COOKIES_PATH', os.path.join(CLIPS_DIR, 'cookies.txt'))

os.makedirs(CLIPS_DIR, exist_ok=True)

UPLOAD_BATCH_SIZE = 5
MAX_RETRIES       = 5

# ============================================================
# DOWNLOAD CONFIG
# ============================================================
# VIDEOS_PER_PLAYLIST is now loaded from playlists.yaml (overridable via env var above)
VIDEO_QUALITY       = 'best[height<=480]/best[height<=360]/best'
SLEEP_BETWEEN       = 4
MIN_SIZE_MB         = 1.0

# ============================================================
# MANIFEST FIELDS
# ============================================================
BASE_FIELDS = [
    'lecture_id', 'title', 'url', 'source_name', 'difficulty',
    'band', 'topic', 'duration_s', 'tags', 'description', 'filename',
]
NLP_FIELDS = [
    'nlp_float_label', 'speech_rate_wpm', 'speech_density',
    'mean_pause_s', 'ttr', 'rare_word_rate',
]
MANIFEST_FIELDS = BASE_FIELDS + NLP_FIELDS

# ============================================================
# SOURCES — loaded from playlists.yaml at repo root
# Edit playlists.yaml to add, remove, or change playlists.
# ============================================================
_PLAYLISTS_FILE = Path(__file__).parent.parent / 'playlists.yaml'
if not _PLAYLISTS_FILE.exists():
    raise FileNotFoundError(f'playlists.yaml not found at {_PLAYLISTS_FILE}')

with open(_PLAYLISTS_FILE, encoding='utf-8') as _f:
    _playlist_config = yaml.safe_load(_f)

SOURCES = _playlist_config['playlists']
VIDEOS_PER_PLAYLIST = int(os.environ.get(
    'VIDEOS_PER_PLAYLIST',
    _playlist_config.get('videos_per_playlist', 20)
))


# ============================================================
# HF UPLOAD HELPERS
# ============================================================

def parse_retry_after(error_str: str) -> int:
    m = re.search(r'Retry after (\d+) seconds', error_str)
    if m:
        return int(m.group(1)) + 5
    m = re.search(r'retry this action in (\d+) minutes', error_str)
    if m:
        return int(m.group(1)) * 60 + 30
    return 300


def commit_batch(api: HfApi, file_paths: list[str], label: str) -> bool:
    operations = [
        CommitOperationAdd(
            path_in_repo=os.path.basename(p),
            path_or_fileobj=p,
        )
        for p in file_paths
    ]
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            api.create_commit(
                repo_id=HF_REPO_ID,
                repo_type=HF_REPO_TYPE,
                operations=operations,
                commit_message=f'Upload {label}',
                token=HF_TOKEN,
            )
            return True
        except HfHubHTTPError as e:
            err = str(e)
            if '429' in err or 'rate limit' in err.lower():
                wait = parse_retry_after(err)
                print(f'  [HF] Rate limit -- waiting {wait}s (attempt {attempt}/{MAX_RETRIES})')
                time.sleep(wait)
            else:
                wait = 30 * attempt
                print(f'  [HF] HTTP error attempt {attempt}/{MAX_RETRIES}: {e}')
                if attempt < MAX_RETRIES:
                    time.sleep(wait)
        except Exception as e:
            wait = 30 * attempt
            print(f'  [HF] Error attempt {attempt}/{MAX_RETRIES}: {type(e).__name__}: {e}')
            if attempt < MAX_RETRIES:
                time.sleep(wait)
    print(f'  [HF] FAILED after {MAX_RETRIES} attempts: {label}')
    return False


def push_manifest(api: HfApi):
    try:
        api.upload_file(
            path_or_fileobj=MANIFEST_PATH,
            path_in_repo='enriched_manifest.csv',
            repo_id=HF_REPO_ID,
            repo_type=HF_REPO_TYPE,
            commit_message='Update enriched_manifest.csv',
            token=HF_TOKEN,
        )
        print('[HF] enriched_manifest.csv pushed.')
    except Exception as e:
        print(f'[HF] Failed to push manifest: {e}')


# ============================================================
# DOWNLOAD HELPERS
# ============================================================

def cookie_opts():
    if os.path.exists(COOKIES_PATH):
        return {'cookiefile': COOKIES_PATH}
    return {'cookiesfrombrowser': ('chrome',)}


def load_manifest() -> set:
    if not os.path.exists(MANIFEST_PATH):
        return set()
    with open(MANIFEST_PATH, newline='', encoding='utf-8') as f:
        return {row['lecture_id'] for row in csv.DictReader(f)}


def append_manifest(row: dict):
    write_header = not os.path.exists(MANIFEST_PATH)
    with open(MANIFEST_PATH, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


class _YTLogger:
    """Routes yt-dlp warnings and errors to stdout so monitoring agents see them."""
    def debug(self, msg):
        if msg.startswith('[debug]'):
            return
        print(f'  [yt-dlp] {msg}')
    def warning(self, msg):
        print(f'  [yt-dlp WARNING] {msg}')
    def error(self, msg):
        print(f'  [yt-dlp ERROR] {msg}')


def fetch_playlist_entries(url, n):
    opts = {
        'flat_playlist':  True,
        'quiet':          True,
        'no_warnings':    False,   # surface warnings (e.g. login required)
        'ignoreerrors':   True,
        'logger':         _YTLogger(),
        'sleep_interval': SLEEP_BETWEEN,
        **cookie_opts(),
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    if not info:
        return []
    return [e for e in info.get('entries', []) if e][:n]


def fetch_video_info(video_url):
    opts = {
        'quiet':        True,
        'no_warnings':  False,
        'ignoreerrors': True,
        'logger':       _YTLogger(),
        **cookie_opts(),
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(video_url, download=False)


def download_video(video_url, lecture_id) -> str | None:
    out_path = os.path.join(CLIPS_DIR, f'{lecture_id}.mp4')
    opts = {
        'format':             VIDEO_QUALITY,
        'outtmpl':            out_path,
        'quiet':              True,
        'no_warnings':        False,
        'ignoreerrors':       True,
        'logger':             _YTLogger(),
        'sleep_interval':     SLEEP_BETWEEN,
        'max_sleep_interval': SLEEP_BETWEEN + 3,
        **cookie_opts(),
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([video_url])

    if not os.path.exists(out_path):
        return None

    size_mb = os.path.getsize(out_path) / 1_000_000
    if size_mb < MIN_SIZE_MB:
        os.remove(out_path)
        print(f'[CORRUPT -- {size_mb:.2f} MB, deleted]', end=' ')
        return None

    return out_path


# ============================================================
# MAIN
# ============================================================

os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
api = HfApi(token=HF_TOKEN)

print('Fetching HF repo file list...')
try:
    existing_on_hf = set(api.list_repo_files(
        repo_id=HF_REPO_ID, repo_type=HF_REPO_TYPE, token=HF_TOKEN
    ))
    print(f'Files already on HF: {len(existing_on_hf)}')
except Exception as e:
    print(f'WARNING: Could not fetch HF file list ({e}). HF-based skips disabled.')
    existing_on_hf = set()

already_in_manifest = load_manifest()

downloaded  = 0
skipped     = 0
failed      = []
hf_uploaded = 0

pending_upload: list[str] = []

# Queue MP4s that are on disk but not yet on HF
for lecture_id in already_in_manifest:
    filename = f'{lecture_id}.mp4'
    local    = os.path.join(CLIPS_DIR, filename)
    if filename not in existing_on_hf and os.path.exists(local):
        pending_upload.append(local)
        print(f'[QUEUE] {filename} -- on disk, not yet on HF')

total = len(SOURCES) * VIDEOS_PER_PLAYLIST
print(f'\n{len(SOURCES)} playlists | up to {VIDEOS_PER_PLAYLIST} each | ~{total} total')
print(f'Already in manifest: {len(already_in_manifest)} | Files on HF: {len(existing_on_hf)}\n')


def flush_upload_queue(force: bool = False):
    global pending_upload, hf_uploaded
    while len(pending_upload) >= UPLOAD_BATCH_SIZE or (force and pending_upload):
        batch     = pending_upload[:UPLOAD_BATCH_SIZE]
        remaining = pending_upload[UPLOAD_BATCH_SIZE:]
        names     = ', '.join(os.path.basename(p) for p in batch)
        print(f'  [HF] Committing {len(batch)} files: {names}')
        ok = commit_batch(api, batch, f'{len(batch)} files')
        if ok:
            hf_uploaded += len(batch)
            for p in batch:
                existing_on_hf.add(os.path.basename(p))
                try:
                    os.remove(p)
                except OSError:
                    pass
            print(f'  [HF] OK -- {hf_uploaded} total uploaded this session')
        pending_upload = remaining
        if not ok:
            break


for src_idx, src in enumerate(SOURCES):
    print(f'[{src_idx+1}/{len(SOURCES)}] {src["name"]}  '
          f'(difficulty={src["difficulty"]} | {src["band"]})')

    # Skip YouTube entirely if this source already has its full quota in the manifest.
    # lecture_ids for this source are prefixed with '{src_idx+1:02d}_'.
    src_prefix = f'{src_idx+1:02d}_'
    src_done   = sum(1 for lid in already_in_manifest if lid.startswith(src_prefix))
    if src_done >= VIDEOS_PER_PLAYLIST:
        print(f'  [SKIP -- all {src_done} videos already in manifest, no YouTube requests needed]')
        skipped += src_done
        continue

    entries = fetch_playlist_entries(src['playlist_url'], VIDEOS_PER_PLAYLIST)
    if not entries:
        print(f'  [ERROR] Playlist returned 0 entries -- likely rate-limited, blocked, or login required.')
        print(f'  [ERROR] URL: {src["playlist_url"]}')
        failed.append(f'[PLAYLIST EMPTY] {src["name"]}')
        continue
    print(f'  {len(entries)} videos in playlist')

    for vid_idx, entry in enumerate(entries):
        video_id   = entry.get('id', f'unknown_{vid_idx}')
        lecture_id = f'{src_idx+1:02d}_{vid_idx+1:03d}_{video_id}'
        filename   = f'{lecture_id}.mp4'
        title      = (entry.get('title') or video_id)[:80]

        print(f'  [{vid_idx+1}/{len(entries)}] {title}', end=' ', flush=True)

        # Already fully done
        if lecture_id in already_in_manifest and filename in existing_on_hf:
            print('[SKIP -- on HF]')
            skipped += 1
            continue

        local_path = os.path.join(CLIPS_DIR, filename)
        if lecture_id in already_in_manifest and os.path.exists(local_path):
            print('[SKIP -- in manifest, queued for HF upload]')
            skipped += 1
            pending_upload.append(local_path)
            flush_upload_queue()
            continue

        # Fetch full metadata
        video_url = (entry.get('webpage_url') or
                     f'https://www.youtube.com/watch?v={video_id}')
        info = fetch_video_info(video_url)
        if not info:
            print('[FAILED -- could not fetch metadata]')
            failed.append(f'[{src["name"]}] {title}')
            continue

        duration_s  = info.get('duration') or 0
        tags        = ', '.join(info.get('tags') or [])[:300]
        description = (info.get('description') or '')[:500].replace('\n', ' ')

        # Download
        t0   = time.time()
        path = download_video(video_url, lecture_id)
        elapsed = time.time() - t0

        if not path:
            print('[FAILED -- download]')
            failed.append(f'[{src["name"]}] {title}')
            continue

        size_mb = os.path.getsize(path) / 1_000_000
        print(f'[{size_mb:.0f}MB {elapsed:.0f}s]')

        # NLP columns left null -- pipeline.ipynb handles Whisper + NLP on Colab GPU
        append_manifest({
            'lecture_id':  lecture_id,
            'title':       title,
            'url':         video_url,
            'source_name': src['name'],
            'difficulty':  src['difficulty'],
            'band':        src['band'],
            'topic':       src['topic'],
            'duration_s':  duration_s,
            'tags':        tags,
            'description': description,
            'filename':    filename,
            **{col: None for col in NLP_FIELDS},
        })
        already_in_manifest.add(lecture_id)
        downloaded += 1

        pending_upload.append(path)
        flush_upload_queue()

# Flush remaining and push manifest
flush_upload_queue(force=True)
push_manifest(api)

print(f'\n{"=" * 60}')
print(f'Done.  Downloaded: {downloaded} | Skipped: {skipped} | '
      f'Failed: {len(failed)} | HF uploaded: {hf_uploaded}')
if failed:
    print('\nFailed:')
    for item in failed:
        print(f'  {item}')
