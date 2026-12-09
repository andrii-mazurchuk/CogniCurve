# /// script
# requires-python = ">=3.10"
# dependencies = ["yt-dlp", "pandas"]
# ///
"""
YouTube "Most replayed" heatmaps for every lecture: metadata only, no downloads.

YouTube shows a ~100-point heatmap of where viewers rewind and rewatch, but only on videos with
enough views. It is the one signal in this project that comes from real people, so it is used to
check how well each candidate target matches viewer behaviour (phase 2, Checkpoint A).

Values change as views accumulate, so every row records the fetch date.

Output: data/source/youtube_heatmaps.csv
    lecture_id, video_id, fetched, views, duration_s, start_s, end_s, value
    (one row per heatmap point; lectures without a heatmap get one row with value empty)

Usage:
    uv run scripts/fetch_heatmaps.py            # resumes: lectures already in the file are skipped
"""
import time
from datetime import date
from pathlib import Path
import pandas as pd
from yt_dlp import YoutubeDL

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "source" / "youtube_heatmaps.csv"
PAUSE_S = 1.5  # be polite: one metadata request every ~1.5 s

man = pd.read_csv(ROOT / "data" / "source" / "enriched_manifest.csv").drop_duplicates("lecture_id")
done = set(pd.read_csv(OUT).lecture_id) if OUT.exists() else set()
todo = man[~man.lecture_id.isin(done)]
print(f"{len(todo)} lectures to fetch ({len(done)} done)")

ydl = YoutubeDL({"quiet": True, "skip_download": True, "no_warnings": True})
today = date.today().isoformat()
for i, row in enumerate(todo.itertuples(), 1):
    try:
        info = ydl.extract_info(row.url, download=False)
        base = {"lecture_id": row.lecture_id, "video_id": info.get("id"), "fetched": today,
                "views": info.get("view_count"), "duration_s": info.get("duration")}
        pts = info.get("heatmap") or []
        rows = [{**base, "start_s": p["start_time"], "end_s": p["end_time"], "value": p["value"]} for p in pts] \
            or [{**base, "start_s": None, "end_s": None, "value": None}]
    except Exception as e:  # private/removed video, network error: record and continue
        rows = [{"lecture_id": row.lecture_id, "video_id": None, "fetched": today, "views": None,
                 "duration_s": None, "start_s": None, "end_s": None, "value": None, "error": str(e)[:150]}]
    pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    if i % 25 == 0:
        print(f"[{i}/{len(todo)}]", flush=True)
    time.sleep(PAUSE_S)

d = pd.read_csv(OUT)
per = d.groupby("lecture_id").agg(points=("value", "count"), views=("views", "first"))
print(f"heatmap available for {(per.points > 0).sum()} of {len(per)} lectures")
