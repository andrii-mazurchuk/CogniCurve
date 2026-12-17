# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas", "xgboost", "matplotlib", "huggingface_hub"]
# ///
"""
predict.py — difficulty arc for one lecture video, using the final model (models/final_v2).

    video/audio --ffmpeg--> 16 kHz mono WAV --TRIBE v2 (audio only)--> activations [T x 20484]
      --> 10-s bins (from second 3) --> each vertex z-scored within the lecture --> 200 PCs
      --> mean per lecture minute --> XGBoost --> predicted difficulty per minute
      --> 5-minute smoothed arc

What the arc means: a prediction of how an LLM judge (Qwen2.5-7B, G-Eval) would rate each
minute's conceptual difficulty (novelty, abstraction, prerequisites, density), z-scored within
the lecture, inferred only from TRIBE's predicted brain response to the audio. Viewers' replays
follow that rating weakly (r 0.15). On the frozen test split the arc's shape correlates with the
judge's at a median r of 0.39 on long lectures (results/final_v2_metrics.json); exact values are
not meaningful. Vertices are z-scored over the whole lecture, so the arc needs the full lecture.

TRIBE needs a GPU in practice (~5 s per minute of audio on a T4) and the tribev2 package
(see pipeline/tribe_inference.py install()). With --npy you can skip TRIBE and use
activations computed earlier (e.g. activations_raw/<id>.npy from HF TribeV2-Lectures).

Output (next to --out, default ./arc):
    arc.csv   minute, pred, pred_smooth, pred_arc_z (smoothed arc, z-scored in-lecture)
    arc.png   the arc over lecture minutes

Usage:
    python pipeline/predict.py lecture.mp4
    python pipeline/predict.py --npy activations_raw/17_002_J7DzL2_Na80.npy --out arc_17_002
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vertex_bins import bin_means  # noqa: E402  (same binning as training)

MODEL_DIR = HERE.parent / "models" / "final_v2"


def predict_minutes(acts: np.ndarray, model_dir: Path = MODEL_DIR) -> np.ndarray:
    """Activations [T x 20484] -> predicted difficulty per lecture minute (unsmoothed)."""
    from xgboost import XGBRegressor
    cfg = json.loads((model_dir / "config.json").read_text())
    pca = np.load(model_dir / "pca.npz")
    model = XGBRegressor()
    model.load_model(model_dir / "model.json")
    x = bin_means(acts.astype(np.float32)).astype(np.float32)  # float16 bins, as stored for training
    z = ((x - x.mean(0)) / np.maximum(x.std(0, ddof=1), 1e-6)).astype(np.float16).astype(np.float32)
    pcs = (z - pca["mu"]) @ pca["V"]
    f = pd.DataFrame(pcs, columns=[f"v{i}" for i in range(cfg["n_pc"])])
    g = f.groupby(np.arange(len(f)) // cfg["bins_per_minute"])
    f = g.mean()[g.size() >= cfg["bins_per_minute"] / 2]  # drop a last minute under 30 s, as in training
    return model.predict(f)


def tribe_activations(media: Path) -> np.ndarray:
    import torch
    import tribev2.demo_utils as demo
    from tribev2.demo_utils import TribeModel
    orig = demo.get_audio_and_text_events  # audio-only, exactly as the training data was made
    demo.get_audio_and_text_events = lambda events, audio_only=False: orig(events, audio_only=True)
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        subprocess.run(["ffmpeg", "-y", "-i", str(media), "-vn", "-acodec", "pcm_s16le", "-ar", "16000",
                        "-ac", "1", str(wav)], check=True, capture_output=True)
        model = TribeModel.from_pretrained("facebook/tribev2", cache_folder=Path(tmp) / "cache")
        with torch.no_grad():
            preds, _ = model.predict(events=model.get_events_dataframe(audio_path=wav))
    preds = preds.cpu().numpy() if hasattr(preds, "cpu") else np.asarray(preds)
    return preds.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("media", nargs="?", type=Path, help="lecture video or audio file")
    ap.add_argument("--npy", type=Path, help="precomputed TRIBE activations [T x 20484] instead of media")
    ap.add_argument("--out", type=Path, default=Path("arc"))
    ap.add_argument("--title", default=None)
    args = ap.parse_args()
    if not (args.media or args.npy):
        ap.error("give a media file or --npy")

    acts = np.load(args.npy) if args.npy else tribe_activations(args.media)
    cfg = json.loads((MODEL_DIR / "config.json").read_text())
    pred = predict_minutes(acts)
    minute = np.arange(len(pred))
    smooth = pd.Series(pred).rolling(cfg["smooth_min"], center=True, min_periods=1).mean()
    arc_z = (smooth - smooth.mean()) / (smooth.std() or 1.0)
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"minute": minute, "pred": pred, "pred_smooth": smooth, "pred_arc_z": arc_z})
    df.to_csv(args.out / "arc.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(df.minute, df.pred_arc_z, color="#c2573a", lw=2)
    ax.axhline(0, color="#9aa6af", lw=0.8)
    ax.set_xlabel("lecture minute"); ax.set_ylabel("predicted difficulty (z, within lecture)")
    ax.set_title(args.title or f"CogniCurve arc · {(args.media or args.npy).name} · 5-min smoothed")
    fig.tight_layout(); fig.savefig(args.out / "arc.png", dpi=120); plt.close(fig)
    peak = df.loc[df.pred_arc_z.idxmax(), "minute"]
    print(f"{len(pred)} min · highest predicted difficulty around minute {peak:.0f} · "
          f"wrote {args.out / 'arc.csv'} and {args.out / 'arc.png'}")


if __name__ == "__main__":
    main()
