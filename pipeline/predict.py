# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas", "scikit-learn", "xgboost", "joblib", "matplotlib", "nilearn"]
# ///
"""
predict.py — cognitive-load arc for one lecture video, using the final model (models/final).

    video/audio --ffmpeg--> 16 kHz mono WAV --TRIBE v2 (audio only)--> activations [T x 20484]
      --> 148 Destrieux parcels --> expanding within-lecture z --> 20 PCs --> XGBoost
      --> per-second prediction of the GPT-2 text-difficulty proxy --> 5-min smoothed arc

What the arc means: a prediction of how the lecture's language difficulty (GPT-2 surprisal of
the last minute of speech, z-scored within the lecture) rises and falls, inferred only from
TRIBE's predicted brain response to the audio. It is a proxy, not measured cognitive load.
On held-out lectures its shape correlates with the actual arc at a median r of ~0.24 for
long lectures (results/final_metrics.json); exact values are not meaningful.

TRIBE needs a GPU in practice (~5 s per minute of audio on a T4) and the tribev2 package
(see pipeline/tribe_inference.py install()). With --npy you can skip TRIBE and use
activations computed earlier (e.g. activations_raw/<id>.npy from HF TribeV2-Lectures).

Output (next to --out, default ./arc):
    arc.csv   second, minute, pred, pred_smooth, pred_arc_z (smoothed arc, z-scored in-lecture)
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
from final_model import expanding_z  # noqa: E402  (same transform as training)

MODEL_DIR = HERE.parent / "models" / "final"
TRIM_START = 3  # TRIBE warm-up seconds dropped, as in training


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

    import joblib
    from xgboost import XGBRegressor
    from tribe_inference import parcel_matrix

    cfg = json.loads((MODEL_DIR / "config.json").read_text())
    pca = joblib.load(MODEL_DIR / "pca.joblib")
    model = XGBRegressor()
    model.load_model(MODEL_DIR / "model.json")

    acts = np.load(args.npy) if args.npy else tribe_activations(args.media)
    A, names = parcel_matrix(np)
    assert names == cfg["parcels"], "parcel order differs from training"
    # As in training: running z-scores start at second 0; the warm-up seconds are dropped after
    z = expanding_z((acts @ A).astype(np.float32))[TRIM_START:]
    pcs = pca.transform(pd.DataFrame(z, columns=names))
    pred = model.predict(pd.DataFrame(pcs, columns=[f"pc{i}" for i in range(cfg["n_pc"])]))

    sec = np.arange(TRIM_START, TRIM_START + len(pred))
    smooth = pd.Series(pred).rolling(cfg["smooth_s"], center=True, min_periods=1).mean()
    arc_z = (smooth - smooth.mean()) / (smooth.std() or 1.0)
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"second": sec, "minute": sec / 60, "pred": pred, "pred_smooth": smooth, "pred_arc_z": arc_z})
    df.to_csv(args.out / "arc.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(df.minute, df.pred_arc_z, color="#c2573a", lw=2)
    ax.axhline(0, color="#9aa6af", lw=0.8)
    ax.set_xlabel("lecture minute"); ax.set_ylabel("predicted load (z, within lecture)")
    ax.set_title(args.title or f"CogniCurve arc · {(args.media or args.npy).name} · 5-min smoothed")
    fig.tight_layout(); fig.savefig(args.out / "arc.png", dpi=120); plt.close(fig)
    peak = df.loc[df.pred_arc_z.idxmax(), "minute"]
    print(f"{len(pred)} s ({len(pred) / 60:.0f} min) · highest predicted load around minute {peak:.0f} · "
          f"wrote {args.out / 'arc.csv'} and {args.out / 'arc.png'}")


if __name__ == "__main__":
    main()
