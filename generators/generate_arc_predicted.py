#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "matplotlib", "numpy", "scipy"]
# ///
"""
Generates predicted vs actual cognitive load arc plots.

Approach: join cognitive_load_predicted.csv back to cognitive_load_analytical.csv
on (second_normalized, mPFC_z, multimodal_label) to recover lecture_id and second.
Then plot per-minute smoothed actual vs predicted for selected lectures.

Output:
  images/plot_arc_predicted_vs_actual_high.png       — one HIGH lecture detail
  images/plot_arc_predicted_vs_actual_comparison.png — HIGH / MEDIUM / LOW side by side
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

ROOT   = Path(__file__).parent.parent
DATA   = ROOT / "data"
OUT    = ROOT / "images"
OUT.mkdir(exist_ok=True)

BAND_COLORS = {"LOW": "#4ADE80", "MEDIUM": "#FBBF24", "HIGH": "#F87171"}
ACTUAL_ALPHA  = 0.90
PRED_ALPHA    = 0.85

BG        = "#0F1624"
GRID_COL  = "#1E2D45"
TEXT_COL  = "#CBD5E1"
SPINE_COL = "#2D3E55"

# ── Style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "DejaVu Sans",
    "font.size":          11,
    "axes.titlesize":     12,
    "axes.titleweight":   "bold",
    "axes.labelsize":     10,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.5,
    "grid.linestyle":     "--",
    "grid.color":         GRID_COL,
    "figure.facecolor":   BG,
    "axes.facecolor":     BG,
    "axes.edgecolor":     SPINE_COL,
    "axes.labelcolor":    TEXT_COL,
    "xtick.color":        TEXT_COL,
    "ytick.color":        TEXT_COL,
    "text.color":         TEXT_COL,
    "legend.facecolor":   "#1A2540",
    "legend.edgecolor":   SPINE_COL,
    "legend.labelcolor":  TEXT_COL,
    "savefig.bbox":       "tight",
    "savefig.dpi":        150,
    "savefig.facecolor":  BG,
})


FEAT_KEY = [
    "second_normalized", "nlp_windowed",
    "mPFC_z", "dlPFC_activation_z", "broca_activation_z",
    "stg_activation_z", "dmn_activation_z", "insula_activation_z",
    "global_activation_z", "multimodal_label",
]

# Best lecture per band from diagnosis (highest per-lecture R²)
BEST = {
    "HIGH":   "13_007_B_ES5Y6qchA",
    "MEDIUM": "09_006_n_yHZ_vKjno",
    "LOW":    "03_004_TTYOQ05oDOI",
}


# ── Load and join ──────────────────────────────────────────────────────────────
def load_and_join():
    print("Loading predicted CSV...")
    pred = pd.read_csv(DATA / "cognitive_load_predicted.csv",
                       usecols=FEAT_KEY + ["prediction"])
    print(f"  predicted: {len(pred):,} rows")

    print("Loading analytical CSV (selective columns)...")
    anal = pd.read_csv(DATA / "cognitive_load_analytical.csv",
                       usecols=["lecture_id", "second", "band"] + FEAT_KEY)
    anal["lecture_minute"] = (anal["second"] // 60).astype(int)
    print(f"  analytical: {len(anal):,} rows, {anal['lecture_id'].nunique()} lectures")

    for df in [pred, anal]:
        for col in FEAT_KEY:
            df[col] = df[col].round(8)

    print("Joining on 10-column key...")
    joined = anal.merge(pred[FEAT_KEY + ["prediction"]], on=FEAT_KEY, how="inner")
    print(f"  matched: {len(joined):,} / {len(pred):,} rows")
    return joined


# ── Lecture quality picker ─────────────────────────────────────────────────────
def pick_lecture(joined, band, prefer="longest", min_minutes=10, min_std=0.05):
    quality = (
        joined[joined["band"] == band]
        .groupby("lecture_id")
        .agg(
            std_actual=("multimodal_label", "std"),
            std_pred=("prediction", "std"),
            duration_min=("lecture_minute", "max"),
        )
        .reset_index()
    )
    quality = quality[
        (quality["std_actual"] > min_std) &
        (quality["std_pred"]   > min_std) &
        (quality["duration_min"] >= min_minutes)
    ]
    if quality.empty:
        raise ValueError(f"No good lectures for band={band}")
    if prefer == "longest":
        return quality.sort_values("duration_min", ascending=False).iloc[0]["lecture_id"]
    quality = quality.sort_values("duration_min").reset_index(drop=True)
    return quality.iloc[len(quality) // 2]["lecture_id"]


# ── Per-minute arc builder ─────────────────────────────────────────────────────
def build_arc(joined, lecture_id, smooth=5):
    df = joined[joined["lecture_id"] == lecture_id].sort_values("lecture_minute")
    arc = df.groupby("lecture_minute").agg(
        actual=("multimodal_label", "mean"),
        predicted=("prediction", "mean"),
    )
    arc["actual_s"]    = arc["actual"].rolling(smooth, center=True, min_periods=1).mean()
    arc["predicted_s"] = arc["predicted"].rolling(smooth, center=True, min_periods=1).mean()
    return arc


def lecture_r2(joined, lecture_id):
    df = joined[joined["lecture_id"] == lecture_id]
    ss_res = ((df["multimodal_label"] - df["prediction"]) ** 2).sum()
    ss_tot = ((df["multimodal_label"] - df["multimodal_label"].mean()) ** 2).sum()
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0


# ── Plot A — single HIGH lecture ───────────────────────────────────────────────
def plot_high_detail(joined):
    lid   = BEST["HIGH"]
    arc   = build_arc(joined, lid, smooth=5)
    r2    = lecture_r2(joined, lid)
    dur   = int(arc.index.max())
    color = BAND_COLORS["HIGH"]

    fig, ax = plt.subplots(figsize=(14, 5))

    # Raw per-minute values as very light background
    ax.plot(arc.index, arc["actual"], color=color,
            alpha=0.15, linewidth=0.8)
    ax.plot(arc.index, arc["predicted"], color="#60A5FA",
            alpha=0.15, linewidth=0.8)

    # Smoothed lines
    ax.plot(arc.index, arc["actual_s"], color=color,
            linewidth=2.2, alpha=ACTUAL_ALPHA,
            label="Rzeczywisty multimodal_label")
    ax.plot(arc.index, arc["predicted_s"], color="#60A5FA",
            linewidth=2.0, alpha=PRED_ALPHA, linestyle="--",
            label="Predykcja modelu GBT")

    # Fill between smoothed
    ax.fill_between(arc.index, arc["actual_s"], arc["predicted_s"],
                    alpha=0.12, color="#60A5FA")

    ax.axhline(0, color="#4B5E7A", linestyle=":", linewidth=1)
    ax.set_title(
        f"Krzywa obciążenia poznawczego — wykład HIGH ({dur} min)\n"
        f"Rzeczywisty vs przewidywany multimodal_label  |  R²(wykład) = {r2:.3f}",
    )
    ax.set_xlabel("Minuta wykładu")
    ax.set_ylabel("multimodal_label (wygładzony, okno 5 min)")
    ax.set_xlim(0, dur + 1)
    ax.legend(frameon=True, fontsize=11)

    path = OUT / "plot_arc_predicted_vs_actual_high.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved: {path.name}")
    return lid


# ── Plot B — HIGH / MEDIUM / LOW comparison ───────────────────────────────────
def plot_comparison(joined):
    bands = ["HIGH", "MEDIUM", "LOW"]
    prefs = ["longest", "median", "median"]
    mins  = [30, 10, 5]

    lids  = [BEST[b] for b in bands]

    fig, axes = plt.subplots(3, 1, figsize=(14, 13))

    for ax, band, lid in zip(axes, bands, lids):
        arc   = build_arc(joined, lid, smooth=5)
        r2    = lecture_r2(joined, lid)
        dur   = int(arc.index.max())
        color = BAND_COLORS[band]

        ax.plot(arc.index, arc["actual"], color=color,   alpha=0.15, linewidth=0.7)
        ax.plot(arc.index, arc["predicted"], color="#60A5FA", alpha=0.15, linewidth=0.7)

        l1, = ax.plot(arc.index, arc["actual_s"], color=color,
                      linewidth=2.2, alpha=ACTUAL_ALPHA,
                      label="Rzeczywisty")
        l2, = ax.plot(arc.index, arc["predicted_s"], color="#60A5FA",
                      linewidth=2.0, alpha=PRED_ALPHA, linestyle="--",
                      label="Predykcja GBT")

        ax.fill_between(arc.index, arc["actual_s"], arc["predicted_s"],
                        alpha=0.10, color="#60A5FA")
        ax.axhline(0, color="#4B5E7A", linestyle=":", linewidth=0.8)

        ax.set_title(
            f"Pasmo {band} — {dur} min  |  R²(wykład) = {r2:.3f}",
            fontsize=11,
        )
        ax.set_ylabel("multimodal_label")
        ax.set_xlim(0, dur + 1)
        ax.legend(handles=[l1, l2], frameon=True, fontsize=10, loc="upper right")

    axes[-1].set_xlabel("Minuta wykładu")
    fig.suptitle(
        "Predykcja vs rzeczywistość — krzywa obciążenia poznawczego\n"
        "Model GBT SESSION5  |  linia ciągła = rzeczywisty, przerywana = predykcja",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()

    path = OUT / "plot_arc_predicted_vs_actual_comparison.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved: {path.name}")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    joined = load_and_join()
    if joined.empty:
        print("ERROR: join produced zero rows.")
        return

    print(f"\nTest lectures: {joined['lecture_id'].nunique()}")
    print(f"Bands: {joined.groupby('band')['lecture_id'].nunique().to_dict()}")

    # Use best known lectures from diagnosis
    print("\nGenerating plots...")
    plot_high_detail(joined)
    plot_comparison(joined)

    print("\nDone. Check images/:")
    print("  plot_arc_predicted_vs_actual_high.png")
    print("  plot_arc_predicted_vs_actual_comparison.png")


if __name__ == "__main__":
    main()
