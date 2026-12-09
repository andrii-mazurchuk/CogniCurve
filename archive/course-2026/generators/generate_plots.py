#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "matplotlib", "seaborn", "numpy", "scipy"]
# ///
"""
PUM Project — Plot Generation Script
Generates all data-driven plots for the final report.

Usage:
    uv run temporal/generate_plots.py

Output: images/ folder (project root)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
OUT = ROOT / "images"
OUT.mkdir(exist_ok=True)

# ── Visual constants ───────────────────────────────────────────────────────────
BAND_COLORS = {"LOW": "#22C55E", "MEDIUM": "#F59E0B", "HIGH": "#EF4444"}
BLUE    = "#2563EB"
PURPLE  = "#7C3AED"
RED     = "#DC2626"
GREEN   = "#16A34A"
GRAY    = "#6B7280"

FEATURE_LABELS = {
    "mPFC_z":             "mPFC",
    "dlPFC_activation_z": "dlPFC",
    "broca_activation_z": "Broca",
    "stg_activation_z":   "STG",
    "dmn_activation_z":   "DMN",
    "insula_activation_z":"Insula",
    "global_activation_z":"Global",
    "second_normalized":  "Time Position",
    "nlp_windowed":       "FK Grade (NLP)",
    "multimodal_label":   "Cognitive Load",
}

ROI_COLS = [
    "insula_activation_z", "broca_activation_z", "dlPFC_activation_z",
    "mPFC_z", "dmn_activation_z", "global_activation_z", "stg_activation_z",
]
FEATURE_COLS = ROI_COLS + ["second_normalized", "nlp_windowed"]
TARGET = "multimodal_label"


def pick_good_lecture(anal, band, prefer="longest", min_std=0.1, min_minutes=5):
    """Return a lecture_id that has actual variation in multimodal_label."""
    quality = (
        anal[anal["band"] == band]
        .groupby("lecture_id")
        .agg(
            std_label=(TARGET, "std"),
            duration_min=("lecture_minute", "max"),
        )
        .reset_index()
    )
    quality = quality[
        (quality["std_label"] > min_std) & (quality["duration_min"] >= min_minutes)
    ]
    if quality.empty:
        raise ValueError(f"No good lectures found for band={band}")
    if prefer == "longest":
        return quality.sort_values("duration_min", ascending=False).iloc[0]["lecture_id"]
    elif prefer == "median":
        quality = quality.sort_values("duration_min").reset_index(drop=True)
        return quality.iloc[len(quality) // 2]["lecture_id"]
    else:
        return quality.sort_values("duration_min").iloc[0]["lecture_id"]


def setup_style():
    plt.rcParams.update({
        "font.family":       "DejaVu Sans",
        "font.size":         11,
        "axes.titlesize":    13,
        "axes.titleweight":  "bold",
        "axes.labelsize":    11,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         True,
        "grid.alpha":        0.4,
        "grid.linestyle":    "--",
        "grid.color":        "#D1D5DB",
        "figure.facecolor":  "white",
        "axes.facecolor":    "white",
        "savefig.bbox":      "tight",
        "savefig.dpi":       150,
        "savefig.facecolor": "white",
    })


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print(f"  OK {name}")


# ── Load data ──────────────────────────────────────────────────────────────────
def load_data():
    print("Loading data...")

    train = pd.read_csv(DATA / "cognitive_load_windowed_train.csv")
    print(f"  train:      {len(train):,} rows")

    pred = pd.read_csv(DATA / "cognitive_load_predicted.csv")
    print(f"  predicted:  {len(pred):,} rows")

    anal_cols = [
        "lecture_id", "second", "second_normalized", "band", "duration_s",
        *ROI_COLS, "nlp_windowed", "multimodal_label",
    ]
    anal = pd.read_csv(DATA / "cognitive_load_analytical.csv", usecols=anal_cols)
    anal["lecture_minute"] = (anal["second"] // 60).astype(int)
    print(f"  analytical: {len(anal):,} rows, {anal['lecture_id'].nunique()} lectures")

    lec = (
        anal.drop_duplicates("lecture_id")
        [["lecture_id", "band", "duration_s"]]
        .copy()
    )
    lec["duration_min"] = lec["duration_s"] / 60
    print(f"  lectures:   {len(lec)} total  — {lec['band'].value_counts().to_dict()}")
    print()

    return train, pred, anal, lec


# ══════════════════════════════════════════════════════════════════════════════
# Plot 02 — Lecture count by band
# ══════════════════════════════════════════════════════════════════════════════
def plot_02_band_counts(lec):
    print("Plot 02: band distribution...")
    counts = lec["band"].value_counts().reindex(["LOW", "MEDIUM", "HIGH"])

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(
        counts.index,
        counts.values,
        color=[BAND_COLORS[b] for b in counts.index],
        width=0.5, edgecolor="white", linewidth=1.5,
    )
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                str(v), ha="center", va="bottom", fontweight="bold", fontsize=12)

    ax.set_title("Liczba wykładów według pasma trudności\n(łącznie 238 wykładów, zbiór treningowy + testowy)")
    ax.set_xlabel("Pasmo trudności")
    ax.set_ylabel("Liczba wykładów")
    ax.set_ylim(0, counts.max() + 15)
    save(fig, "plot_02_band_distribution.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 03 — Duration distribution by band
# ══════════════════════════════════════════════════════════════════════════════
def plot_03_duration_by_band(lec):
    print("Plot 03: duration by band...")
    order = ["LOW", "MEDIUM", "HIGH"]

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(
        data=lec, x="band", y="duration_min", order=order,
        hue="band", palette=BAND_COLORS, legend=False, width=0.45,
        linewidth=1.5, flierprops=dict(marker="o", markersize=4, alpha=0.5),
        ax=ax,
    )
    ax.set_title("Czas trwania wykładów według pasma trudności")
    ax.set_xlabel("Pasmo trudności")
    ax.set_ylabel("Czas trwania [minuty]")
    ax.set_ylim(0, None)
    save(fig, "plot_03_duration_by_band.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 05 — multimodal_label histogram
# ══════════════════════════════════════════════════════════════════════════════
def plot_05_label_histogram(train):
    print("Plot 05: multimodal_label distribution...")
    vals = train[TARGET].dropna()
    # Clip to ±4 for display — covers 99.9%+ of data; extreme tails are noise
    vals_clipped = vals.clip(-4, 4)
    p10, p50, p90 = np.percentile(vals, [10, 50, 90])

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(vals_clipped, bins=100, color=BLUE, alpha=0.75, edgecolor="none", density=True)

    from scipy.stats import gaussian_kde  # type: ignore[import]
    kde = gaussian_kde(vals.sample(min(50_000, len(vals)), random_state=42))
    xs = np.linspace(-4, 4, 400)
    ax.plot(xs, kde(xs), color=RED, linewidth=2, label="KDE")

    # Stagger labels vertically so they don't overlap
    y_top = ax.get_ylim()[1]
    label_configs = [
        (p10, "P10",     PURPLE, y_top * 0.88, "right"),
        (p50, "Mediana", GRAY,   y_top * 0.75, "left"),
        (p90, "P90",     RED,    y_top * 0.88, "left"),
    ]
    for p, label, color, y_pos, ha in label_configs:
        ax.axvline(p, color=color, linestyle="--", linewidth=1.5)
        offset = -0.08 if ha == "right" else 0.08
        ax.text(p + offset, y_pos, f"{label} = {p:.2f}",
                color=color, fontsize=10, fontweight="bold",
                va="top", ha=ha,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="none"))

    ax.set_title("Rozkład zmiennej celu — multimodal_label\n(zbiór treningowy, 671 543 sekund; oś X przycięta do ±4)")
    ax.set_xlabel("multimodal_label (z-score wewnątrz wykładu)")
    ax.set_ylabel("Gęstość")
    ax.set_xlim(-4, 4)
    ax.legend(fontsize=11)
    save(fig, "plot_05_label_distribution.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 06 — Example arc: one HIGH vs one LOW lecture
# ══════════════════════════════════════════════════════════════════════════════
def plot_06_example_arc(anal, lec):
    print("Plot 06: example arc HIGH vs LOW...")

    high_id = pick_good_lecture(anal, "HIGH", prefer="longest",  min_minutes=30)
    low_id  = pick_good_lecture(anal, "LOW",  prefer="median",   min_minutes=5)

    pairs = [(high_id, "HIGH", BAND_COLORS["HIGH"]), (low_id, "LOW", BAND_COLORS["LOW"])]

    fig, ax = plt.subplots(figsize=(11, 5))
    for lid, band, color in pairs:
        df = anal[anal["lecture_id"] == lid].sort_values("lecture_minute")
        arc = df.groupby("lecture_minute")[TARGET].mean()
        smoothed = arc.rolling(3, center=True, min_periods=1).mean()
        dur = int(df["lecture_minute"].max())
        ax.plot(smoothed.index, smoothed.values, color=color, linewidth=2,
                label=f"{band} ({dur} min) — {lid[:18]}…")
        ax.fill_between(smoothed.index, smoothed.values, alpha=0.12, color=color)

    ax.axhline(0, color=GRAY, linestyle=":", linewidth=1)
    ax.set_title("Krzywa multimodal_label: przykładowy wykład HIGH vs LOW")
    ax.set_xlabel("Minuta wykładu")
    ax.set_ylabel("multimodal_label (wygładzony, okno 3 min)")
    ax.legend(frameon=True)
    save(fig, "plot_06_example_arc.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 07 — Feature correlations with target (visual)
# ══════════════════════════════════════════════════════════════════════════════
def plot_07_correlations(train):
    print("Plot 07: feature correlations...")
    corr = train[FEATURE_COLS + [TARGET]].corr()[TARGET].drop(TARGET).sort_values()
    labels = [FEATURE_LABELS.get(c, c) for c in corr.index]
    colors = [RED if v < 0 else GREEN for v in corr.values]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(labels, corr.values, color=colors, edgecolor="none", height=0.6)
    ax.axvline(0, color=GRAY, linewidth=1)
    ax.set_title("Korelacja cech z multimodal_label (Pearson r)")
    ax.set_xlabel("Współczynnik korelacji Pearsona")
    ax.set_xlim(-0.35, 0.35)

    green_patch = mpatches.Patch(color=GREEN, label="Dodatnia korelacja")
    red_patch   = mpatches.Patch(color=RED,   label="Ujemna korelacja")
    ax.legend(handles=[green_patch, red_patch], frameon=True, fontsize=10)
    save(fig, "plot_07_feature_correlations.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 08 — ROI correlation heatmap
# ══════════════════════════════════════════════════════════════════════════════
def plot_08_roi_heatmap(train):
    print("Plot 08: ROI correlation heatmap...")
    roi_df = train[ROI_COLS].copy()
    roi_df.columns = [FEATURE_LABELS[c] for c in ROI_COLS]
    corr = roi_df.corr()

    fig, ax = plt.subplots(figsize=(8, 7))
    mask = np.zeros_like(corr, dtype=bool)
    np.fill_diagonal(mask, True)

    sns.heatmap(
        corr, annot=True, fmt=".2f", mask=mask,
        cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        linewidths=0.5, linecolor="white",
        annot_kws={"size": 10},
        ax=ax,
    )
    ax.set_title("Macierz korelacji między cechami TRIBE (ROI)\n(zbiór treningowy)")
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", rotation=0)
    save(fig, "plot_08_roi_heatmap.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 10 — Band distribution: train vs test (approximate, from docs)
# ══════════════════════════════════════════════════════════════════════════════
def plot_10_train_test_band():
    print("Plot 10: train/test band distribution (approx. from docs)...")
    # From docs: train ~37.5% HIGH / 33% LOW / 29.5% MEDIUM (200 lectures)
    # Test proportional (38 lectures, stratified)
    train_counts = {"HIGH": 75, "MEDIUM": 59, "LOW": 66}
    test_counts  = {"HIGH": 14, "MEDIUM": 11, "LOW": 13}

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, counts, title, n in [
        (axes[0], train_counts, "Zbiór treningowy\n(200 wykładów)", 200),
        (axes[1], test_counts,  "Zbiór testowy\n(38 wykładów)",    38),
    ]:
        labels = list(counts.keys())
        values = list(counts.values())
        colors = [BAND_COLORS[l] for l in labels]
        wedges, texts, autotexts = ax.pie(
            values, labels=labels, colors=colors,
            autopct="%1.0f%%", startangle=90,
            wedgeprops=dict(edgecolor="white", linewidth=2),
            textprops=dict(fontsize=11),
        )
        for at in autotexts:
            at.set_fontsize(12)
            at.set_fontweight("bold")
        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)

    fig.suptitle("Rozkład pasm trudności w zbiorach treningowym i testowym",
                 fontsize=13, fontweight="bold", y=1.01)
    save(fig, "plot_10_band_split.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 11 — SESSION history R²
# ══════════════════════════════════════════════════════════════════════════════
def plot_11_session_history():
    print("Plot 11: SESSION history R²...")
    sessions = ["SESSION1", "SESSION2", "SESSION3", "SESSION4", "SESSION5"]
    best_r2  = [1.000, 0.371, 0.818, -0.011, 0.285]
    issues   = [
        "Wyciek danych\n(podział wierszowy)",
        "Podział\nnieidealny",
        "duration_s\njako proxy pasma",
        "Przekorekcja\n(2–3 wykłady testowe)",
        "Wynik finalny\n(200/38 wykładów)",
    ]
    colors = [RED, "#F59E0B", RED, RED, GREEN]

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(sessions, best_r2, color=colors, width=0.55,
                  edgecolor="white", linewidth=1.5)

    ax.axhline(0, color=GRAY, linewidth=1, linestyle="-")
    ax.axhline(1, color=GRAY, linewidth=0.8, linestyle=":")

    for bar, val, issue in zip(bars, best_r2, issues):
        y_text = val + 0.03 if val >= 0 else val - 0.06
        va = "bottom" if val >= 0 else "top"
        ax.text(bar.get_x() + bar.get_width() / 2, y_text,
                f"R²={val:.3f}", ha="center", va=va,
                fontweight="bold", fontsize=10)
        ax.text(bar.get_x() + bar.get_width() / 2,
                (val / 2) if val > 0 else (val / 2 - 0.03),
                issue, ha="center", va="center",
                fontsize=8, color="white", fontweight="bold",
                wrap=True)

    ax.set_title("Historia sesji treningowych — najlepszy R² na zbiorze testowym")
    ax.set_ylabel("R² (zbiór testowy)")
    ax.set_ylim(-0.25, 1.15)
    ax.tick_params(axis="x", labelsize=10)
    save(fig, "plot_11_session_history.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 13 — GBT SHAP importance
# ══════════════════════════════════════════════════════════════════════════════
def plot_13_shap_gbt():
    print("Plot 13: GBT SHAP importance...")
    features = ["Insula", "Broca", "dlPFC", "mPFC",
                "Time Position", "DMN", "FK Grade (NLP)", "Global", "STG"]
    importance = [16, 13, 12, 12, 12, 11, 10, 8, 7]

    roi_set = {"Insula", "Broca", "dlPFC", "mPFC", "DMN", "Global", "STG"}
    colors = [BLUE if f in roi_set else PURPLE for f in features]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(features[::-1], importance[::-1], color=colors[::-1],
                   height=0.6, edgecolor="none")
    for bar, val in zip(bars, importance[::-1]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{val}%", va="center", fontsize=10, fontweight="bold")

    blue_patch   = mpatches.Patch(color=BLUE,   label="Cechy TRIBE (ROI)")
    purple_patch = mpatches.Patch(color=PURPLE, label="Cechy kontekstowe")
    ax.legend(handles=[blue_patch, purple_patch], frameon=True, fontsize=10, loc="lower right")

    ax.set_title("GBT SESSION5 — ważność cech (SHAP)\nROI aktywacje odpowiadają za 79% ważności")
    ax.set_xlabel("Ważność SHAP [%]")
    ax.set_xlim(0, 22)
    ax.tick_params(axis="y", labelsize=11)
    save(fig, "plot_13_shap_gbt.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 14 — RF SHAP importance
# ══════════════════════════════════════════════════════════════════════════════
def plot_14_shap_rf():
    print("Plot 14: RF SHAP importance...")
    features = ["Time Position", "FK Grade (NLP)", "Insula", "dlPFC",
                "Broca", "DMN", "STG", "mPFC", "Global"]
    importance = [27, 22, 11, 9, 8, 6, 6, 6, 5]

    roi_set = {"Insula", "dlPFC", "Broca", "DMN", "STG", "mPFC", "Global"}
    colors = [BLUE if f in roi_set else PURPLE for f in features]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(features[::-1], importance[::-1], color=colors[::-1],
                   height=0.6, edgecolor="none")
    for bar, val in zip(bars, importance[::-1]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{val}%", va="center", fontsize=10, fontweight="bold")

    blue_patch   = mpatches.Patch(color=BLUE,   label="Cechy TRIBE (ROI)")
    purple_patch = mpatches.Patch(color=PURPLE, label="Cechy kontekstowe")
    ax.legend(handles=[blue_patch, purple_patch], frameon=True, fontsize=10, loc="lower right")

    ax.set_title("Random Forest SESSION5 — ważność cech (SHAP)\nROI aktywacje odpowiadają za 51% ważności")
    ax.set_xlabel("Ważność SHAP [%]")
    ax.set_xlim(0, 36)
    ax.tick_params(axis="y", labelsize=11)
    save(fig, "plot_14_shap_rf.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 16 — Scatter: predicted vs actual
# ══════════════════════════════════════════════════════════════════════════════
def plot_16_scatter(pred):
    print("Plot 16: scatter prediction vs actual...")
    sample = pred[[TARGET, "prediction"]].dropna().sample(
        min(15_000, len(pred)), random_state=42
    )
    x, y = sample[TARGET], sample["prediction"]

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(x, y, alpha=0.25, s=8, color=BLUE, rasterized=True)

    lim = max(abs(x.min()), abs(x.max()), abs(y.min()), abs(y.max()))
    ax.plot([-lim, lim], [-lim, lim], color=RED, linestyle="--",
            linewidth=1.5, label="Ideał (y = x)")

    r2 = 1 - np.sum((y - x) ** 2) / np.sum((x - x.mean()) ** 2)
    ax.text(0.05, 0.93, f"R² = {r2:.3f}", transform=ax.transAxes,
            fontsize=12, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor=BLUE))

    ax.set_title("GBT SESSION5 — predykcje vs wartości rzeczywiste\n(zbiór testowy, 98 698 rekordów)")
    ax.set_xlabel("multimodal_label (rzeczywiste)")
    ax.set_ylabel("Predykcja modelu")
    ax.legend(frameon=True)
    ax.set_aspect("equal", adjustable="box")
    save(fig, "plot_16_scatter.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 17 — Residuals
# ══════════════════════════════════════════════════════════════════════════════
def plot_17_residuals(pred):
    print("Plot 17: residuals...")
    df = pred[["prediction", TARGET]].dropna().copy()
    df["residual"] = df[TARGET] - df["prediction"]
    sample = df.sample(min(15_000, len(df)), random_state=42)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: residual vs predicted
    axes[0].scatter(sample["prediction"], sample["residual"],
                    alpha=0.2, s=7, color=BLUE, rasterized=True)
    axes[0].axhline(0, color=RED, linestyle="--", linewidth=1.5)
    axes[0].set_title("Reszty vs predykcja")
    axes[0].set_xlabel("Predykcja modelu")
    axes[0].set_ylabel("Reszta (rzeczywiste − przewidywane)")

    # Right: residual histogram
    axes[1].hist(df["residual"], bins=80, color=BLUE, alpha=0.75, edgecolor="none", density=True)
    axes[1].axvline(0, color=RED, linestyle="--", linewidth=1.5)
    mae = df["residual"].abs().mean()
    axes[1].set_title(f"Rozkład reszt\nMAE = {mae:.4f}")
    axes[1].set_xlabel("Reszta")
    axes[1].set_ylabel("Gęstość")

    fig.suptitle("GBT SESSION5 — analiza reszt (zbiór testowy)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    save(fig, "plot_17_residuals.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 18 — Cognitive load arc: HIGH / MEDIUM / LOW comparison
# ══════════════════════════════════════════════════════════════════════════════
def plot_18_arc_three(anal, lec):
    print("Plot 18: cognitive load arc — 3 lectures...")

    ids = {
        "HIGH":   pick_good_lecture(anal, "HIGH",   prefer="longest", min_minutes=30),
        "MEDIUM": pick_good_lecture(anal, "MEDIUM", prefer="median",  min_minutes=10),
        "LOW":    pick_good_lecture(anal, "LOW",    prefer="median",  min_minutes=5),
    }

    fig, ax = plt.subplots(figsize=(12, 6))

    for band, lid in ids.items():
        df = anal[anal["lecture_id"] == lid].sort_values("lecture_minute")
        arc = df.groupby("lecture_minute")[TARGET].mean()
        smoothed = arc.rolling(5, center=True, min_periods=1).mean()
        dur = lec.loc[lec["lecture_id"] == lid, "duration_min"].values[0]
        ax.plot(smoothed.index, smoothed.values,
                color=BAND_COLORS[band], linewidth=2,
                label=f"{band}  ({int(dur)} min)")
        ax.fill_between(smoothed.index, smoothed.values,
                        alpha=0.10, color=BAND_COLORS[band])

    ax.axhline(0, color=GRAY, linestyle=":", linewidth=1)
    ax.set_title("Krzywa obciążenia poznawczego — porównanie trzech wykładów\n"
                 "(multimodal_label wygładzony, okno 5 min)")
    ax.set_xlabel("Minuta wykładu")
    ax.set_ylabel("multimodal_label")
    ax.legend(title="Pasmo trudności", frameon=True, fontsize=11)
    save(fig, "plot_18_arc_comparison.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 19 — Detailed HIGH arc with peak annotations
# ══════════════════════════════════════════════════════════════════════════════
def plot_19_arc_high_detail(anal, lec):
    print("Plot 19: detailed HIGH arc with annotations...")

    high_id = pick_good_lecture(anal, "HIGH", prefer="longest", min_minutes=30)
    df = anal[anal["lecture_id"] == high_id].sort_values("lecture_minute")
    arc = df.groupby("lecture_minute")[TARGET].mean()
    smoothed = arc.rolling(5, center=True, min_periods=1).mean()

    # Find top 3 local peaks for annotation
    from scipy.signal import find_peaks  # type: ignore[import]
    peaks, _ = find_peaks(smoothed.values, distance=8, prominence=0.15)
    top_peaks = sorted(peaks, key=lambda i: smoothed.values[i], reverse=True)[:3]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(smoothed.index, smoothed.values, color=BAND_COLORS["HIGH"], linewidth=2)
    ax.fill_between(smoothed.index, smoothed.values, alpha=0.15, color=BAND_COLORS["HIGH"])
    ax.axhline(0, color=GRAY, linestyle=":", linewidth=1)

    peak_labels = ["Szczyt 1\n(weryfikacja ręczna)", "Szczyt 2\n(weryfikacja ręczna)", "Szczyt 3\n(weryfikacja ręczna)"]
    for i, p in enumerate(sorted(top_peaks)):
        minute = smoothed.index[p]
        val    = smoothed.values[p]
        ax.annotate(
            peak_labels[i],
            xy=(minute, val), xytext=(minute, val + 0.25),
            arrowprops=dict(arrowstyle="->", color="#374151", lw=1.2),
            ha="center", fontsize=8, color="#374151",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFF7ED", edgecolor="#F59E0B", alpha=0.9),
        )

    ax.set_title(f"Szczegółowa krzywa obciążenia poznawczego — wykład HIGH\n({high_id[:30]}…)")
    ax.set_xlabel("Minuta wykładu")
    ax.set_ylabel("multimodal_label (wygładzony)")
    dur = lec.loc[lec["lecture_id"] == high_id, "duration_min"].values[0]
    ax.set_xlim(0, int(dur) + 1)
    save(fig, "plot_19_arc_high_detail.png")


# ══════════════════════════════════════════════════════════════════════════════
# Appendix A1 — Descriptive statistics table
# ══════════════════════════════════════════════════════════════════════════════
def plot_a1_stats_table(train):
    print("Plot A1: descriptive statistics table...")
    cols = FEATURE_COLS + [TARGET]
    desc = train[cols].describe(percentiles=[0.5]).T
    desc = desc[["count", "mean", "std", "min", "50%", "max"]]
    desc.columns = ["N", "Średnia", "Odch.std.", "Min", "Mediana", "Max"]
    desc.index = [FEATURE_LABELS.get(c, c) for c in cols]

    nan_pct = (train[cols].isna().mean() * 100).values
    desc["NaN [%]"] = [f"{v:.1f}" for v in nan_pct]

    for c in ["Średnia", "Odch.std.", "Min", "Mediana", "Max"]:
        desc[c] = desc[c].map(lambda x: f"{x:.4f}" if isinstance(x, float) else x)
    desc["N"] = desc["N"].map(lambda x: f"{int(float(x)):,}")

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.axis("off")
    tbl = ax.table(
        cellText=desc.values,
        colLabels=desc.columns,
        rowLabels=desc.index,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.6)

    # Header row styling
    for j in range(len(desc.columns)):
        tbl[(0, j)].set_facecolor("#1E3A5F")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")
    for i in range(len(desc.index)):
        tbl[(i + 1, -1)].set_facecolor("#EFF6FF")
        tbl[(i + 1, -1)].set_text_props(fontweight="bold")
        if i % 2 == 0:
            for j in range(len(desc.columns)):
                tbl[(i + 1, j)].set_facecolor("#F8FAFC")

    ax.set_title("A1. Statystyki opisowe cech i zmiennej celu\n(zbiór treningowy)",
                 fontsize=13, fontweight="bold", pad=20, y=0.98)
    save(fig, "appendix_a1_stats_table.png")


# ══════════════════════════════════════════════════════════════════════════════
# Appendix A2 — Feature histograms 3×3 grid
# ══════════════════════════════════════════════════════════════════════════════
def plot_a2_histograms(train):
    print("Plot A2: feature histograms grid...")
    cols = ROI_COLS + ["second_normalized", "nlp_windowed"]  # 9 features

    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    axes = axes.flatten()

    for i, col in enumerate(cols):
        ax = axes[i]
        data = train[col].dropna()
        ax.hist(data, bins=60, color=BLUE, alpha=0.75, edgecolor="none", density=True)
        ax.set_title(FEATURE_LABELS.get(col, col), fontsize=11)
        ax.set_ylabel("Gęstość", fontsize=9)
        ax.tick_params(labelsize=8)
        mean_v = data.mean()
        ax.axvline(mean_v, color=RED, linestyle="--", linewidth=1.2,
                   label=f"Średnia={mean_v:.2f}")
        ax.legend(fontsize=7, frameon=False)

    fig.suptitle("A2. Rozkłady cech modelu (zbiór treningowy, po z-scoringu)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    save(fig, "appendix_a2_histograms.png")


# ══════════════════════════════════════════════════════════════════════════════
# Appendix A3 — Box plot multimodal_label by band
# ══════════════════════════════════════════════════════════════════════════════
def plot_a3_boxplot_band(anal):
    print("Plot A3: box plot by band...")
    order = ["LOW", "MEDIUM", "HIGH"]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.boxplot(
        data=anal, x="band", y=TARGET, order=order,
        hue="band", palette=BAND_COLORS, legend=False, width=0.45,
        linewidth=1.5, flierprops=dict(marker="o", markersize=2, alpha=0.2),
        ax=ax,
    )
    ax.axhline(0, color=GRAY, linestyle=":", linewidth=1)
    ax.set_title("A3. multimodal_label według pasma trudności\n"
                 "(z-score wewnątrz wykładu — różnice absolutne między pasmami usunięte)")
    ax.set_xlabel("Pasmo trudności")
    ax.set_ylabel("multimodal_label")
    save(fig, "appendix_a3_boxplot_band.png")


# ══════════════════════════════════════════════════════════════════════════════
# Appendix A4 — Pearson correlation bar chart (detailed, with values)
# ══════════════════════════════════════════════════════════════════════════════
def plot_a4_correlations_detail(train):
    print("Plot A4: detailed correlations with values...")
    corr = train[FEATURE_COLS + [TARGET]].corr()[TARGET].drop(TARGET).sort_values()
    labels = [FEATURE_LABELS.get(c, c) for c in corr.index]
    colors = [RED if v < 0 else GREEN for v in corr.values]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(labels, corr.values, color=colors, height=0.6, edgecolor="none")
    ax.axvline(0, color=GRAY, linewidth=1)

    for bar, val in zip(bars, corr.values):
        x_pos = val + 0.005 if val >= 0 else val - 0.005
        ha = "left" if val >= 0 else "right"
        ax.text(x_pos, bar.get_y() + bar.get_height() / 2,
                f"r={val:.3f}", va="center", ha=ha, fontsize=9, fontweight="bold")

    ax.set_title("A4. Korelacja Pearsona cech z multimodal_label\n(zbiór treningowy, 671 543 rekordów)")
    ax.set_xlabel("Współczynnik korelacji Pearsona (r)")
    ax.set_xlim(
        corr.min() - 0.08,
        corr.max() + 0.08,
    )
    green_patch = mpatches.Patch(color=GREEN, label="Dodatnia korelacja")
    red_patch   = mpatches.Patch(color=RED,   label="Ujemna korelacja")
    ax.legend(handles=[green_patch, red_patch], frameon=True, fontsize=10)
    save(fig, "appendix_a4_correlations.png")


# ══════════════════════════════════════════════════════════════════════════════
# Appendix A5 — Full 10×10 correlation heatmap
# ══════════════════════════════════════════════════════════════════════════════
def plot_a5_full_heatmap(train):
    print("Plot A5: full 10×10 correlation heatmap...")
    all_cols = FEATURE_COLS + [TARGET]
    df = train[all_cols].copy()
    df.columns = [FEATURE_LABELS.get(c, c) for c in all_cols]
    corr = df.corr()

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        corr, annot=True, fmt=".2f",
        cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        linewidths=0.6, linecolor="white",
        annot_kws={"size": 11},
        ax=ax,
    )
    ax.set_title("A5. Pełna macierz korelacji (10 cech + zmienna celu)\n(zbiór treningowy)",
                 fontsize=14, pad=16)
    ax.tick_params(axis="x", rotation=40, labelsize=11)
    ax.tick_params(axis="y", rotation=0,  labelsize=11)
    save(fig, "appendix_a5_full_heatmap.png")


# ══════════════════════════════════════════════════════════════════════════════
# Appendix A6 — Temporal patterns by second_normalized
# ══════════════════════════════════════════════════════════════════════════════
def plot_a6_temporal_patterns(train):
    print("Plot A6: temporal patterns...")
    df = train[["second_normalized", "insula_activation_z", "broca_activation_z",
                "dmn_activation_z", TARGET]].dropna().copy()

    # Bin into 40 buckets across [0, 1]
    df["pos_bin"] = pd.cut(df["second_normalized"], bins=40, labels=False)
    agg = df.groupby("pos_bin").mean(numeric_only=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    lines = [
        ("insula_activation_z", "Insula",        BAND_COLORS["HIGH"],   2.0),
        ("broca_activation_z",  "Broca",          BLUE,                  2.0),
        ("dmn_activation_z",    "DMN",             PURPLE,                1.8),
        (TARGET,                "Cognitive Load",  GRAY,                  2.2),
    ]
    x = np.linspace(0, 100, len(agg))
    for col, label, color, lw in lines:
        ax.plot(x, agg[col], color=color, linewidth=lw, label=label)

    ax.axhline(0, color="#D1D5DB", linewidth=1)
    ax.set_title("A6. Wzorce temporalne — jak cechy zmieniają się przez wykład\n"
                 "(średnia per bin pozycji, zbiór treningowy)")
    ax.set_xlabel("Postęp wykładu [%]")
    ax.set_ylabel("Średnia wartość z-score")
    ax.legend(frameon=True, fontsize=11)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter())
    save(fig, "appendix_a6_temporal.png")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
def main():
    setup_style()
    train, pred, anal, lec = load_data()

    print("Generating plots...")
    plot_02_band_counts(lec)
    plot_03_duration_by_band(lec)
    plot_05_label_histogram(train)
    plot_06_example_arc(anal, lec)
    plot_07_correlations(train)
    plot_08_roi_heatmap(train)
    plot_10_train_test_band()
    plot_11_session_history()
    plot_13_shap_gbt()
    plot_14_shap_rf()
    plot_16_scatter(pred)
    plot_17_residuals(pred)
    plot_18_arc_three(anal, lec)
    plot_19_arc_high_detail(anal, lec)
    plot_a1_stats_table(train)
    plot_a2_histograms(train)
    plot_a3_boxplot_band(anal)
    plot_a4_correlations_detail(train)
    plot_a5_full_heatmap(train)
    plot_a6_temporal_patterns(train)

    print(f"\nDone — {len(list(OUT.glob('*.png')))} PNG files in {OUT}")


if __name__ == "__main__":
    main()
