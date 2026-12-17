# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib", "numpy"]
# ///
"""
Small-multiple arc plots: every held-out lecture, actual vs predicted vs time-only,
from results/arcs*.json (written by pipeline/experiments.py).

Output: results/figures/arcs_<target>.png

Usage:
    uv run scripts/plot_arcs.py
"""
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "figures"
TARGETS = {"": "combined label", "_gpt2_perplexity": "GPT-2 half", "_visual_complexity": "visual half"}
BAND = {"HIGH": "#b4433a", "MEDIUM": "#b7791f", "LOW": "#2e7d4f"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, name in TARGETS.items():
        path = ROOT / "results" / f"arcs{suffix}.json"
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        lec = sorted(d["lectures"], key=lambda l: -(l["r"] if l["r"] == l["r"] else -9))
        cols = 6
        rows = math.ceil(len(lec) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.1, rows * 2.2), squeeze=False)
        for ax, l in zip(axes.flat, lec):
            ax.plot(l["minutes"], l["time_only"], color="#9aa6af", lw=1, label="time-only")
            ax.plot(l["minutes"], l["actual"], color="#1b2228", lw=1.8, label="actual")
            ax.plot(l["minutes"], l["predicted"], color="#c2573a", lw=1.8, ls="--", label="model")
            ax.set_title(f"{l['lecture_id'][:6]} {l['band']} · r {l['r']:+.2f} (t {l['r_time_only']:+.2f})",
                         fontsize=8, color=BAND.get(l["band"], "black"))
            ax.tick_params(labelsize=6)
            ax.set_xlabel("min", fontsize=6, labelpad=1)
        for ax in axes.flat[len(lec):]:
            ax.axis("off")
        c = d["config"]
        fig.suptitle(f"Target: {name} · model: {c['features']}, {c['z']} z, trained on {c['train_on']} · "
                     f"5-min smoothed · sorted by r (model vs actual); t = time-only r", fontsize=11)
        axes.flat[0].legend(fontsize=6, loc="upper left")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        out = OUT / f"arcs_{name.split()[0].lower().replace('-', '')}.png"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print("wrote", out)


def plot_dataiku_test():
    """Dataiku SESSION5's own predictions on its long test lectures (incl. the leaked one)."""
    import numpy as np
    import pandas as pd
    test = ROOT / "data" / "build" / "faithful" / "test.csv"
    pred = ROOT / "data" / "golden" / "cognitive_load_predicted.csv"
    if not (test.exists() and pred.exists()):
        return
    t = pd.read_csv(test, usecols=["lecture_id", "second", "multimodal_label"]).dropna().reset_index(drop=True)
    p = pd.read_csv(pred, usecols=["multimodal_label", "prediction"]).dropna().reset_index(drop=True)
    assert np.allclose(t.multimodal_label, p.multimodal_label)  # same rows, same order
    t["prediction"] = p.prediction
    sm = lambda s: s.rolling(300, center=True, min_periods=1).mean()
    lec = [(lid, g.sort_values("second")) for lid, g in t.groupby("lecture_id") if len(g) >= 1800]
    lec.sort(key=lambda x: x[0] != "13_007_B_ES5Y6qchA")
    cols = 4
    rows = math.ceil(len(lec) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 2.6), squeeze=False)
    for ax, (lid, g) in zip(axes.flat, lec):
        g = g.drop_duplicates("second")  # the leaked lecture is duplicated many times over
        a, q = sm(g.multimodal_label), sm(g.prediction)
        m = g.second / 60
        ax.plot(m, a, color="#1b2228", lw=1.6, label="actual")
        ax.plot(m, q, color="#c2573a", lw=1.6, ls="--", label="Dataiku GBT")
        leaked = lid == "13_007_B_ES5Y6qchA"
        ax.set_title(f"{lid[:6]}{'  LEAKED (also in train)' if leaked else ''} · r {a.corr(q):+.2f}",
                     fontsize=9, color="#b4433a" if leaked else "black")
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(lec):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Dataiku SESSION5 GBT (the reported model) on its long test lectures · 5-min smoothed", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "dataiku_test_arcs.png", dpi=110)
    plt.close(fig)
    print("wrote", OUT / "dataiku_test_arcs.png")


def plot_final():
    """Final headline model on the held-out test lectures (results/final_test_arcs.json)."""
    path = ROOT / "results" / "final_test_arcs.json"
    if not path.exists():
        return
    lec = sorted(json.loads(path.read_text()), key=lambda l: (-(len(l["minutes"])), l["lecture_id"]))
    lec = [l for l in lec if len(l["minutes"]) >= 30] + [l for l in lec if len(l["minutes"]) < 30][:4]
    cols, rows = 5, math.ceil(len(lec) / 5)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 2.3), squeeze=False)
    for ax, l in zip(axes.flat, lec):
        ax.plot(l["minutes"], l["time_only"], color="#9aa6af", lw=1, label="time-only")
        ax.plot(l["minutes"], l["actual"], color="#1b2228", lw=1.8, label="actual")
        ax.plot(l["minutes"], l["predicted"], color="#c2573a", lw=1.8, ls="--", label="model")
        r = "n/a" if l["r"] is None else f"{l['r']:+.2f}"
        t = "n/a" if l["r_time_only"] is None else f"{l['r_time_only']:+.2f}"
        ax.set_title(f"{l['lecture_id'][:6]} {l['band']} · r {r} (t {t})", fontsize=8, color=BAND.get(l["band"], "black"))
        ax.tick_params(labelsize=6)
    for ax in axes.flat[len(lec):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=6, loc="upper left")
    fig.suptitle("Final model on held-out test lectures (long first) · target: GPT-2 half · "
                 "brain-parcel PCs · 5-min smoothed · t = time-only r", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "final_test_arcs.png", dpi=110)
    plt.close(fig)
    print("wrote", OUT / "final_test_arcs.png")


def plot_final_v2():
    """Phase-2 final model on the frozen test lectures (results/final_v2_test_arcs.json, minutes)."""
    path = ROOT / "results" / "final_v2_test_arcs.json"
    if not path.exists():
        return
    lec = sorted(json.loads(path.read_text()), key=lambda l: (-(len(l["minutes"])), l["lecture_id"]))
    lec = [l for l in lec if len(l["minutes"]) >= 30] + [l for l in lec if len(l["minutes"]) < 30][:4]
    cols, rows = 5, math.ceil(len(lec) / 5)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 2.3), squeeze=False)
    for ax, l in zip(axes.flat, lec):
        ax.plot(l["minutes"], l["words_only"], color="#9aa6af", lw=1, label="words/min only")
        ax.plot(l["minutes"], l["actual"], color="#1b2228", lw=1.8, label="judge (actual)")
        ax.plot(l["minutes"], l["predicted"], color="#c2573a", lw=1.8, ls="--", label="model")
        ax.set_title(f"{l['lecture_id'][:6]} {l['band']} · r {l['r']:+.2f} (w {l['r_words']:+.2f})",
                     fontsize=8, color=BAND.get(l["band"], "black"))
        ax.tick_params(labelsize=6)
    for ax in axes.flat[len(lec):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=6, loc="upper left")
    fig.suptitle("Final model on frozen test lectures (long first) · target: LLM-judge difficulty · "
                 "200 vertex PCs · 5-min smoothed · w = words/min-only r", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "final_v2_test_arcs.png", dpi=110)
    plt.close(fig)
    print("wrote", OUT / "final_v2_test_arcs.png")


if __name__ == "__main__":
    main()
    plot_dataiku_test()
    plot_final()
    plot_final_v2()
