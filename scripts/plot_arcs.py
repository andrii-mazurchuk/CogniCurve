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


if __name__ == "__main__":
    main()
