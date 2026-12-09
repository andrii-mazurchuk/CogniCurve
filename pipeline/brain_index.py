# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy", "pyarrow"]
# ///
"""
brain_index.py — a label-free load index from TRIBE's predicted cortical activity.

index = mean(multiple-demand parcels) − mean(default-mode parcels), per second, both hemispheres.

The multiple-demand (MD) network is the fronto-parietal system that responds more as almost any
task gets harder (Duncan 2010; Fedorenko, Duncan & Kanwisher 2013); the default-mode network (DMN)
typically quiets during effortful, externally focused processing (Buckner et al. 2008). Their
difference is a common neuroscience proxy for cognitive effort that needs no behavioural label.
Destrieux parcels are mapped to the networks by name below; the mapping is approximate (the atlas
is anatomical, the networks functional).

Output: data/build/brain_index.parquet  (lecture_id, second, md, dmn, index)  — raw, not z-scored
Usage:
    uv run pipeline/brain_index.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MD = ["S_precentral-inf-part", "S_precentral-sup-part", "G_front_middle", "S_front_middle", "S_front_inf",
      "G_front_inf-Opercular", "S_intrapariet_and_P_trans", "G_parietal_sup", "G_insular_short",
      "S_circular_insula_ant", "G_and_S_cingul-Mid-Ant"]
DMN = ["G_cingul-Post-dorsal", "G_cingul-Post-ventral", "G_precuneus", "S_subparietal", "G_pariet_inf-Angular",
       "G_temporal_middle", "G_rectus", "G_and_S_transv_frontopol", "S_suborbital", "G_and_S_cingul-Ant"]


def main():
    cols = lambda names: [f"p_{h}_{n}" for h in "LR" for n in names]
    files = sorted((ROOT / "data" / "build").glob("brain_features*.parquet"))
    parts = []
    for f in files:
        p = pd.read_parquet(f, columns=["lecture_id", "second"] + cols(MD) + cols(DMN))
        parts.append(pd.DataFrame({"lecture_id": p.lecture_id, "second": p.second,
                                   "md": p[cols(MD)].mean(axis=1), "dmn": p[cols(DMN)].mean(axis=1)}))
    out = pd.concat(parts).drop_duplicates(["lecture_id", "second"])
    out["index"] = out.md - out.dmn
    out.to_parquet(ROOT / "data" / "build" / "brain_index.parquet", index=False)
    print(f"{out.lecture_id.nunique()} lectures, {len(out):,} seconds -> data/build/brain_index.parquet")


if __name__ == "__main__":
    main()
