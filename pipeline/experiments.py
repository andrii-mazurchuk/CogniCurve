# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy", "scikit-learn", "xgboost"]
# ///
"""
experiments.py — does the model get the *shape* of a lecture's load arc right?

The product claim is an arc, not exact per-second values, so the main metric is
per-lecture Pearson r between the predicted and actual arc, both smoothed with a
5-minute centred moving average (as in the report's arc plots).

Controls:
    chance   r between a lecture's actual arc and a *different* lecture's actual arc
             (time-normalised). Smoothed curves correlate by accident; a model must beat this.
    time     model that only sees second_normalized (position in lecture).

Grid (XGBoost, moderately regularised):
    z        expanding (Dataiku) | whole (whole-lecture z)   -> data/build/clean{,_whole}
    train_on all lectures | long (>= 30 min)
    features time | brain | orig (report's 9) | brain_roll (brain + 60 s / 300 s rolling means)
    target   raw (smooth60 = train on 60 s smoothed label: available, no gain in run 1)
    label    multimodal_label | gpt2_perplexity_z | visual_complexity_z

Selection uses 5-fold GroupKFold CV on train lectures; test lectures are reported
alongside. Evaluation is on long test lectures (the use case) and on all.

Output: results/experiments.json, results/arcs.json (arcs of best config + time baseline)

Usage:
    uv run pipeline/experiments.py              # full grid
    uv run pipeline/experiments.py --quick      # 2 configs, sampled, smoke test
"""
import argparse
import itertools
import json
import subprocess
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
ON_KAGGLE = Path("/kaggle/input").exists()
ROI_Z = ["mPFC_z", "dlPFC_activation_z", "broca_activation_z", "stg_activation_z",
         "dmn_activation_z", "insula_activation_z", "global_activation_z"]
TARGET, SMOOTH_EVAL, LONG_MIN = "multimodal_label", 300, 30
# multimodal_label = 0.5 * gpt2_perplexity_z + 0.5 * visual_complexity_z; brain ROIs correlate
# with the two halves in opposite directions, so each half is also tried as a target on its own.
LABELS = ["multimodal_label", "gpt2_perplexity_z", "visual_complexity_z"]


def data_dir() -> Path:
    if ON_KAGGLE:
        return next(Path("/kaggle/input").rglob("build")).parent
    return ROOT / "data"


def gpu() -> bool:
    try:
        return subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


def smooth(s: pd.Series, w: int) -> pd.Series:
    return s.rolling(w, center=True, min_periods=1).mean()


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=[TARGET]).sort_values(["lecture_id", "second"]).reset_index(drop=True)
    df["nlp_windowed"] = df["nlp_windowed"].fillna(df["nlp_windowed"].median())
    g = df.groupby("lecture_id", sort=False)
    for c in ROI_Z:
        for w in (60, 300):
            df[f"{c}_r{w}"] = g[c].transform(lambda s: s.rolling(w, min_periods=1).mean())
    df["target_smooth60"] = g[TARGET].transform(lambda s: smooth(s, 60))
    df["is_long"] = df.duration_s >= LONG_MIN * 60
    return df


N_PC = 20
FEATURES = {
    "time": ["second_normalized"],
    "brain": ROI_Z,
    "orig": ["second_normalized", "nlp_windowed"] + ROI_Z,
    "brain_roll": ["second_normalized", "nlp_windowed"] + ROI_Z
                  + [f"{c}_r{w}" for c in ROI_Z for w in (60, 300)],
    # filled by add_parcels() once brain_features.parquet is loaded
    "parcels": [], "parcels_pca": [f"pc{i}" for i in range(N_PC)],
    "parcels_orig": ["second_normalized", "nlp_windowed"] + ROI_Z + [f"pc{i}" for i in range(N_PC)],
}
GRID_FEATURES = ["time", "brain", "orig", "parcels", "parcels_pca", "parcels_orig"]
_PARCELS = None


def parcel_files():
    """brain_features.parquet (extract_features.py) + brain_features_extra.parquet (tribe_inference.py)."""
    base = Path("/kaggle/input") if ON_KAGGLE else ROOT / "data" / "build"
    return sorted(base.rglob("brain_features*.parquet"))


def parcels_file():
    return next(iter(parcel_files()), None)


def add_parcels(df: pd.DataFrame, expanding: bool) -> pd.DataFrame:
    """Join the 148 Destrieux parcel means and z-score them within each lecture."""
    global _PARCELS
    if _PARCELS is None:
        _PARCELS = pd.concat(map(pd.read_parquet, parcel_files())).drop_duplicates(["lecture_id", "second"])
        _PARCELS = _PARCELS[["lecture_id", "second"] + [c for c in _PARCELS if c.startswith("p_")]]
    cols = [c for c in _PARCELS if c.startswith("p_")]
    df = df.merge(_PARCELS, on=["lecture_id", "second"], how="left")
    g = df.groupby("lecture_id", sort=False)[cols]
    if expanding:
        mu = g.expanding().mean().reset_index(level=0, drop=True).sort_index()
        sd = g.expanding().std().reset_index(level=0, drop=True).sort_index()
    else:
        mu, sd = g.transform("mean"), g.transform("std")
    z = ((df[cols] - mu) / sd.where(sd > 1e-6, 1.0)).fillna(0).astype("float32")
    z.columns = ["z" + c for c in cols]
    FEATURES["parcels"] = list(z.columns)
    return pd.concat([df.drop(columns=cols), z], axis=1)


def add_pca(tr: pd.DataFrame, te: pd.DataFrame):
    from sklearn.decomposition import PCA
    pca = PCA(N_PC, random_state=0).fit(tr[FEATURES["parcels"]])
    for d in (tr, te):
        d[[f"pc{i}" for i in range(N_PC)]] = pca.transform(d[FEATURES["parcels"]]).astype("float32")
    return tr, te


def arc_scores(df: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    d = df[["lecture_id", "is_long", TARGET]].assign(pred=pred)
    rows = []
    for lid, g in d.groupby("lecture_id", sort=False):
        a, p = smooth(g[TARGET], SMOOTH_EVAL), smooth(g.pred, SMOOTH_EVAL)
        r = a.corr(p) if a.std() > 0 and p.std() > 0 else np.nan
        rows.append({"lecture_id": lid, "is_long": g.is_long.iloc[0], "r": r,
                     "r2_smooth": 1 - ((a - p) ** 2).sum() / ((a - a.mean()) ** 2).sum()})
    return pd.DataFrame(rows)


def summarize(s: pd.DataFrame) -> dict:
    out = {}
    for name, part in [("all", s), ("long", s[s.is_long])]:
        out[name] = {"n": len(part), "median_r": round(part.r.median(), 3),
                     "mean_r": round(part.r.mean(), 3), "share_r_gt_0.5": round((part.r > .5).mean(), 3),
                     "median_r2_smooth": round(part.r2_smooth.median(), 3)}
    return out


def chance(df: pd.DataFrame, n_grid=200, seed=0) -> dict:
    """r between each lecture's arc and a random other lecture's arc, on normalised time."""
    curves = {}
    for lid, g in df.groupby("lecture_id"):
        a = smooth(g[TARGET].reset_index(drop=True), SMOOTH_EVAL)
        curves[lid] = (g.is_long.iloc[0], np.interp(np.linspace(0, 1, n_grid), np.linspace(0, 1, len(a)), a))
    ids, rng, out = list(curves), np.random.default_rng(seed), {}
    for name, pool in [("all", ids), ("long", [i for i in ids if curves[i][0]])]:
        rs = [np.corrcoef(curves[i][1], curves[j][1])[0, 1]
              for i in pool for j in rng.choice([k for k in pool if k != i], 5)]
        rs = pd.Series(rs)
        out[name] = {"median_r": round(rs.median(), 3), "mean_r": round(rs.mean(), 3),
                     "share_r_gt_0.5": round((rs > .5).mean(), 3)}
    return out


def model(quick=False):
    return XGBRegressor(n_estimators=100 if quick else 400, learning_rate=0.05, max_depth=6,
                        subsample=0.8, colsample_bytree=0.8, min_child_weight=50,
                        tree_method="hist", device="cuda" if gpu() else "cpu", random_state=0)


def run(train, test, feats, target, train_on, quick):
    tr = train[train.is_long] if train_on == "long" else train
    # CV on train lectures (selection), always scored on whatever lectures are held out
    cv_scores = []
    for fit_idx, val_idx in GroupKFold(5).split(tr, groups=tr.lecture_id):
        m = model(quick).fit(tr.iloc[fit_idx][feats], tr.iloc[fit_idx][target])
        cv_scores.append(arc_scores(tr.iloc[val_idx], m.predict(tr.iloc[val_idx][feats])))
    m = model(quick).fit(tr[feats], tr[target])
    pred = m.predict(test[feats])
    return summarize(pd.concat(cv_scores)), summarize(arc_scores(test, pred)), pred, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--labels", nargs="+", default=LABELS)
    args = ap.parse_args()
    for label in args.labels:
        run_label(label, args)


def run_label(label, args):
    global TARGET
    TARGET = label
    suffix = "" if label == "multimodal_label" else "_" + label.removesuffix("_z")
    print(f"=== label: {label}")
    out_dir = Path("/kaggle/working/results") if ON_KAGGLE else ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("gpu:", gpu())

    data = {}
    for z, folder in [("expanding", "clean"), ("whole", "clean_whole")]:
        tr = prepare(pd.read_csv(data_dir() / "build" / folder / "train.csv"))
        te = prepare(pd.read_csv(data_dir() / "build" / folder / "test.csv"))
        if args.quick:
            keep = tr.lecture_id.drop_duplicates().sample(40, random_state=0)
            tr = tr[tr.lecture_id.isin(keep)].reset_index(drop=True)
        if parcels_file() is not None:
            tr, te = add_pca(add_parcels(tr, z == "expanding"), add_parcels(te, z == "expanding"))
        data[z] = (tr, te)

    report = {"chance": {z: chance(te) for z, (_, te) in data.items()}, "runs": []}
    print("chance:", json.dumps(report["chance"]))
    feats = GRID_FEATURES if parcels_file() is not None else [f for f in GRID_FEATURES if "parcels" not in f]
    grid = list(itertools.product(["expanding", "whole"], ["all", "long"], feats, ["raw"]))
    if args.quick:
        grid = [("whole", "all", "time", "raw"), ("expanding", "all", "parcels_pca", "raw"), ("whole", "all", "parcels", "raw")]
    best, best_key = None, -np.inf
    for z, train_on, fset, tgt in grid:
        t0 = time.time()
        tr, te = data[z]
        target = TARGET if tgt == "raw" else "target_smooth60"
        cv, test_s, pred, m = run(tr, te, FEATURES[fset], target, train_on, args.quick)
        rec = {"z": z, "train_on": train_on, "features": fset, "target": tgt, "cv": cv, "test": test_s,
               "seconds": round(time.time() - t0, 1)}
        report["runs"].append(rec)
        print(f"{z:9s} {train_on:4s} {fset:10s} {tgt:8s} | CV long med r {cv['long']['median_r']:+.3f}"
              f" | test long med r {test_s['long']['median_r']:+.3f} all {test_s['all']['median_r']:+.3f}"
              f" | {rec['seconds']}s")
        if fset != "time" and cv["long"]["median_r"] > best_key:
            best_key, best = cv["long"]["median_r"], (rec, pred, te, m, FEATURES[fset])
        (out_dir / f"experiments{suffix}.json").write_text(json.dumps(report, indent=2))

    # Arcs for the review artifact: best config vs time-only baseline, per test lecture (minute grid)
    rec, pred, te, m, feats = best
    tr_b = data[rec["z"]][0]
    tr_b = tr_b[tr_b.is_long] if rec["train_on"] == "long" else tr_b
    tgt = TARGET if rec["target"] == "raw" else "target_smooth60"
    time_pred = model(args.quick).fit(tr_b[["second_normalized"]], tr_b[tgt]).predict(te[["second_normalized"]])
    d = te[["lecture_id", "band", "second", TARGET]].assign(pred=pred, time_pred=time_pred)
    arcs = []
    for lid, g in d.groupby("lecture_id"):
        sm = {c: smooth(g[c].reset_index(drop=True), SMOOTH_EVAL) for c in [TARGET, "pred", "time_pred"]}
        idx = np.arange(0, len(g), 60)
        arcs.append({"lecture_id": lid, "band": g.band.iloc[0], "minutes": (idx / 60).round(1).tolist(),
                     "actual": sm[TARGET].iloc[idx].round(4).tolist(),
                     "predicted": sm["pred"].iloc[idx].round(4).tolist(),
                     "time_only": sm["time_pred"].iloc[idx].round(4).tolist(),
                     "r": round(sm[TARGET].corr(sm["pred"]), 3),
                     "r_time_only": round(sm[TARGET].corr(sm["time_pred"]), 3)})
    imp = dict(sorted(zip(feats, map(float, m.feature_importances_)), key=lambda kv: -kv[1]))
    (out_dir / f"arcs{suffix}.json").write_text(json.dumps({"config": {k: rec[k] for k in ["z", "train_on", "features", "target"]},
                                                   "importance": imp, "lectures": arcs}, indent=1))
    print("best:", {k: rec[k] for k in ["z", "train_on", "features", "target"]}, "test:", rec["test"])


if __name__ == "__main__":
    main()
