# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy", "scikit-learn", "xgboost", "pyarrow", "joblib"]
# ///
"""
final_model.py — train the final models on the clean train lectures, score ONCE on the
held-out test lectures, save the headline model for predict.py.

Headline (chosen from repeated CV, results/cv_summary.json):
    target    gpt2_perplexity_z  (GPT-2 half of the report's label; the half brain
              activity tracks — TRIBE was run on audio only)
    features  20 principal components of the 148 Destrieux parcel means, each parcel
              z-scored within the lecture with an EXPANDING window (causal: uses only the
              seconds so far, so it also works on a lecture that is still playing)
    model     XGBoost, 400 trees, lr 0.05, depth 6, subsample 0.8, colsample 0.8,
              min_child_weight 50

Comparison rows, same split and metric:
    report    multimodal_label, whole-lecture z, the report's 9 features
    time-only position in the lecture alone, for each target

Metric: per test lecture, Pearson r between actual and predicted arcs, both 5-minute
centred moving averages; median over lectures (all / long >= 30 min), share with r > 0.5,
share of lectures where the model beats time-only; plus per-second R2 for reference.

Output: models/final/{model.json, pca.joblib, config.json}, results/final_metrics.json,
        results/final_test_arcs.json
Usage:
    uv run pipeline/final_model.py
"""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "data" / "build"
ROI_Z = ["mPFC_z", "dlPFC_activation_z", "broca_activation_z", "stg_activation_z",
         "dmn_activation_z", "insula_activation_z", "global_activation_z"]
ORIG = ["second_normalized", "nlp_windowed"] + ROI_Z
N_PC, SMOOTH, LONG_MIN, SEED = 20, 300, 30, 0
XGB = dict(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
           min_child_weight=50, tree_method="hist", random_state=SEED)


def expanding_z(x: np.ndarray) -> np.ndarray:
    """Per-column z-score of each row against all rows up to it (ddof=1); first row -> 0."""
    n = np.arange(1, len(x) + 1, dtype=np.float64)[:, None]
    s, s2 = np.cumsum(x, 0, dtype=np.float64), np.cumsum(x.astype(np.float64) ** 2, 0)
    mean = s / n
    var = (s2 - n * mean ** 2) / np.maximum(n - 1, 1)
    sd = np.sqrt(np.clip(var, 0, None))  # first row: 0 -> divided by 1 -> z = 0, as in pandas/Dataiku
    return ((x - mean) / np.where(sd > 1e-6, sd, 1.0)).astype(np.float32)


def parcels_z(lectures: list[str]) -> pd.DataFrame:
    """Expanding-z parcel features per lecture, from every brain_features*.parquet."""
    files = sorted(BUILD.glob("brain_features*.parquet"))
    cols = [c for c in pd.read_parquet(files[0]).columns if c.startswith("p_")]
    out = []
    for f in files:
        p = pd.read_parquet(f, columns=["lecture_id", "second"] + cols)
        p = p[p.lecture_id.isin(lectures)]
        for lid, g in p.groupby("lecture_id", sort=False):
            g = g.sort_values("second")
            z = pd.DataFrame(expanding_z(g[cols].to_numpy(np.float32)), columns=cols)
            z.insert(0, "second", g.second.to_numpy()); z.insert(0, "lecture_id", lid)
            out.append(z)
    return pd.concat(out, ignore_index=True).drop_duplicates(["lecture_id", "second"]), cols


def smooth(a):
    return pd.Series(a).rolling(SMOOTH, center=True, min_periods=1).mean()


def arcs(df, label, pred):
    rows = {}
    for lid, g in df.assign(_p=pred).groupby("lecture_id", sort=False):
        a, p = smooth(g[label].to_numpy()), smooth(g._p.to_numpy())
        rows[lid] = (a.corr(p) if a.std() > 0 and p.std() > 0 else np.nan, a, p, g)
    return rows


def summarize(r_model, r_time, long_ids):
    s = pd.DataFrame({"r": r_model, "t": r_time})
    out = {}
    for name, part in [("all", s), ("long", s[s.index.isin(long_ids)])]:
        out[name] = {"lectures": int(part.r.notna().sum()), "median_r": round(part.r.median(), 3),
                     "share_r_gt_0.5": round((part.r > .5).mean(), 3),
                     "time_only_median_r": round(part.t.median(), 3),
                     "beats_time_only": round((part.r > part.t).mean(), 3)}
    return out


def fit(tr, feats, label):
    return XGBRegressor(**XGB).fit(tr[feats], tr[label])


def main():
    tr0, te0 = pd.read_csv(BUILD / "clean" / "train.csv"), pd.read_csv(BUILD / "clean" / "test.csv")
    trw, tew = pd.read_csv(BUILD / "clean_whole" / "train.csv"), pd.read_csv(BUILD / "clean_whole" / "test.csv")
    for d in (tr0, te0, trw, tew):
        d["nlp_windowed"] = d["nlp_windowed"].fillna(tr0["nlp_windowed"].median())
    pz, pcols = parcels_z(sorted(set(tr0.lecture_id) | set(te0.lecture_id)))
    tr, te = tr0.merge(pz, on=["lecture_id", "second"]), te0.merge(pz, on=["lecture_id", "second"])
    pca = PCA(N_PC, random_state=SEED).fit(tr[pcols].sample(min(len(tr), 150_000), random_state=SEED))
    pcs = [f"pc{i}" for i in range(N_PC)]
    tr[pcs], te[pcs] = pca.transform(tr[pcols]), pca.transform(te[pcols])
    long_ids = set(te.loc[te.duration_s >= LONG_MIN * 60, "lecture_id"])
    print(f"train {tr.lecture_id.nunique()} lectures / {len(tr):,} s · test {te.lecture_id.nunique()} lectures "
          f"({len(long_ids)} long) / {len(te):,} s")

    results, saved = {}, {}
    runs = [("headline", "gpt2_perplexity_z", tr, te, pcs), ("report", "multimodal_label", trw, tew, ORIG)]
    for name, label, a, b, feats in runs:
        a, b = a.dropna(subset=[label]), b.dropna(subset=[label]).reset_index(drop=True)
        m, t = fit(a, feats, label), fit(a, ["second_normalized"], label)
        pm, pt = m.predict(b[feats]), t.predict(b[["second_normalized"]])
        am, at = arcs(b, label, pm), arcs(b, label, pt)
        r_m = {k: v[0] for k, v in am.items()}; r_t = {k: at[k][0] for k in am}
        results[name] = {"target": label, "features": feats if feats is ORIG else f"{N_PC} parcel PCs",
                         "z": "expanding" if name == "headline" else "whole",
                         "per_second_r2": round(r2_score(b[label], pm), 4),
                         "per_second_r2_time_only": round(r2_score(b[label], pt), 4),
                         **summarize(r_m, r_t, long_ids)}
        print(name, json.dumps(results[name]["long"]), "| all", json.dumps(results[name]["all"]))
        saved[name] = (m, am, at)

    out = ROOT / "models" / "final"
    out.mkdir(parents=True, exist_ok=True)
    m, am, at = saved["headline"]
    m.save_model(out / "model.json")
    joblib.dump(pca, out / "pca.joblib")
    (out / "config.json").write_text(json.dumps({
        "target": "gpt2_perplexity_z", "z": "expanding", "parcels": pcols, "n_pc": N_PC, "xgb": XGB,
        "smooth_s": SMOOTH, "trained_on": sorted(tr.lecture_id.unique())}, indent=1))
    (ROOT / "results" / "final_metrics.json").write_text(json.dumps(results, indent=2))
    test_arcs = []
    for lid, (r, a, p, g) in am.items():
        idx = np.arange(0, len(g), 60)
        test_arcs.append({"lecture_id": lid, "band": g.band.iloc[0], "minutes": (g.second.to_numpy()[idx] / 60).round(1).tolist(),
                          "actual": a.iloc[idx].round(4).tolist(), "predicted": p.iloc[idx].round(4).tolist(),
                          "time_only": at[lid][2].iloc[idx].round(4).tolist(), "r": None if np.isnan(r) else round(r, 3),
                          "r_time_only": None if np.isnan(at[lid][0]) else round(at[lid][0], 3)})
    (ROOT / "results" / "final_test_arcs.json").write_text(json.dumps(test_arcs))
    print("saved", out)


if __name__ == "__main__":
    main()
