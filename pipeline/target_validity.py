# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy", "scikit-learn", "xgboost", "pyarrow"]
# ///
"""
target_validity.py — phase 2, A4: which per-minute difficulty target is worth predicting?

Everything at minute resolution (minute m = seconds [3 + 60m, 63 + 60m), as the judges saw it).

1. Agreement: within-lecture correlations between every candidate target and the validators
   (brain index MD-DMN, YouTube replay heatmap position-detrended), raw and with words/minute
   partialled out (TRIBE ran on audio only; its output largely encodes speech rate).
2. Predictability: lecture-grouped CV (5 folds x 3 repeats, band-stratified). XGBoost on
   time | words (time + words/min) | brain (20 parcel PCs, expanding-z, PCA in-fold) |
   brain+words. brain+words minus words = what the brain adds beyond speech rate.
   Metric as cv_eval.py: per lecture, Pearson r of 5-minute centred moving averages of actual
   vs predicted; median over lectures >= 10 min and >= 30 min (long).

Output: results/target_validity.json, data/build/minutes.parquet
Usage:  uv run pipeline/target_validity.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBRegressor
from final_model import expanding_z

ROOT = Path(__file__).resolve().parent.parent
BUILD, SRC = ROOT / "data" / "build", ROOT / "data" / "source"
TRIM, N_PC, SMOOTH_MIN, MIN_LEN, LONG_MIN = 3, 20, 5, 10, 30
DIMS = ["novelty", "abstraction", "prerequisites", "density"]
TARGETS = ["gpt2", "visual", "fk", "label", "judge", "judge_novelty"]
XGB = dict(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
           min_child_weight=20, tree_method="hist", random_state=0)


def minute(sec):
    return (sec - TRIM) // 60


def build():
    per_s = pd.concat([pd.read_csv(BUILD / "clean" / f"{s}.csv") for s in ("train", "test")])
    per_s["minute"] = minute(per_s.second)
    m = per_s.groupby(["lecture_id", "minute"]).agg(
        band=("band", "first"), duration_s=("duration_s", "first"), n_s=("second", "size"),
        gpt2=("gpt2_perplexity_z", "mean"), visual=("visual_complexity_z", "mean"),
        fk=("nlp_windowed", "mean"), label=("multimodal_label", "mean")).reset_index()
    m = m[m.n_s >= 30]  # drop a trailing partial minute

    bi = pd.read_parquet(BUILD / "brain_index.parquet")
    bi["minute"] = minute(bi.second)
    m = m.merge(bi.groupby(["lecture_id", "minute"])["index"].mean().rename("brain_index").reset_index(), how="left")

    j = pd.read_csv(ROOT / "results" / "judge_scores_geval.csv").pivot_table(
        index=["lecture_id", "minute"], columns="dimension", values="score")
    j["judge"] = j[DIMS].mean(axis=1)
    m = m.merge(j[["judge", "novelty"]].rename(columns={"novelty": "judge_novelty"}).reset_index(), how="left")

    words = []
    for lid in m.lecture_id.unique():
        t = pd.read_csv(ROOT / "data" / "tsv" / f"{lid}.tsv", sep="\t", keep_default_na=False, usecols=["start"])
        words.append(minute(t.start.astype(float)).astype(int).value_counts().rename("wpm")
                     .rename_axis("minute").reset_index().assign(lecture_id=lid))
    m = m.merge(pd.concat(words), how="left").fillna({"wpm": 0})

    h = pd.read_csv(SRC / "youtube_heatmaps.csv").dropna(subset=["value"])
    hm = []
    for lid, g in h.groupby("lecture_id"):
        mm = m.loc[m.lecture_id == lid, "minute"]
        mid = TRIM + 60 * mm + 30
        hm.append(pd.DataFrame({"lecture_id": lid, "minute": mm,
                                "heatmap": np.interp(mid, (g.start_s + g.end_s) / 2, g.value)}))
    m = m.merge(pd.concat(hm), how="left")
    m["pos"] = (TRIM + 60 * m.minute + 30) / m.duration_s
    # position-detrend: subtract the mean heatmap at that relative position (20 bins, all lectures);
    # the first and last minutes are replayed everywhere, which says nothing about difficulty
    b = (m.pos.clip(0, .999) * 20).astype(int)
    m["heatmap_dt"] = m.heatmap - m.groupby(b).heatmap.transform("mean")

    # parcel PCs need per-lecture expanding z at second level, then minute means
    files = sorted(BUILD.glob("brain_features*.parquet"))
    cols = [c for c in pd.read_parquet(files[0]).columns if c.startswith("p_")]
    lids, parts = set(m.lecture_id), []
    for f in files:
        p = pd.read_parquet(f, columns=["lecture_id", "second"] + cols)
        for lid, g in p[p.lecture_id.isin(lids)].groupby("lecture_id", sort=False):
            g = g.drop_duplicates("second").sort_values("second")
            z = pd.DataFrame(expanding_z(g[cols].to_numpy(np.float32)), columns=cols)
            z["minute"] = minute(g.second.to_numpy())
            parts.append(z.groupby("minute").mean().reset_index().assign(lecture_id=lid))
        lids -= set(p.lecture_id)
    m = m.merge(pd.concat(parts), on=["lecture_id", "minute"], how="left")
    return m.sort_values(["lecture_id", "minute"]).reset_index(drop=True), cols


def wz(m, c):
    g = m.groupby("lecture_id")[c]
    return (m[c] - g.transform("mean")) / g.transform("std")


def resid(y, x):
    ok = y.notna() & x.notna()
    b = np.polyfit(x[ok], y[ok], 1)
    return y - np.polyval(b, x)


def agreement(m):
    z = pd.DataFrame({c: wz(m, c) for c in TARGETS + ["brain_index", "heatmap_dt", "wpm"]})
    z["lecture_id"] = m.lecture_id
    out = {}
    for t in TARGETS + ["brain_index"]:
        row = {}
        for v in ["brain_index", "heatmap_dt", "wpm"] + TARGETS:
            if v == t:
                continue
            d = z[list(dict.fromkeys([t, v, "wpm", "lecture_id"]))].dropna()
            raw = d[t].corr(d[v])
            part = None if v == "wpm" else resid(d[t], d.wpm).corr(resid(d[v], d.wpm))
            per_lec = d.groupby("lecture_id").filter(lambda g: len(g) >= MIN_LEN).groupby("lecture_id").apply(
                lambda g: g[t].corr(g[v]), include_groups=False)
            row[v] = {"r": round(raw, 3), "r_partial_wpm": None if part is None else round(part, 3),
                      "median_lecture_r": round(per_lec.median(), 3), "n_minutes": len(d)}
        out[t] = row
    return out


def arc_r(lids, y, p):
    d = pd.DataFrame({"l": lids, "y": y, "p": p})
    r = {}
    for lid, g in d.groupby("l", sort=False):
        a = g.y.rolling(SMOOTH_MIN, center=True, min_periods=1).mean()
        b = g.p.rolling(SMOOTH_MIN, center=True, min_periods=1).mean()
        r[lid] = a.corr(b) if a.std() > 0 and b.std() > 0 else np.nan
    return r


def predictability(m, cols, reps=3, folds=5):
    pcs = [f"pc{i}" for i in range(N_PC)]
    feats = {"time": ["pos"], "words": ["pos", "wpm"], "brain": pcs, "brain+words": pcs + ["wpm"]}
    lec = m.groupby("lecture_id").agg(band=("band", "first"), n=("minute", "size"))
    lec = lec[lec.n >= MIN_LEN]
    m = m[m.lecture_id.isin(lec.index)].reset_index(drop=True)
    m["wpm"] = wz(m, "wpm")  # speech rate relative to the lecture, like the expanding-z parcels
    out = {}
    for t in TARGETS:
        d = m.dropna(subset=[t]).reset_index(drop=True)
        d[t] = wz(d, t)  # arc shape only
        r_by = {f: {} for f in feats}
        for rep in range(reps):
            lid = lec.index.intersection(d.lecture_id.unique()).to_numpy()
            for tr_l, te_l in StratifiedGroupKFold(folds, shuffle=True, random_state=rep).split(
                    lid, lec.band[lid], groups=lid):
                tr, te = d[d.lecture_id.isin(lid[tr_l])].copy(), d[d.lecture_id.isin(lid[te_l])].copy()
                pca = PCA(N_PC, random_state=0).fit(tr[cols])
                tr[pcs], te[pcs] = pca.transform(tr[cols]), pca.transform(te[cols])
                for f, fs in feats.items():
                    p = XGBRegressor(**XGB).fit(tr[fs], tr[t]).predict(te[fs])
                    for k, v in arc_r(te.lecture_id, te[t], p).items():
                        r_by[f].setdefault(k, []).append(v)
        long_ids = set(lec.index[lec.n >= LONG_MIN])
        res = {}
        for f, rs in r_by.items():
            r = pd.Series({k: np.nanmean(v) for k, v in rs.items()})
            res[f] = {"median_r": round(r.median(), 3), "long_median_r": round(r[r.index.isin(long_ids)].median(), 3),
                      "n": len(r), "n_long": int(r.index.isin(long_ids).sum()), "_r": r}
        for f in ("brain", "brain+words"):
            base = "time" if f == "brain" else "words"
            res[f][f"beats_{base}"] = round((res[f]["_r"] > res[base]["_r"]).mean(), 3)
        for f in res:
            res[f].pop("_r")
        out[t] = res
        print(t, {f: (v["median_r"], v["long_median_r"]) for f, v in res.items()}, flush=True)
    return out


def main():
    m, cols = build()
    m.drop(columns=cols).to_parquet(BUILD / "minutes.parquet", index=False)
    print(f"{m.lecture_id.nunique()} lectures, {len(m):,} minutes; judge on {m.judge.notna().sum():,}, "
          f"heatmap on {m.heatmap.notna().sum():,}")
    res = {"setup": {"lectures": int(m.lecture_id.nunique()), "minutes": len(m), "smooth_min": SMOOTH_MIN,
                     "min_len_min": MIN_LEN, "long_min": LONG_MIN, "cv": "5 folds x 3 repeats, band-stratified"},
           "agreement": agreement(m), "predictability": predictability(m, cols)}
    (ROOT / "results" / "target_validity.json").write_text(json.dumps(res, indent=2))
    a = res["agreement"]
    print(pd.DataFrame({t: {v: x["r"] for v, x in row.items()} for t, row in a.items()}).round(2).to_string())
    print("partial wpm:\n", pd.DataFrame({t: {v: x["r_partial_wpm"] for v, x in row.items()} for t, row in a.items()}).round(2).to_string())


if __name__ == "__main__":
    main()
