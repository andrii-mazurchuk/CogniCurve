# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy", "scikit-learn", "xgboost", "torch", "pyarrow"]
# ///
"""
cv_eval.py — stable evaluation: repeated, band-stratified, lecture-grouped cross-validation
over ALL clean lectures (train + test of splits/clean.csv = 239 lectures), for XGBoost
configs and a bidirectional GRU sequence model, on identical folds.

Why: a single 47-lecture test set (16 long) swings by 0.1-0.2 between configs. Here every
lecture is held out once per repeat (5 folds x 3 repeats), and results are reported as
mean +- sd across repeats.

Metric (same as experiments.py): per held-out lecture, Pearson r between actual and
predicted arcs, both smoothed with a 5-minute centred moving average.
Aggregates per repeat: median r over all / long (>= 30 min) lectures, share with r > 0.5.
Per-lecture r (mean over repeats) is saved for paired comparisons with the time-only model.

Models
    xgb   features time | brain (7 ROI z) | orig (report's 9) | parcels_pca (20 PCs of 148
          Destrieux parcel z, PCA fitted on the training folds only)
    gru   2-layer bidirectional GRU on 10-second bins of [7 ROI z, 20 PCs, position]

Output: results/cv_summary.json, results/cv_per_lecture.csv
Usage:
    uv run pipeline/cv_eval.py            # full (Kaggle GPU)
    uv run pipeline/cv_eval.py --quick    # 2 folds x 1 repeat, few configs
"""
import argparse
import json
import subprocess
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
ON_KAGGLE = Path("/kaggle/input").exists()
ROI_Z = ["mPFC_z", "dlPFC_activation_z", "broca_activation_z", "stg_activation_z",
         "dmn_activation_z", "insula_activation_z", "global_activation_z"]
LABELS = ["gpt2_perplexity_z", "multimodal_label", "visual_complexity_z"]
SMOOTH, LONG_MIN, N_PC, BIN = 300, 30, 20, 10
PCS = [f"pc{i}" for i in range(N_PC)]
XGB_FEATURES = {"time": ["second_normalized"], "brain": ROI_Z,
                "orig": ["second_normalized", "nlp_windowed"] + ROI_Z, "parcels_pca": PCS}
GRU_FEATURES = ROI_Z + PCS + ["second_normalized"]


def find(name):
    if ON_KAGGLE:
        return next(Path("/kaggle/input").rglob(name))
    return {"build": ROOT / "data" / "build", "brain_features.parquet": ROOT / "data" / "build" / "brain_features.parquet"}[name]


def gpu():
    try:
        return subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


def smooth(s, w=SMOOTH):
    return pd.Series(s).rolling(w, center=True, min_periods=1).mean()


def load(z_folder, expanding):
    b = find("build")
    df = pd.concat([pd.read_csv(b / z_folder / "train.csv"), pd.read_csv(b / z_folder / "test.csv")])
    df = df.sort_values(["lecture_id", "second"]).reset_index(drop=True)
    df["nlp_windowed"] = df["nlp_windowed"].fillna(df["nlp_windowed"].median())
    files = list(Path("/kaggle/input").rglob("brain_features*.parquet")) if ON_KAGGLE else list((ROOT / "data" / "build").glob("brain_features*.parquet"))
    p = pd.concat(map(pd.read_parquet, files)).drop_duplicates(["lecture_id", "second"])  # + extra lectures
    cols = [c for c in p if c.startswith("p_")]
    df = df.merge(p[["lecture_id", "second"] + cols], on=["lecture_id", "second"], how="left")
    g = df.groupby("lecture_id", sort=False)[cols]
    if expanding:
        mu = g.expanding().mean().reset_index(level=0, drop=True).sort_index()
        sd = g.expanding().std().reset_index(level=0, drop=True).sort_index()
    else:
        mu, sd = g.transform("mean"), g.transform("std")
    df[cols] = ((df[cols] - mu) / sd.where(sd > 1e-6, 1.0)).fillna(0).astype("float32")
    df["is_long"] = df.duration_s >= LONG_MIN * 60
    return df, cols


def arc_r(df, pred, label):
    out = {}
    d = df[["lecture_id", label]].assign(pred=pred)
    for lid, g in d.groupby("lecture_id", sort=False):
        a, p = smooth(g[label].to_numpy()), smooth(g.pred.to_numpy())
        out[lid] = a.corr(p) if a.std() > 0 and p.std() > 0 else np.nan
    return out


def fit_xgb(tr, te, feats, label):
    from xgboost import XGBRegressor
    m = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8,
                     colsample_bytree=0.8, min_child_weight=50, tree_method="hist",
                     device="cuda" if gpu() else "cpu", random_state=0)
    m.fit(tr[feats], tr[label])
    return m.predict(te[feats])


def to_bins(df, feats, label):
    seqs = []
    for lid, g in df.groupby("lecture_id", sort=False):
        b = (g.second.to_numpy() - g.second.min()) // BIN
        x = g[feats].groupby(b).mean().to_numpy(np.float32)
        y = g[label].groupby(b).mean().to_numpy(np.float32)
        seqs.append((lid, b, x, np.nan_to_num(y)))
    return seqs


def fit_gru(tr, te, label, epochs=40, seed=0):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr_s, te_s = to_bins(tr, GRU_FEATURES, label), to_bins(te, GRU_FEATURES, label)

    class Net(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.gru = nn.GRU(d, 64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
            self.out = nn.Linear(128, 1)

        def forward(self, x):
            return self.out(self.gru(x)[0]).squeeze(-1)

    def batch(seqs):
        L = max(len(s[2]) for s in seqs)
        X = np.zeros((len(seqs), L, len(GRU_FEATURES)), np.float32)
        Y = np.zeros((len(seqs), L), np.float32)
        M = np.zeros((len(seqs), L), np.float32)
        for i, (_, _, x, y) in enumerate(seqs):
            X[i, :len(x)], Y[i, :len(y)], M[i, :len(y)] = x, y, 1
        return [torch.tensor(a, device=dev) for a in (X, Y, M)]

    net = Net(len(GRU_FEATURES)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    order = sorted(range(len(tr_s)), key=lambda i: len(tr_s[i][2]))  # similar lengths per batch
    chunks = [order[i:i + 16] for i in range(0, len(order), 16)]
    for _ in range(epochs):
        net.train()
        for c in rng.permutation(len(chunks)):
            X, Y, M = batch([tr_s[i] for i in chunks[c]])
            loss = (((net(X) - Y) ** 2) * M).sum() / M.sum()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    preds = {}
    with torch.no_grad():
        for lid, b, x, _ in te_s:
            p = net(torch.tensor(x[None], device=dev))[0].cpu().numpy()
            preds[lid] = p
    # expand bin predictions back to seconds, in te's row order
    out = np.empty(len(te), np.float32)
    for lid, g in te.groupby("lecture_id", sort=False):
        b = (g.second.to_numpy() - g.second.min()) // BIN
        out[te.index.get_indexer(g.index)] = preds[lid][b]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out_dir = Path("/kaggle/working/results") if ON_KAGGLE else ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_rep, n_fold = (1, 2) if args.quick else (3, 5)
    labels = LABELS[:1] if args.quick else LABELS
    print("gpu:", gpu(), "| repeats", n_rep, "folds", n_fold)

    per_lec, summary = [], {"setup": {"repeats": n_rep, "folds": n_fold, "smooth_s": SMOOTH,
                                      "long_min": LONG_MIN, "gru_bin_s": BIN}, "configs": []}
    for z, folder in [("expanding", "clean"), ("whole", "clean_whole")]:
        df, pcols = load(folder, z == "expanding")
        if args.quick:
            df = df[df.lecture_id.isin(df.lecture_id.drop_duplicates().sample(40, random_state=0))].reset_index(drop=True)
        lec = df.groupby("lecture_id").agg(band=("band", "first"), is_long=("is_long", "first"))
        summary["setup"]["lectures"] = len(lec)
        summary["setup"]["rows"] = len(df)
        for label in labels:
            d = df.dropna(subset=[label]).reset_index(drop=True)
            models = [("xgb", f) for f in XGB_FEATURES] + [("gru", "seq")]
            if args.quick:
                models = [("xgb", "time"), ("xgb", "brain"), ("gru", "seq")]
            r_by = {m: {} for m in models}  # model -> lecture -> [r per repeat]
            t0 = time.time()
            for rep in range(n_rep):
                folds = StratifiedGroupKFold(n_fold, shuffle=True, random_state=rep)
                lid_arr = lec.index.to_numpy()
                for k, (tr_l, te_l) in enumerate(folds.split(lid_arr, lec.band, groups=lid_arr)):
                    trm, tem = d.lecture_id.isin(lid_arr[tr_l]), d.lecture_id.isin(lid_arr[te_l])
                    tr, te = d[trm].copy(), d[tem].copy()
                    pca = PCA(N_PC, random_state=0).fit(tr[pcols].sample(min(len(tr), 100_000), random_state=0))
                    tr[PCS], te[PCS] = pca.transform(tr[pcols]), pca.transform(te[pcols])
                    for m in models:
                        pred = fit_gru(tr, te, label, epochs=10 if args.quick else 40, seed=rep) if m[0] == "gru" \
                            else fit_xgb(tr, te, XGB_FEATURES[m[1]], label)
                        for lid, r in arc_r(te, pred, label).items():
                            r_by[m].setdefault(lid, []).append(r)
                    print(f"  {z} {label} rep {rep} fold {k} done ({time.time() - t0:.0f}s)", flush=True)
            for m, rs in r_by.items():
                rr = pd.DataFrame({lid: v for lid, v in rs.items()}).T  # lectures x repeats
                rec = {"z": z, "label": label, "model": m[0], "features": m[1]}
                for name, mask in [("all", slice(None)), ("long", lec.is_long.reindex(rr.index).to_numpy())]:
                    part = rr[mask]
                    med = part.median()
                    rec[name] = {"n": len(part), "median_r_mean": round(med.mean(), 3), "median_r_sd": round(med.std(ddof=0), 3),
                                 "share_r_gt_0.5": round((part > .5).mean().mean(), 3)}
                summary["configs"].append(rec)
                print(f"{z:9s} {label:20s} {m[0]}:{m[1]:12s} long {rec['long']['median_r_mean']:+.3f}±{rec['long']['median_r_sd']:.3f}"
                      f" all {rec['all']['median_r_mean']:+.3f}±{rec['all']['median_r_sd']:.3f}", flush=True)
                for lid, v in rs.items():
                    per_lec.append({"z": z, "label": label, "model": f"{m[0]}:{m[1]}", "lecture_id": lid,
                                    "band": lec.band[lid], "is_long": bool(lec.is_long[lid]), "r_mean": float(np.nanmean(v))})
            (out_dir / "cv_summary.json").write_text(json.dumps(summary, indent=2))
            pd.DataFrame(per_lec).to_csv(out_dir / "cv_per_lecture.csv", index=False)


if __name__ == "__main__":
    main()
