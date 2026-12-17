# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "numpy", "pandas", "pyarrow", "scikit-learn", "xgboost"]
# ///
"""
vertex_model.py — phase 2, B2: does the full TRIBE output (20,484 vertices) predict the judge arc?

Target: G-Eval judge overall difficulty per lecture minute, z-scored within the lecture
(Checkpoint A decision). Inputs: 10-s vertex bins from vertex_bins.py (bins 6m..6m+5 = minute m),
each vertex z-scored within the lecture (whole lecture; offline arc analysis).

Network: dropout -> linear 20,484 -> K (the learned cortical projection) -> [+ words/min, position]
-> 2-layer bidirectional GRU over the lecture's bins -> one value per bin -> mean per minute.
Early stopping on 15% of the training lectures (MSE), up to EPOCHS epochs.

Protocol and folds are identical to target_validity.py (lectures >= 10 min, StratifiedGroupKFold
5 x 3 by band), so numbers compare directly with A4 (parcel PCs + XGBoost: 0.427 all / 0.368 long;
words only 0.389 / 0.316). Baselines time and words (XGBoost) are recomputed on the same folds.

--set final     (default; Checkpoint B option A) CV of time, words, xgb:vtx200 and gru:vtx200 (the
                network above on 200 vertex PCs instead of raw vertices). Pre-registered rule: the
                vtx200 candidate with the higher CV long-lecture median is retrained on the clean
                train split and scored ONCE on the frozen clean test split (test_lectures.csv), with
                time and words baselines. Saves models/final_v2/{pca.npz, model.json|gru.pt,
                config.json}, results/final_v2_metrics.json, results/final_v2_test_arcs.json.
--set vertex    the networks above (first B2 run: none beat words/min)
--set controls  separates "vertices don't help" from "this network doesn't work":
                xgb:parcel20       XGBoost on 20 PCs of Destrieux parcel means (anchor, ~A4)
                xgb:vtx200(+words) XGBoost on 200 PCs of all vertices
                gru:parcel20(+words) the same network on the 20 parcel PCs
                All PCAs are fitted per fold on training lectures only. Parcel labels per vertex
                come from data/kaggle_minutes/parcel_labels.npy (extract_features.parcel_matrix).

Output: results/{vertex_model,vertex_controls}.json + _per_lecture.csv
Usage:
    python pipeline/vertex_model.py --quick     # 1 repeat x 2 folds, 40 lectures
    python pipeline/vertex_model.py             # full controls run (Kaggle GPU)
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
ON_KAGGLE = Path("/kaggle/input").exists()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
TARGET, MIN_LEN, LONG_MIN, SMOOTH_MIN, PER_MIN = "judge", 10, 30, 5, 6
EPOCHS, BATCH, VAL_SHARE = 60, 16, 0.15
CONFIGS = {"vtx128": dict(k=128, words=False), "vtx128+words": dict(k=128, words=True),
           "vtx32+words": dict(k=32, words=True)}
N_VTX_PC, FINAL_GRU = 200, dict(k=128, words=False)
XGB = dict(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
           min_child_weight=20, tree_method="hist", random_state=0)


def find(name):
    if ON_KAGGLE:
        return next(Path("/kaggle/input").rglob(name))
    return {"minutes.parquet": ROOT / "data" / "build" / "minutes.parquet",
            "index.csv": ROOT / "data" / "build" / "vertex_bins" / "index.csv",
            "parcel_labels.npy": ROOT / "data" / "kaggle_minutes" / "parcel_labels.npy",
            "test_lectures.csv": ROOT / "data" / "kaggle_minutes" / "test_lectures.csv"}[name]


def wz(d, c):
    g = d.groupby("lecture_id")[c]
    return (d[c] - g.transform("mean")) / g.transform("std")


def load(quick):
    m = pd.read_parquet(find("minutes.parquet"))
    lec = m.groupby("lecture_id").agg(band=("band", "first"), n=("minute", "size"))
    lec = lec[lec.n >= MIN_LEN]  # same filter and order as target_validity.predictability
    m = m[m.lecture_id.isin(lec.index)].reset_index(drop=True)
    m["wpm"] = wz(m, "wpm")
    d = m.dropna(subset=[TARGET]).reset_index(drop=True)
    d[TARGET] = wz(d, TARGET)
    bins_dir = find("index.csv").parent
    have = {p.stem for p in bins_dir.glob("*.npy")}
    lid = lec.index.intersection(d.lecture_id.unique())
    lid = lid[lid.isin(have)]
    if quick:
        lid = pd.Index(pd.Series(lid).sample(40, random_state=0).sort_values())
    d = d[d.lecture_id.isin(lid)].reset_index(drop=True)
    X = {}
    for l in lid:  # whole-lecture z per vertex, kept on the GPU as float16 (~2 GB for all)
        x = torch.from_numpy(np.load(bins_dir / f"{l}.npy")).to(DEV, torch.float32)
        X[l] = ((x - x.mean(0)) / x.std(0).clamp_min(1e-6)).half()
    print(f"{len(lid)} lectures, {len(d):,} minutes, {sum(len(v) for v in X.values()):,} bins on {DEV}", flush=True)
    return d, lec.loc[lid], X


class Net(nn.Module):
    def __init__(self, k, words, d_in=20484):
        super().__init__()
        self.drop, self.proj = nn.Dropout(0.2), nn.Linear(d_in, k)
        self.gru = nn.GRU(k + 1 + words, 64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.out = nn.Linear(128, 1)

    def forward(self, x, extra):
        h = torch.cat([torch.relu(self.proj(self.drop(x))), extra], -1)
        return self.out(self.gru(h)[0]).squeeze(-1)


def lecture_tensors(d, X, words):
    """Per lecture: bins, extra per-bin inputs, minute index per bin, target per minute."""
    out = {}
    for l, g in d.groupby("lecture_id", sort=False):
        x = X[l]
        mins = torch.arange(len(x), device=DEV) // PER_MIN
        row = pd.Series(np.arange(len(g)), index=g.minute.to_numpy())
        keep = torch.tensor(np.isin(mins.cpu().numpy(), g.minute.to_numpy()), device=DEV)
        x, mins = x[keep], mins[keep]
        idx = torch.tensor(row.loc[mins.cpu().numpy()].to_numpy(), device=DEV)  # bin -> row of g
        feats = [torch.tensor(g.pos.to_numpy(), device=DEV, dtype=torch.float32)[idx]]
        if words:
            feats.append(torch.tensor(g.wpm.to_numpy(), device=DEV, dtype=torch.float32)[idx])
        y = torch.tensor(g[TARGET].to_numpy(), device=DEV, dtype=torch.float32)
        out[l] = (x, torch.stack(feats, -1), idx, y, g.index.to_numpy())
    return out


def predict_minutes(net, t):
    x, e, idx, y, _ = t
    b = net(x[None].float(), e[None])[0]
    s = torch.zeros(len(y), device=DEV).index_add_(0, idx, b)
    return s / torch.zeros(len(y), device=DEV).index_add_(0, idx, torch.ones_like(b))


def fit_net(tr, cfg, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ids = rng.permutation(list(tr))
    n_val = max(2, int(len(ids) * VAL_SHARE))
    val, fit = ids[:n_val], ids[n_val:]
    net = Net(cfg["k"], cfg["words"], next(iter(tr.values()))[0].shape[1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    best, best_state, bad = np.inf, None, 0
    for ep in range(EPOCHS):
        net.train()
        for c in np.array_split(rng.permutation(fit), max(1, len(fit) // BATCH)):
            loss = sum(((predict_minutes(net, tr[l]) - tr[l][3]) ** 2).mean() for l in c) / len(c)
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = float(np.mean([((predict_minutes(net, tr[l]) - tr[l][3]) ** 2).mean().item() for l in val]))
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        elif (bad := bad + 1) >= 8:
            break
    net.load_state_dict(best_state)
    net.eval()
    return net, ep + 1


def arc_r(lids, y, p):
    r = {}
    for l, g in pd.DataFrame({"l": lids, "y": y, "p": p}).groupby("l", sort=False):
        a = g.y.rolling(SMOOTH_MIN, center=True, min_periods=1).mean()
        b = g.p.rolling(SMOOTH_MIN, center=True, min_periods=1).mean()
        r[l] = a.corr(b) if a.std() > 0 and b.std() > 0 else np.nan
    return r


def parcel_means(X):
    """Destrieux parcel means of the (vertex-z) bins, then z per parcel within the lecture."""
    lab = torch.tensor(np.load(find("parcel_labels.npy")).astype(np.int64), device=DEV)
    keep, n_p = lab >= 0, int(lab.max()) + 1
    cnt = torch.zeros(n_p, device=DEV).index_add_(0, lab[keep], torch.ones(int(keep.sum()), device=DEV))
    P = {}
    for l, x in X.items():
        p = torch.zeros(len(x), n_p, device=DEV).index_add_(1, lab[keep], x[:, keep].float()) / cnt
        P[l] = (p - p.mean(0)) / p.std(0).clamp_min(1e-6)
    return P


def fold_pca(X, train_ids, q, seed):
    """PCA fitted on (about half of) the training lectures' bins only."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.cat([X[l][torch.rand(len(X[l]), generator=g) < .5].float() for l in train_ids])
    mu = A.mean(0)
    _, _, V = torch.pca_lowrank(A - mu, q=q, center=False, niter=4)
    del A
    return {l: (x.float() - mu) @ V for l, x in X.items()}, mu, V


def minute_frame(Z, prefix):
    rows = []
    for l, z in Z.items():
        f = pd.DataFrame(z.cpu().numpy(), columns=[f"{prefix}{i}" for i in range(z.shape[1])])
        f["minute"] = np.arange(len(f)) // PER_MIN
        rows.append(f.groupby("minute").mean().reset_index().assign(lecture_id=l))
    return pd.concat(rows)


def freeze_and_test(d, lec, X, cv, out_dir):
    """Pre-registered: the candidate with the higher CV long-lecture median wins; it is retrained on
    the clean train split and scored ONCE on the frozen clean test split."""
    pick = max(["xgb:vtx200", "gru:vtx200"], key=lambda m: cv[m]["long_median_r"])
    test_ids = set(pd.read_csv(find("test_lectures.csv")).lecture_id)
    lid = lec.index.to_numpy()
    tr_ids, te_ids = lid[~np.isin(lid, list(test_ids))], lid[np.isin(lid, list(test_ids))]
    Z, mu, V = fold_pca(X, tr_ids, N_VTX_PC, 0)
    vc = [f"v{i}" for i in range(N_VTX_PC)]
    df = d.merge(minute_frame(Z, "v"), on=["lecture_id", "minute"], how="left")
    trm, te = df.lecture_id.isin(tr_ids), df[df.lecture_id.isin(te_ids)]
    preds = {n: XGBRegressor(**XGB).fit(df.loc[trm, fs], df.loc[trm, TARGET]).predict(te[fs])
             for n, fs in [("time", ["pos"]), ("words", ["pos", "wpm"])]}
    model_dir = (Path("/kaggle/working") if ON_KAGGLE else ROOT) / "models" / "final_v2"
    model_dir.mkdir(parents=True, exist_ok=True)
    if pick == "xgb:vtx200":
        m = XGBRegressor(**XGB).fit(df.loc[trm, vc], df.loc[trm, TARGET])
        preds[pick] = m.predict(te[vc])
        m.save_model(model_dir / "model.json")
    else:
        t = lecture_tensors(d, Z, False)
        net, _ = fit_net({l: t[l] for l in tr_ids}, FINAL_GRU, seed=0)
        with torch.no_grad():
            p = {l: predict_minutes(net, t[l]).cpu().numpy() for l in te_ids}
        preds[pick] = np.concatenate([p[l] for l in te.lecture_id.unique()])  # te is sorted like t
        torch.save(net.state_dict(), model_dir / "gru.pt")
    np.savez_compressed(model_dir / "pca.npz", mu=mu.cpu().numpy(), V=V.cpu().numpy())
    (model_dir / "config.json").write_text(json.dumps({
        "model": pick, "target": "G-Eval judge overall difficulty per minute, z within lecture",
        "bin_s": 10, "trim_s": 3, "bins_per_minute": PER_MIN, "vertex_z": "whole lecture", "n_pc": N_VTX_PC,
        "gru": FINAL_GRU if pick.startswith("gru") else None, "xgb": XGB if pick.startswith("xgb") else None,
        "smooth_min": SMOOTH_MIN, "trained_on": sorted(map(str, tr_ids))}, indent=1))

    long_ids = set(lec.index[lec.n >= LONG_MIN])
    r = pd.DataFrame({n: arc_r(te.lecture_id, te[TARGET], p) for n, p in preds.items()})
    out = {"pick": pick, "rule": "higher CV long-lecture median arc r of xgb:vtx200 vs gru:vtx200",
           "cv_long": {m: cv[m]["long_median_r"] for m in ("xgb:vtx200", "gru:vtx200")}}
    for part, ids in [("all", r.index), ("long", [i for i in r.index if i in long_ids])]:
        q = r.loc[ids]
        out[part] = {"lectures": len(q), **{f"median_r_{n}": round(q[n].median(), 3) for n in q},
                     "beats_time": round((q[pick] > q.time).mean(), 3), "beats_words": round((q[pick] > q.words).mean(), 3)}
    (out_dir / "final_v2_metrics.json").write_text(json.dumps(out, indent=2))
    arcs = []
    for l, g in te.assign(**{f"p_{n}": p for n, p in preds.items()}).groupby("lecture_id", sort=False):
        sm = lambda s: s.rolling(SMOOTH_MIN, center=True, min_periods=1).mean().round(4).tolist()
        arcs.append({"lecture_id": l, "band": g.band.iloc[0], "minutes": g.minute.tolist(), "actual": sm(g[TARGET]),
                     "predicted": sm(g[f"p_{pick}"]), "words_only": sm(g.p_words), "time_only": sm(g.p_time),
                     "r": round(r.loc[l, pick], 3), "r_words": round(r.loc[l, "words"], 3)})
    (out_dir / "final_v2_test_arcs.json").write_text(json.dumps(arcs))
    print("FINAL", json.dumps(out, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--set", choices=["final", "controls", "vertex"], default="final")
    args = ap.parse_args()
    out_dir = Path("/kaggle/working/results") if ON_KAGGLE else ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    reps, folds = (1, 2) if args.quick else (3, 5)
    d, lec, X = load(args.quick)
    controls, final = args.set == "controls", args.set == "final"
    if controls:
        P = parcel_means(X)
        nets = {"gru:parcel20": dict(k=128, words=False), "gru:parcel20+words": dict(k=128, words=True)}
        models = ["time", "words", "xgb:parcel20", "xgb:vtx200", "xgb:vtx200+words"] + list(nets)
    elif final:
        nets = {"gru:vtx200": FINAL_GRU}
        models = ["time", "words", "xgb:vtx200", "gru:vtx200"]
    else:
        T = {w: lecture_tensors(d, X, w) for w in (False, True)}
        nets, models = CONFIGS, ["time", "words"] + list(CONFIGS)
    r_by, epochs, t0 = {m: {} for m in models}, [], time.time()
    lid = lec.index.to_numpy()
    for rep in range(reps):
        for k, (tr_l, te_l) in enumerate(StratifiedGroupKFold(folds, shuffle=True, random_state=rep).split(
                lid, lec.band, groups=lid)):
            trm, tem = d.lecture_id.isin(lid[tr_l]), d.lecture_id.isin(lid[te_l])
            xgb_sets = [("time", ["pos"]), ("words", ["pos", "wpm"])]
            df = d
            if final:
                ZV = fold_pca(X, lid[tr_l], N_VTX_PC, rep * 10 + k)[0]
                df = d.merge(minute_frame(ZV, "v"), on=["lecture_id", "minute"], how="left")
                xgb_sets.append(("xgb:vtx200", [f"v{i}" for i in range(N_VTX_PC)]))
                T = {False: lecture_tensors(d, ZV, False)}
            elif controls:
                ZP, ZV = fold_pca(P, lid[tr_l], 20, rep * 10 + k)[0], fold_pca(X, lid[tr_l], 200, rep * 10 + k)[0]
                df = d.merge(minute_frame(ZP, "p"), on=["lecture_id", "minute"], how="left")                       .merge(minute_frame(ZV, "v"), on=["lecture_id", "minute"], how="left")
                pc, vc = [f"p{i}" for i in range(20)], [f"v{i}" for i in range(200)]
                xgb_sets += [("xgb:parcel20", pc), ("xgb:vtx200", vc), ("xgb:vtx200+words", vc + ["wpm"])]
                T = {w: lecture_tensors(d, ZP, w) for w in (False, True)}
                del ZV
            te = df[tem]
            for name, fs in xgb_sets:
                p = XGBRegressor(**XGB).fit(df.loc[trm, fs], df.loc[trm, TARGET]).predict(te[fs])
                for l, v in arc_r(te.lecture_id, te[TARGET], p).items():
                    r_by[name].setdefault(l, []).append(v)
            for name, cfg in nets.items():
                t = T[cfg["words"]]
                net, ep = fit_net({l: t[l] for l in lid[tr_l]}, cfg, seed=rep)
                epochs.append(ep)
                with torch.no_grad():
                    for l in lid[te_l]:
                        p = predict_minutes(net, t[l]).cpu().numpy()
                        r_by[name].setdefault(l, []).append(arc_r([l] * len(p), t[l][3].cpu().numpy(), p)[l])
            print(f"rep {rep} fold {k} done ({time.time() - t0:.0f}s)", flush=True)

    long_ids = set(lec.index[lec.n >= LONG_MIN])
    res, rows = {}, []
    for m, rs in r_by.items():
        r = pd.Series({l: np.nanmean(v) for l, v in rs.items()})
        res[m] = {"median_r": round(r.median(), 3), "long_median_r": round(r[r.index.isin(long_ids)].median(), 3),
                  "n": len(r), "n_long": int(r.index.isin(long_ids).sum())}
        rows += [{"model": m, "lecture_id": l, "is_long": l in long_ids, "r_mean": v} for l, v in r.items()]
    pr = pd.DataFrame(rows).pivot(index="lecture_id", columns="model", values="r_mean")
    for m in models[2:]:
        res[m]["beats_words"] = round((pr[m] > pr["words"]).mean(), 3)
        res[m]["beats_time"] = round((pr[m] > pr["time"]).mean(), 3)
    name = {"final": "vertex_final_cv", "controls": "vertex_controls", "vertex": "vertex_model"}[args.set]
    summary = {"setup": {"target": TARGET, "set": args.set, "repeats": reps, "folds": folds, "lectures": len(lec),
                         "nets": nets, "epochs_used_mean": round(float(np.mean(epochs)), 1),
                         "reference_A4": {"brain_parcel_pcs_xgb": [0.427, 0.368], "words": [0.389, 0.316]}},
               "results": res}
    (out_dir / f"{name}.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(rows).to_csv(out_dir / f"{name}_per_lecture.csv", index=False)
    print(json.dumps(res, indent=1))
    if final:
        freeze_and_test(d, lec, X, res, out_dir)


if __name__ == "__main__":
    main()
