# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy", "scikit-learn", "xgboost"]
# ///
"""
train.py — train and evaluate the cognitive-load regressors.

Datasets:
    faithful  Dataiku SESSION5 exports (data/golden/cognitive_load_windowed_*.csv),
              bit-identical model inputs to the report.
    clean     data/build/clean/{train,test}.csv from build_dataset.py --mode clean.

Models:
    ridge      RidgeCV
    rf         RandomForestRegressor (Dataiku RF settings were not exported; DSS-like defaults)
    gbt        sklearn GradientBoostingRegressor with the reported SESSION5 settings
               (137 trees, lr 0.405, depth 9) — CPU, single-threaded, slow
    xgb        same settings in XGBoost, on GPU when available

Rows with a missing target are dropped (Dataiku does the same; 92,473 of 98,698
test rows remain in the faithful set).

Output: results/metrics_<dataset>.json, results/pred_<dataset>_<model>.csv

Usage:
    uv run pipeline/train.py --datasets faithful --models ridge xgb
    uv run pipeline/train.py --datasets clean --sample 50000     # quick smoke test
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ["second_normalized", "nlp_windowed", "mPFC_z", "dlPFC_activation_z",
            "broca_activation_z", "stg_activation_z", "dmn_activation_z",
            "insula_activation_z", "global_activation_z"]
TARGET = "multimodal_label"
FILES = {
    "faithful": ("golden/cognitive_load_windowed_train.csv", "golden/cognitive_load_windowed_test.csv"),
    "clean": ("build/clean/train.csv", "build/clean/test.csv"),
}
ON_KAGGLE = Path("/kaggle/input").exists()
REPORTED = {"faithful": {"rf": 0.285, "gbt": 0.192, "ridge": 0.004}}


def gpu_available() -> bool:
    try:
        import subprocess
        return subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


def make_model(name: str):
    if name == "ridge":
        return RidgeCV(alphas=np.logspace(-3, 3, 13))
    if name == "rf":
        return RandomForestRegressor(n_estimators=100, max_depth=None, min_samples_leaf=5,
                                     max_features=1.0, n_jobs=-1, random_state=0)
    if name == "gbt":
        return GradientBoostingRegressor(n_estimators=137, learning_rate=0.405, max_depth=9,
                                         random_state=0)
    if name == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=137, learning_rate=0.405, max_depth=9, tree_method="hist",
                            device="cuda" if gpu_available() else "cpu", random_state=0)
    raise ValueError(name)


def load(data_dir: Path, rel: str, sample: int | None) -> pd.DataFrame:
    df = pd.read_csv(data_dir / rel).dropna(subset=[TARGET])
    df[FEATURES] = df[FEATURES].fillna(df[FEATURES].median())  # Dataiku default: impute
    return df.sample(n=min(sample, len(df)), random_state=0) if sample else df


def default_data_dir() -> Path:
    if ON_KAGGLE:  # mounted dataset: find the folder that holds golden/
        return next(Path("/kaggle/input").rglob("golden")).parent
    return ROOT / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", choices=list(FILES), default=list(FILES))
    ap.add_argument("--models", nargs="+", default=["ridge", "xgb", "rf", "gbt"])
    ap.add_argument("--data-dir", type=Path, default=default_data_dir())
    ap.add_argument("--out-dir", type=Path,
                    default=Path("/kaggle/working/results") if ON_KAGGLE else ROOT / "results")
    ap.add_argument("--sample", type=int, help="subsample rows (smoke test)")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets:
        run(dataset, args)


def run(dataset, args):
    tr_rel, te_rel = FILES[dataset]
    train, test = load(args.data_dir, tr_rel, args.sample), load(args.data_dir, te_rel, args.sample)
    print(f"{dataset}: train {len(train):,} rows, test {len(test):,} rows, gpu={gpu_available()}")

    metrics_path = args.out_dir / f"metrics_{dataset}.json"
    results = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for name in args.models:
        model, t0 = make_model(name), time.time()
        model.fit(train[FEATURES], train[TARGET])
        pred = model.predict(test[FEATURES])
        y = test[TARGET]
        r = {"r2": r2_score(y, pred), "mae": mean_absolute_error(y, pred),
             "rmse": mean_squared_error(y, pred) ** 0.5, "fit_seconds": round(time.time() - t0, 1),
             "train_rows": len(train), "test_rows": len(test), "sample": args.sample}
        if (rep := REPORTED.get(dataset, {}).get(name)) is not None:
            r["reported_r2"] = rep
        imp = getattr(model, "feature_importances_", None)
        if imp is not None:
            r["importance"] = dict(sorted(zip(FEATURES, map(float, imp / imp.sum())), key=lambda kv: -kv[1]))
        results[name] = r
        pd.DataFrame({TARGET: y.to_numpy(), "prediction": pred}).to_csv(
            args.out_dir / f"pred_{dataset}_{name}.csv", index=False)
        print(f"  {name:6s} R2={r['r2']:.4f} MAE={r['mae']:.4f} ({r['fit_seconds']}s)"
              + (f"  reported {rep}" if rep is not None else ""))
        metrics_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
