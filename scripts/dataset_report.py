# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy", "scikit-learn"]
# ///
"""
Facts about the data at every pipeline stage -> results/dataset_report.json
(source files, funnel, per-lecture table with split and CV-fold membership, label and
feature statistics). Feeds the pipeline/data review page.

Usage:
    uv run scripts/dataset_report.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
SRC, BUILD = ROOT / "data" / "source", ROOT / "data" / "build"
KEY = ["lecture_id", "second"]
ROI = ["mPFC_activation", "dlPFC_activation", "broca_activation", "stg_activation",
       "dmn_activation", "insula_activation", "global_activation"]


def r(x, n=3):
    return None if pd.isna(x) else round(float(x), n)


def main():
    rep = {}
    # 1. source files
    files = {}
    for f in ["cognitive_load_dataset_full", "nlp_scores", "visual_scores", "gpt2_scores", "enriched_manifest"]:
        d = pd.read_csv(SRC / f"{f}.csv")
        files[f] = {"rows": len(d), "cols": list(d.columns), "lectures": int(d.lecture_id.nunique()),
                    "duplicate_rows": int(d.duplicated().sum()),
                    "nulls": {c: int(v) for c, v in d.isna().sum().items() if v}}
    rep["source_files"] = files

    man = pd.read_csv(SRC / "enriched_manifest.csv").drop_duplicates("lecture_id")
    full = pd.read_csv(SRC / "cognitive_load_dataset_full.csv", usecols=["lecture_id"])
    if (SRC / "cognitive_load_dataset_extra.csv").exists():  # lectures added by tribe_inference.py
        full = pd.concat([full, pd.read_csv(SRC / "cognitive_load_dataset_extra.csv", usecols=["lecture_id"])])
    clean_split = pd.read_csv(ROOT / "splits" / "clean.csv")
    faith = pd.read_csv(ROOT / "splits" / "faithful.csv")
    anal = pd.read_csv(BUILD / "clean_whole" / "analytical.csv",
                       usecols=KEY + ["band", "duration_s", "gpt2_perplexity_z", "visual_complexity_z",
                                      "multimodal_label", "nlp_windowed", "entropy", "gpt2_perplexity"] + ROI)

    # 2. funnel
    in_tribe = set(full.lecture_id)
    assigned = set(clean_split.query("train_copies + test_copies > 0").lecture_id)
    rep["funnel"] = [
        {"stage": "Manifest rows (playlist downloads)", "lectures": int(pd.read_csv(SRC / 'enriched_manifest.csv').shape[0])},
        {"stage": "Unique lecture ids in manifest / on HF", "lectures": int(man.lecture_id.nunique())},
        {"stage": "Processed by TRIBE v2 (have activations)", "lectures": len(in_tribe)},
        {"stage": "Clean set (one id per YouTube video)", "lectures": len(assigned)},
        {"stage": "Clean train", "lectures": int((clean_split.train_copies > 0).sum())},
        {"stage": "Clean test", "lectures": int((clean_split.test_copies > 0).sum())},
    ]
    not_processed = man[~man.lecture_id.isin(in_tribe)]
    rep["not_processed_by_band"] = not_processed.band.value_counts().to_dict()

    # 3. per-lecture table
    rows = anal.groupby("lecture_id").agg(
        seconds=("second", "size"), duration_s=("duration_s", "first"), band=("band", "first"),
        label_null_share=("multimodal_label", lambda s: s.isna().mean()))
    rows = rows.join(man.set_index("lecture_id")[["source_name", "difficulty", "title"]], how="left")
    rows = rows.join(clean_split.set_index("lecture_id")[["train_copies", "test_copies"]])
    rows["clean_split"] = np.select([rows.train_copies > 0, rows.test_copies > 0], ["train", "test"], "excluded")
    f = faith.set_index("lecture_id").reindex(rows.index)  # lectures added later are not in the report split
    rows["faithful_split"] = [
        "not in report" if pd.isna(f.train_copies[i]) else
        "both" if f.train_copies[i] and f.test_copies[i] else
        (f"train x{int(f.train_copies[i])}" if f.train_copies[i] else ("test" if f.test_copies[i] else "unused"))
        for i in rows.index]
    # CV fold membership, repeat 0 (as in pipeline/cv_eval.py)
    cv = rows[rows.clean_split != "excluded"]
    fold = pd.Series(-1, index=rows.index)
    for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(
            cv.index, cv.band, groups=cv.index)):
        fold[cv.index[te]] = k
    rows["cv_fold_rep0"] = fold
    rows["minutes"] = (rows.duration_s / 60).round(1)
    rows["is_long"] = rows.minutes >= 30
    rep["lectures"] = [
        {"id": i, "source": s.source_name, "title": (s.title or "")[:80] if isinstance(s.title, str) else "",
         "band": s.band, "difficulty": None if pd.isna(s.difficulty) else int(s.difficulty),
         "minutes": s.minutes, "seconds": int(s.seconds), "long": bool(s.is_long),
         "label_null": r(s.label_null_share), "clean": s.clean_split, "faithful": s.faithful_split,
         "fold": int(s.cv_fold_rep0)}
        for i, s in rows.sort_index().iterrows()]

    # 4. split summaries
    def summ(mask):
        part = rows[mask]
        return {"lectures": len(part), "seconds": int(part.seconds.sum()), "long": int(part.is_long.sum()),
                "by_band": part.band.value_counts().to_dict(),
                "minutes_by_band": part.groupby("band").minutes.median().round(1).to_dict()}
    rep["splits"] = {"clean_train": summ(rows.clean_split == "train"), "clean_test": summ(rows.clean_split == "test"),
                     "excluded": summ(rows.clean_split == "excluded")}
    rep["cv_folds"] = {int(k): summ(rows.cv_fold_rep0 == k) for k in range(5)}

    # 5. label / feature statistics (clean, whole-lecture z)
    a = anal.merge(rows[["clean_split"]], left_on="lecture_id", right_index=True)
    a = a[a.clean_split != "excluded"]
    rep["label_stats"] = {c: {"nulls": int(a[c].isna().sum()), "mean": r(a[c].mean()), "sd": r(a[c].std()),
                              "p05": r(a[c].quantile(.05)), "p95": r(a[c].quantile(.95))}
                          for c in ["multimodal_label", "gpt2_perplexity_z", "visual_complexity_z"]}
    rep["label_component_corr"] = r(a[["gpt2_perplexity_z", "visual_complexity_z"]].corr().iloc[0, 1])
    rep["raw_by_band"] = {c: a.groupby("band")[c].mean().round(4).to_dict()
                          for c in ["gpt2_perplexity", "entropy", "nlp_windowed"] + ROI}
    rep["minutes_hist"] = {b: np.histogram(rows[(rows.band == b) & (rows.clean_split != "excluded")].minutes,
                                           bins=list(range(0, 100, 5)))[0].tolist() for b in ["LOW", "MEDIUM", "HIGH"]}
    out = ROOT / "results" / "dataset_report.json"
    out.write_text(json.dumps(rep, indent=1, default=str))
    print("wrote", out, "| lectures", len(rep["lectures"]), "| funnel", [x["lectures"] for x in rep["funnel"]])


if __name__ == "__main__":
    main()
