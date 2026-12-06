# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy", "scikit-learn", "pyarrow"]
# ///
"""
Export exactly which lectures and rows go where, for inspection.

splits/lectures.csv  (committed, one row per lecture)
    lecture_id, channel, band, difficulty, minutes, is_long
    clean_split        train | test | excluded            (splits/clean.csv)
    val_fold           0-4 for train lectures: the GroupKFold fold in which the lecture is
                       VALIDATION during config selection in pipeline/experiments.py
                       (train_on=all; with train_on=long only long lectures take part)
    cv_rep0..cv_rep2   0-4: fold in which the lecture is held out in pipeline/cv_eval.py
    faithful_train_copies, faithful_test_copies           (Dataiku SESSION5, splits/faithful.csv)

data/export/  (gitignored, the actual model rows)
    clean_train.parquet / clean_test.parquet   every second the clean models see:
        keys, band, duration, the 9 report features, the three targets
        (z-scores: expanding = Dataiku style; whole-lecture versions under *_whole)
    faithful_train.parquet / faithful_test.parquet   the Dataiku exports + recovered lecture_id

Usage:
    uv run scripts/export_splits.py
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
B = ROOT / "data" / "build"
OUT = ROOT / "data" / "export"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(ROOT / "data" / "source" / "enriched_manifest.csv").drop_duplicates("lecture_id")
    clean = pd.read_csv(ROOT / "splits" / "clean.csv").set_index("lecture_id")
    faith = pd.read_csv(ROOT / "splits" / "faithful.csv").set_index("lecture_id")

    tr = pd.read_csv(B / "clean" / "train.csv")
    te = pd.read_csv(B / "clean" / "test.csv")
    trw = pd.read_csv(B / "clean_whole" / "train.csv")
    tew = pd.read_csv(B / "clean_whole" / "test.csv")

    lec = pd.concat([tr, te]).groupby("lecture_id").agg(band=("band", "first"), duration_s=("duration_s", "first"),
                                                        seconds=("second", "size"))
    all_ids = clean.index
    lec = lec.reindex(all_ids)
    lec["band"] = lec["band"].fillna(clean["band"])
    lec = lec.join(man.set_index("lecture_id")[["source_name", "difficulty", "title"]])
    lec["minutes"] = (lec.duration_s / 60).round(1)
    lec["is_long"] = lec.minutes >= 30
    lec["clean_split"] = ["train" if clean.train_copies[i] else "test" if clean.test_copies[i] else "excluded" for i in lec.index]

    # validation folds used by experiments.py (same row order: dropna target, sort by lecture/second)
    t = tr.dropna(subset=["multimodal_label"]).sort_values(["lecture_id", "second"]).reset_index(drop=True)
    lec["val_fold"] = -1
    for k, (_, va) in enumerate(GroupKFold(5).split(t, groups=t.lecture_id)):
        lec.loc[t.lecture_id.iloc[va].unique(), "val_fold"] = k

    # repeated CV folds used by cv_eval.py (lecture order as in cv_eval: sorted ids)
    cvl = lec[lec.clean_split != "excluded"].sort_index()
    for rep in range(3):
        lec[f"cv_rep{rep}"] = -1
        for k, (_, ho) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(
                cvl.index, cvl.band, groups=cvl.index)):
            lec.loc[cvl.index[ho], f"cv_rep{rep}"] = k
    lec["faithful_train_copies"] = faith.train_copies.reindex(lec.index).fillna(0).astype(int)
    lec["faithful_test_copies"] = faith.test_copies.reindex(lec.index).fillna(0).astype(int)

    cols = ["source_name", "band", "difficulty", "minutes", "seconds", "is_long", "clean_split", "val_fold",
            "cv_rep0", "cv_rep1", "cv_rep2", "faithful_train_copies", "faithful_test_copies", "title"]
    lec[cols].rename(columns={"source_name": "channel"}).rename_axis("lecture_id").to_csv(ROOT / "splits" / "lectures.csv")

    # actual rows
    zc = [c for c in tr.columns if c.endswith("_z") or c == "multimodal_label"]
    for name, a, w in [("train", tr, trw), ("test", te, tew)]:
        a = a.merge(w[["lecture_id", "second"] + zc].rename(columns={c: c + "_whole" for c in zc}), on=["lecture_id", "second"])
        a.to_parquet(OUT / f"clean_{name}.parquet", index=False)
    ft, fs = pd.read_csv(B / "faithful" / "train.csv"), pd.read_csv(B / "faithful" / "test.csv")
    ft.to_parquet(OUT / "faithful_train.parquet", index=False)
    fs.to_parquet(OUT / "faithful_test.parquet", index=False)

    print(lec.groupby("clean_split").agg(lectures=("band", "size"), long=("is_long", "sum"), seconds=("seconds", "sum")))
    print("val folds (train lectures):", lec[lec.clean_split == "train"].val_fold.value_counts().sort_index().to_dict())
    print("wrote splits/lectures.csv and", OUT)


if __name__ == "__main__":
    main()
