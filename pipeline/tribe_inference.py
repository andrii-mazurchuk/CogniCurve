# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub>=0.23", "numpy", "pandas", "pyarrow", "nilearn"]
# ///
"""
tribe_inference.py — TRIBE v2 brain-activation inference for lectures that have none yet.
Port of archive/course-2026/pipeline.ipynb (cells 10-17), headless, GPU (Kaggle T4 / Colab).

Same settings as the original run, so new lectures are comparable:
  - AUDIO ONLY: ffmpeg -> 16 kHz mono WAV -> TribeModel.get_events_dataframe(audio_path=...),
    with get_audio_and_text_events patched to audio_only=True (no ASR, no Llama text).
    The original pipeline skipped the video encoder (~29 min/lecture); so does this.
  - rows from second 3 (TRIBE warm-up trimmed), second_normalized = t / (duration - 1)
  - ROI means from roi_vertices.npz (identical to the notebook's ROI_VERTICES)

Per lecture it writes, incrementally (crash-safe across the 12 h Kaggle limit):
  results/dataset_extra.csv            cognitive_load_dataset_full schema (ROI rows)
  results/brain_features_extra.parquet 148 Destrieux parcels + ROIs, like extract_features.py
  results/tribe_log.csv                lecture, seconds of video, seconds of compute
and uploads activations_raw/<id>.npy to HF_OUTPUT_REPO when the token can write.

Environment: HF_TOKEN (read access to the private PUM-clips; on Kaggle a secret named HF_TOKEN)
Usage:
    python pipeline/tribe_inference.py --limit 2          # timing run
    python pipeline/tribe_inference.py                    # everything still missing
"""
import argparse
import gc
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

LIMIT_DEFAULT = None  # kaggle runs take no arguments; scripts/kaggle_push.sh may override
ON_KAGGLE = Path("/kaggle/input").exists()
ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()  # notebooks have no __file__
SRC_REPO = os.environ.get("HF_SOURCE_REPO", "AndriiMazurchuk/PUM-clips")
OUT_REPO = os.environ.get("HF_OUTPUT_REPO", "AndriiMazurchuk/TribeV2-Lectures")
OUT = Path("/kaggle/working/results") if ON_KAGGLE else ROOT / "data" / "tribe_out"
COURSE_PRIORITY = ["MIT 18.06", "MIT 6.046J", "MIT 8.01", "Yale ECON 252"]  # long lectures first


def install():
    try:
        import tribev2  # noqa: F401
    except ImportError:
        pip = [sys.executable, "-m", "pip", "install", "-q"]
        subprocess.run(pip + ["exca<0.5.26"], check=True)  # newer exca breaks neuralset (see notebook)
        subprocess.run(pip + ["tribev2 @ git+https://github.com/facebookresearch/tribev2.git", "nilearn"], check=True)
        subprocess.run(pip + ["numba>=0.61", "scipy>=1.13"], check=True)  # numpy-2 compatibility
        # tribev2 can pull a torchaudio built for another torch ("undefined symbol:
        # aoti_torch_abi_version"). Reinstall torchaudio for exactly the installed torch + CUDA.
        ver = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"],
                             capture_output=True, text=True, check=True).stdout.strip()
        base, _, cuda = ver.partition("+")
        index = f"https://download.pytorch.org/whl/{cuda or 'cpu'}"
        print(f"torch {ver} -> torchaudio=={base} from {index}", flush=True)
        subprocess.run(pip + ["--force-reinstall", "--no-deps", f"torchaudio=={base}", "--index-url", index], check=True)


def hf_token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    if ON_KAGGLE:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    return None  # falls back to the local huggingface login


def roi_file():
    if ON_KAGGLE:
        return next(Path("/kaggle/input").rglob("roi_vertices.npz"))
    return ROOT / "data" / "source" / "roi_vertices.npz"


def parcel_matrix(np):
    # Prefer the bundled copy (cognicurve-data source/destrieux_fsaverage5.npz): nilearn downloads
    # the atlas from nitrc.org, which refused connections from Kaggle on 2026-12-09.
    bundled = next(Path("/kaggle/input").rglob("destrieux_fsaverage5.npz"), None) if ON_KAGGLE else None
    if bundled:
        atlas = dict(np.load(bundled, allow_pickle=False))
    else:
        from nilearn.datasets import fetch_atlas_surf_destrieux
        atlas = fetch_atlas_surf_destrieux()
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in atlas["labels"]]
    cols, labels = [], []
    for hemi, lab in [("L", atlas["map_left"]), ("R", atlas["map_right"])]:
        offset = 0 if hemi == "L" else len(atlas["map_left"])
        for i, name in enumerate(names):
            idx = np.flatnonzero(lab == i)
            if name in ("Unknown", "Medial_wall") or len(idx) == 0:
                continue
            col = np.zeros(2 * len(lab), dtype=np.float32)
            col[idx + offset] = 1 / len(idx)
            cols.append(col)
            labels.append(f"p_{hemi}_{name}")
    return np.stack(cols, axis=1), labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=LIMIT_DEFAULT)
    args, _ = ap.parse_known_args()  # notebooks pass their own -f flag
    install()
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import numpy as np
    import pandas as pd
    import torch
    from huggingface_hub import HfApi, hf_hub_download
    import tribev2.demo_utils as demo
    from tribev2.demo_utils import TribeModel

    token = hf_token()
    api = HfApi(token=token)
    OUT.mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(hf_hub_download(SRC_REPO, "enriched_manifest.csv", repo_type="dataset", token=token))
    man = man.drop_duplicates("lecture_id")
    have = {Path(f).stem for f in api.list_repo_files(OUT_REPO, repo_type="dataset") if f.startswith("activations_raw/")}
    log = OUT / "tribe_log.csv"
    done = set(pd.read_csv(log).query("error.isna() or error == ''", engine="python").lecture_id) if log.exists() else set()  # retry failures
    todo = man[~man.lecture_id.isin(have | done)].copy()
    todo["prio"] = todo.source_name.map(lambda s: next((i for i, c in enumerate(COURSE_PRIORITY) if str(s).startswith(c)), 9))
    todo = todo.sort_values(["prio", "lecture_id"]).head(args.limit or len(todo))
    print(f"{len(todo)} lectures to run (of {len(man)}; {len(have)} already have activations)", flush=True)

    # audio-only patch, exactly as in the notebook
    orig = demo.get_audio_and_text_events
    demo.get_audio_and_text_events = lambda events, audio_only=False: orig(events, audio_only=True)
    t0 = time.time()
    # TRIBE caches ~650 MB of Wav2Vec-BERT embeddings per lecture in its cache folder. A shared
    # folder filled Kaggle's 20 GB output disk (run v14); deleting inside it broke the extractor,
    # which creates its subfolders once at load (run v17). So each lecture gets a fresh model with
    # its own cache folder, deleted afterwards (~9 s load per lecture).
    load = lambda c: TribeModel.from_pretrained("facebook/tribev2", cache_folder=c)
    warm = load(Path("/tmp/tribe_cache/warmup"))  # check the model loads before the loop
    print(f"model loaded in {time.time() - t0:.0f}s, cuda={torch.cuda.is_available()}", flush=True)
    del warm
    shutil.rmtree("/tmp/tribe_cache", ignore_errors=True)

    rois = dict(np.load(roi_file()))
    A, parcel_names = parcel_matrix(np)
    can_upload = True
    fails_in_a_row = 0

    for i, lec in enumerate(todo.itertuples()):
        if fails_in_a_row >= 3:
            print("3 failures in a row: stopping (systemic error, see above)", flush=True)
            break
        lid = lec.lecture_id
        try:
            mp4 = hf_hub_download(SRC_REPO, lec.filename, repo_type="dataset", token=token, local_dir="/tmp/clips")
            if os.path.getsize(mp4) < 1_000_000:
                raise RuntimeError("corrupt clip (< 1 MB)")
            wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
            subprocess.run(["ffmpeg", "-y", "-i", mp4, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", wav],
                           check=True, capture_output=True)
            os.remove(mp4)
            t1 = time.time()
            cache = Path(f"/tmp/tribe_cache/{lid}")
            model = load(cache)
            with torch.no_grad():
                ev = model.get_events_dataframe(audio_path=Path(wav))
                preds, _ = model.predict(events=ev)
            os.remove(wav)
            preds = preds.cpu().numpy() if hasattr(preds, "cpu") else np.asarray(preds)
            preds = preds.astype(np.float32)
            secs = time.time() - t1
            del model
            torch.cuda.empty_cache(); gc.collect()
            shutil.rmtree(cache, ignore_errors=True)
        except Exception as e:  # keep going; log the failure
            print(f"[{i + 1}/{len(todo)}] {lid} FAILED: {e}", flush=True)
            model = None  # free the failed lecture's model before the next one loads
            torch.cuda.empty_cache(); gc.collect()
            shutil.rmtree(f"/tmp/tribe_cache/{lid}", ignore_errors=True)
            pd.DataFrame([{"lecture_id": lid, "video_s": None, "compute_s": None, "error": str(e)[:200]}]).to_csv(
                OUT / "tribe_log.csv", mode="a", header=not (OUT / "tribe_log.csv").exists(), index=False)
            fails_in_a_row += 1
            continue
        fails_in_a_row = 0

        T, dur = preds.shape[0], float(lec.duration_s)
        t = np.arange(3, T)
        roi = {k: preds[3:, v].mean(1) for k, v in rois.items()}
        g = preds[3:].mean(1)
        rows = pd.DataFrame({
            "lecture_id": lid, "second": t, "lecture_minute": t // 60, "second_normalized": t / max(dur - 1, 1),
            "difficulty": lec.difficulty, "band": lec.band, "topic": lec.topic, "duration_s": dur,
            "nlp_float_label": np.nan, "speech_rate_wpm": np.nan, "speech_density": np.nan, "mean_pause_s": np.nan,
            "ttr": np.nan, "rare_word_rate": np.nan,
            "mPFC_activation": roi["mPFC"], "dlPFC_activation": roi["dlPFC"], "broca_activation": roi["broca"],
            "stg_activation": roi["stg"], "dmn_activation": roi["dmn"], "insula_activation": roi["insula"],
            "global_activation": g})
        rows["broca_dmn_ratio"] = rows.broca_activation / (rows.dmn_activation + 1e-6)
        rows["lang_cog_ratio"] = (rows.broca_activation + rows.stg_activation) / (rows.mPFC_activation + rows.dlPFC_activation + 1e-6)
        rows["composite_load"] = (rows.mPFC_activation + rows.dlPFC_activation + rows.broca_activation
                                  + rows.stg_activation + rows.insula_activation - rows.dmn_activation) / 6
        rows.to_csv(OUT / "dataset_extra.csv", mode="a", header=not (OUT / "dataset_extra.csv").exists(), index=False)

        pf = pd.DataFrame(preds @ A, columns=parcel_names)
        for k, v in rois.items():
            pf[f"roi_{k}"] = preds[:, v].mean(1)
        pf["roi_global"] = preds.mean(1)
        pf.insert(0, "second", np.arange(T)); pf.insert(0, "lecture_id", lid)
        part = OUT / f"bf_{lid}.parquet"
        pf.astype({c: "float32" for c in pf.columns[2:]}).to_parquet(part, index=False)

        if can_upload:
            npy = f"/tmp/{lid}.npy"
            np.save(npy, preds)
            try:
                api.upload_file(path_or_fileobj=npy, path_in_repo=f"activations_raw/{lid}.npy",
                                repo_id=OUT_REPO, repo_type="dataset", commit_message=f"TRIBE v2 activations {lid}")
            except Exception as e:
                can_upload = False
                print("upload disabled (token cannot write?):", str(e)[:120], flush=True)
            os.remove(npy)

        pd.DataFrame([{"lecture_id": lid, "video_s": dur, "compute_s": round(secs, 1), "error": ""}]).to_csv(
            OUT / "tribe_log.csv", mode="a", header=not (OUT / "tribe_log.csv").exists(), index=False)
        print(f"[{i + 1}/{len(todo)}] {lid} {preds.shape} {dur / 60:.0f} min video in {secs:.0f}s "
              f"(elapsed {(time.time() - t0) / 3600:.2f} h)", flush=True)

    parts = sorted(OUT.glob("bf_*.parquet"))
    if parts:
        pd.concat(map(pd.read_parquet, parts)).to_parquet(OUT / "brain_features_extra.parquet", index=False)
        for p in parts:
            p.unlink()
    print("done", flush=True)


if __name__ == "__main__":
    main()
