"""
kaggle_worker.py — run repo scripts on Kaggle with the HF_TOKEN secret.

Kaggle attaches secrets per kernel, so one kernel (cognicurve-tribe-inference) holds the
token and runs whatever TASK says. The repo's code is mounted as the private Kaggle dataset
`cognicurve-code` (scripts/kaggle_code_upload.sh); data as `cognicurve-data`.

TASK (set by scripts/kaggle_push.sh worker <task>):
    scores   readability + GPT-2 perplexity for lectures that have a transcript but no scores.
             Seeds ./output with the existing score files so only missing lectures are computed.
    tribe    pipeline/tribe_inference.py (all lectures still without activations)
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

TASK = "scores"
INP = Path("/kaggle/input")
code = next(INP.rglob("compute_gpt2_perplexity.py")).parent
work = Path("/kaggle/working")

from kaggle_secrets import UserSecretsClient  # noqa: E402
env = {**os.environ, "HF_TOKEN": UserSecretsClient().get_secret("HF_TOKEN")}


def run(script, *args):
    print(f"=== {script} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, str(code / script), *args], check=True, cwd=work, env=env)


if TASK == "scores":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "textstat", "python-dotenv"], check=True)
    (work / "output").mkdir(exist_ok=True)
    for f in ["nlp_scores.csv", "gpt2_scores.csv"]:
        shutil.copy(next(INP.rglob(f"source/{f}")), work / "output" / f)
    run("compute_nlp_scores.py")
    run("compute_gpt2_perplexity.py")
elif TASK == "tribe":
    run("tribe_inference.py")
print("worker done", flush=True)
