"""
Build a Kaggle launcher notebook that runs one or more pipeline scripts: kaggle/<first>/<first>.ipynb.

Kaggle runs started from the web UI (the only ones that get a GPU promptly and receive the
HF_TOKEN secret) execute the kernel as a notebook. Running a script inside the notebook's own
process breaks (numpy is already loaded when pip replaces it), so the notebook writes each script
to disk and runs it as a fresh process, in order. HF_TOKEN is exported from Kaggle Secrets so the
child processes inherit it.

If compute_*_scores / compute_gpt2_perplexity scripts are included, ./output is seeded with the
existing score files (cognicurve-data source/) so those scripts only compute missing lectures.

Usage:
    python scripts/kaggle_notebook.py tribe_inference compute_nlp_scores compute_gpt2_perplexity
    uvx --with six kaggle kernels push -p kaggle/tribe_inference --no-run   # then Save & Run All in the UI
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
names = sys.argv[1:]
cell = lambda cid, src: {"cell_type": "code", "id": cid, "execution_count": None, "metadata": {}, "outputs": [],
                         "source": src if isinstance(src, list) else [src]}
cells = [{"cell_type": "markdown", "id": "about", "metadata": {},
          "source": [f"Launcher: runs {', '.join(f'`pipeline/{n}.py`' for n in names)} in order, each as a fresh process."]},
         cell("token", "import os\ntry:  # optional: only kernels with the HF_TOKEN secret attached need it\n"
                       "    from kaggle_secrets import UserSecretsClient\n"
                       "    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')  # inherited by !python\n"
                       "except Exception as e:\n    print('no HF_TOKEN secret:', type(e).__name__)")]
if any(n.startswith("compute_") for n in names):
    cells.append(cell("seed", "!mkdir -p /kaggle/working/output && for f in nlp_scores gpt2_scores; do "
                              "cp \"$(find /kaggle/input -path \"*source/$f.csv\" | head -1)\" /kaggle/working/output/; done; "
                              "pip install -q textstat python-dotenv"))
for n in names:
    src = (ROOT / "pipeline" / f"{n}.py").read_text(encoding="utf-8")
    cells.append(cell(f"write_{n}", [f"%%writefile /kaggle/working/{n}.py\n"] + src.splitlines(keepends=True)))
    cells.append(cell(f"run_{n}", f"!cd /kaggle/working && python -u {n}.py"))
nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}}
out = ROOT / "kaggle" / names[0] / f"{names[0]}.ipynb"
out.write_text(json.dumps(nb), encoding="utf-8")
meta_path = out.parent / "kernel-metadata.json"
meta = json.loads(meta_path.read_text())
meta.update(code_file=out.name, kernel_type="notebook")
meta_path.write_text(json.dumps(meta, indent=2))
print("wrote", out, "| cells:", [c["id"] for c in cells])
