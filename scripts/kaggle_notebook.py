"""
Build the Kaggle launcher notebook for a pipeline script: kaggle/<name>/<name>.ipynb.

Kaggle runs started from the web UI (the only ones that get a GPU promptly and receive the
HF_TOKEN secret) execute the kernel as a notebook. Running the script inside the notebook's own
process breaks: the kernel has numpy loaded before pip replaces it. So the notebook only writes
the script to disk (cell 1) and runs it as a fresh process (cell 2).

Usage:
    python scripts/kaggle_notebook.py tribe_inference
    uvx --with six kaggle kernels push -p kaggle/tribe_inference --no-run   # then Save & Run All in the UI
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
name = sys.argv[1]
src = (ROOT / "pipeline" / f"{name}.py").read_text(encoding="utf-8")
target = f"/kaggle/working/{name}.py"
cells = [
    {"cell_type": "markdown", "id": "about", "metadata": {},
     "source": [f"Launcher for `pipeline/{name}.py`: cell 1 writes the script, cell 2 runs it as a fresh process."]},
    {"cell_type": "code", "id": "write", "execution_count": None, "metadata": {}, "outputs": [],
     "source": [f"%%writefile {target}\n"] + src.splitlines(keepends=True)},
    {"cell_type": "code", "id": "run", "execution_count": None, "metadata": {}, "outputs": [],
     "source": [f"!python -u {target}"]},
]
nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}}
out = ROOT / "kaggle" / name / f"{name}.ipynb"
out.write_text(json.dumps(nb), encoding="utf-8")
meta_path = out.parent / "kernel-metadata.json"
meta = json.loads(meta_path.read_text())
meta.update(code_file=out.name, kernel_type="notebook")
meta_path.write_text(json.dumps(meta, indent=2))
print("wrote", out)
