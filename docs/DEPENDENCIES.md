# Dependency & Environment Reference

Full specification of the environment required to run the TRIBE v2 cognitive load
prototype. Documents every compatibility constraint discovered during setup, what
breaks if violated, and the correct recovery path.

---

## Platform

| Property | Value |
|---|---|
| Runtime | Google Colab |
| Python | 3.12 |
| CUDA driver | 12.x (Colab T4 provides 12.4 or 12.8 depending on session) |
| GPU | Tesla T4 (15.6 GB VRAM) |
| OS | Linux (Colab container) |

---

## Correct Install Sequence

**Run once at the top of the notebook. Never re-run after a restart.**

```python
!pip install -q 'tribev2[plotting] @ git+https://github.com/facebookresearch/tribev2.git' \
    nilearn nibabel yt-dlp

# Override incompatible versions pulled by tribev2
!pip install -q "numba>=0.61" "scipy>=1.13"
```

Then: **Runtime → Restart runtime** (once). Run all other cells. Done.

---

## Package Requirements & Constraints

### numpy — must be `>=2.0`

**Required version:** `>=2.0` (Colab ships 2.2.6 — leave it)

**Why:** torch 2.6+ is compiled against the numpy 2.x C ABI. If numpy is downgraded
to 1.x, torch's C extensions cannot find the expected symbols and the module loads
as an empty namespace package:
```
AttributeError: module 'torch' has no attribute '__version__'
torch.__file__ == None
```

**Do NOT downgrade numpy.** Ever. Not even to fix other errors.

---

### numba — must be `>=0.61`

**Required version:** `>=0.61` (tribev2 pulls `0.60.0` — override immediately after)

**Why:** numba 0.60.0 uses `_center` from `numpy._core.umath`, which was a private
numpy 1.x function removed in numpy 2.0. On numpy 2.x this causes:
```
ImportError: cannot import name '_center' from 'numpy._core.umath'
```
This error surfaces deep in the import chain:
`tribev2` → `neuralset` → `sklearn` → `scipy.sparse` → triggers numpy internals

**numba 0.61+** was rewritten to support numpy 2.x and does not use `_center`.

**Secondary conflict:** Colab's `cudf-cu12` and `cuml-cu12` require `numba<0.62`.
Pip will warn about this but it does not cause a runtime error — TRIBE does not
use cudf or cuml.

---

### scipy — must be `>=1.13`

**Required version:** `>=1.13`

**Why:** scipy <1.13 bundles an outdated version of `array_api_compat`. When scipy
imports its sparse module, `array_api_compat` does `from numpy import *`, which
triggers `numpy.strings`, which tries to import `_center` from `numpy._core.umath`
and fails on numpy 2.2.x. The exact traceback:
```
scipy.sparse._base → scipy._lib._util → scipy._lib._array_api
→ scipy._lib.array_api_compat → from numpy import *
→ numpy.strings → numpy._core.strings
→ ImportError: cannot import name '_center' from numpy._core.umath
```
scipy 1.13+ ships a compatible `array_api_compat` that handles numpy 2.x correctly.

---

### torch — do not include in requirements.txt

**Required version:** `2.6.0+cu124` (Colab pre-installed)

**Why not to pin it:** Adding torch to pip requirements causes pip to install the
default PyPI wheel which targets CUDA 13 (`libcudart.so.13`). Colab only has CUDA
12.x drivers, so torch immediately fails on import:
```
OSError: libcudart.so.13: cannot open shared object file: No such file or directory
```

**If torch breaks** (e.g. after dirty kernel restart wiping `__init__.py`):
```python
# Reinstall with correct CUDA index — do NOT use --no-deps
!pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
# Then: Runtime → Restart runtime
```

**Never use `--no-deps`** when reinstalling torch. It skips the `nvidia-cudart-cu12`
packages and torch then looks for the wrong `libcudart.so` version.

---

### tribev2 — from GitHub only

**Source:** `git+https://github.com/facebookresearch/tribev2.git`

Not available on PyPI. Requires `[plotting]` extra for brain visualization support.
Installs: `neuralset`, `x_transformers`, `transformers`, `huggingface_hub`,
`julius`, `langdetect`, `pydantic`, `pytorch-lightning` and others.

---

### nilearn / nibabel

Used for the Destrieux surface atlas (`fetch_atlas_surf_destrieux()`).
The atlas provides vertex-to-brain-region mapping for fsaverage5 space.
No version constraints — latest stable works.

**Atlas note:** Destrieux is on fsaverage (~163k verts/hemi). TRIBE outputs on
fsaverage5 (~10k verts/hemi). Nearest-neighbor subsampling is required.

---

### yt-dlp

Used to download YouTube lecture clips for the dataset.
No version constraints — latest stable works.

---

## HuggingFace Authentication

TRIBE v2's text modality uses `meta-llama/Llama-3.2-3B` for word embeddings.

**Setup:**
1. Create account at `huggingface.co` (free)
2. Accept license at `huggingface.co/meta-llama/Llama-3.2-3B`
   (Meta reviews manually — can take hours to days)
3. Create Read token at `huggingface.co/settings/tokens`
4. In Colab: left sidebar → key icon → Add secret
   - Name: `HF_TOKEN`
   - Value: `hf_...` token
   - Toggle **Notebook access ON** (off by default — easy to miss)

**While waiting for Llama approval:** set `SKIP_TEXT_MODALITY = True` in the
events dataframe cell. Video + audio modalities work without authentication.

**Login cell:**
```python
from google.colab import userdata
from huggingface_hub import login
login(token=userdata.get('HF_TOKEN'), add_to_git_credential=False)
```

**Verify token (independent of Llama access):**
```python
from huggingface_hub import HfApi
info = HfApi().whoami()
print(info['name'])  # prints your HF username if token is valid
```

---

## What Breaks and Why — Quick Reference

| Symptom | Cause | Fix |
|---|---|---|
| `ImportError: cannot import name '_center'` | numba 0.60 or scipy <1.13 on numpy 2.x | `pip install "numba>=0.61" "scipy>=1.13"` then restart |
| `AttributeError: module 'torch' has no attribute '__version__'` | numpy downgraded to 1.x, breaking torch ABI | `pip install "numpy>=2.0"` then factory reset |
| `torch.__file__ == None` | torch `__init__.py` wiped by dirty restart | `pip install --force-reinstall torch --index-url .../cu128` then restart |
| `OSError: libcudart.so.13` | torch reinstalled from PyPI (CUDA 13 wheel) on CUDA 12 host | Same as above — use cu128 index |
| `GatedRepoError: 401 Unauthorized` (Llama 3.2) | No HF token or Llama license not approved | Set `SKIP_TEXT_MODALITY = True` or complete HF auth |
| `The secret HF_TOKEN does not exist` | Notebook access toggle is OFF in Colab Secrets | Left sidebar → key icon → flip toggle ON |
| Mixed numpy `.py`/`.so` after multiple pip cycles | Repeated pip installs in same session | Factory reset runtime — only fix |

---

## Recovery: Factory Reset

If the environment is in a corrupt state (multiple broken restarts, mixed
numpy versions, partial installs), **Runtime → Factory reset runtime** is the
only reliable fix. This wipes all installed packages and gives a clean Python
process. Run the install cell once after reset, restart once, done.

Do not attempt to patch a corrupt environment with more pip installs.
