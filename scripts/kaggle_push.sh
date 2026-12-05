#!/usr/bin/env sh
# Push pipeline/<name>.py as a private Kaggle GPU kernel (metadata in kaggle/<name>/).
# Usage: sh scripts/kaggle_push.sh experiments
set -e
name="$1"
cd "$(dirname "$0")/.."
cp "pipeline/$name.py" "kaggle/$name/"
uvx --with six kaggle kernels push -p "kaggle/$name" --accelerator NvidiaTeslaT4
