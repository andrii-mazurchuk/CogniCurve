#!/usr/bin/env sh
# Push pipeline/<name>.py as a private Kaggle kernel (metadata in kaggle/<name>/).
# Usage: sh scripts/kaggle_push.sh experiments            # T4 GPU
#        sh scripts/kaggle_push.sh extract_features cpu   # no accelerator
set -e
name="$1"
cd "$(dirname "$0")/.."
cp "pipeline/$name.py" "kaggle/$name/"
if [ "$2" = "cpu" ]; then
  uvx --with six kaggle kernels push -p "kaggle/$name"
else
  uvx --with six kaggle kernels push -p "kaggle/$name" --accelerator NvidiaTeslaT4
fi
