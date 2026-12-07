#!/usr/bin/env sh
# Upload the repo's pipeline code as the private Kaggle dataset andriimazurchuk/cognicurve-code.
set -e
cd "$(dirname "$0")/.."
d=data/kaggle_code
mkdir -p "$d/pipeline"
cp pipeline/*.py "$d/pipeline/"
echo '{"title": "CogniCurve code", "id": "andriimazurchuk/cognicurve-code", "licenses": [{"name": "other"}]}' > "$d/dataset-metadata.json"
if uvx --with six kaggle datasets status andriimazurchuk/cognicurve-code >/dev/null 2>&1; then
  uvx --with six kaggle datasets version -p "$d" -m "code update" --dir-mode zip
else
  uvx --with six kaggle datasets create -p "$d" --dir-mode zip
fi
