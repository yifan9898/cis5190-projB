#!/usr/bin/env bash
# Run the baseline end to end: retrain on train_split, then score on val_split with the official eval
# Usage (from the project root, cis519-projB):  bash scripts/run_baseline.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"

mkdir -p runs/baseline
echo "== 1/2 Train baseline (train_split.csv, 3840 links) =="
# train_baseline.py saves model.pt to the current directory, so cd into runs/baseline first
(cd runs/baseline && "../../$PY" ../../template/tested_baseline/train_baseline.py \
    --csv ../../data/train_split.csv --epochs 5)

echo "== 2/2 Official eval script (val_split.csv, 960 links, reduced to headline words) =="
"$PY" template/eval_project_b.py \
    --model template/tested_baseline/model.py \
    --preprocess template/tested_baseline/preprocess.py \
    --csv data/val_split.csv \
    --weights runs/baseline/model.pt

# Optional: if you downloaded the provided model.pt from Drive into template/tested_baseline/,
# uncomment the lines below to score it too (the provided weights may have seen val links, so the score may be inflated)
# "$PY" template/eval_project_b.py \
#     --model template/tested_baseline/model.py \
#     --preprocess template/tested_baseline/preprocess.py \
#     --csv data/val_split.csv \
#     --weights template/tested_baseline/model.pt
