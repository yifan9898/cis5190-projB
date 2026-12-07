#!/usr/bin/env bash
# Train the TF-IDF linear model → export submission/model.pt → validate on val_split with the official eval
# Usage (project root): bash scripts/run_tfidf.sh [extra args passed to train_linear.py, e.g. --clf svm]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"

"$PY" experiments/train_linear.py --name tfidf_lr_official "$@"

echo "== Official eval (same reduction/loading/scoring as the leaderboard) =="
"$PY" template/eval_project_b.py \
    --model submission/model.py \
    --preprocess submission/preprocess.py \
    --csv data/val_split.csv \
    --weights submission/model.pt
