#!/usr/bin/env bash
# Reproduce every number, table and figure in the paper.
# Usage:  bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD"

echo "[1/5] main benchmark (18 drugs x 3 learners x 2 split schemes x 3 repeats)"
python -W ignore -m carehiv.experiment --models LR,RF,HGB --schemes random,cluster \
       --repeats 3 --out benchmark

echo "[2/5] ablation: knowledge-restricted feature set"
python -W ignore -m carehiv.experiment --models LR,HGB --schemes random,cluster \
       --repeats 3 --features major_drm --out ablation_features

echo "[3/5] ablation: amino-acid mixture handling"
python -W ignore -m carehiv.ablation --repeats 3 --out ablation_mixtures

echo "[4/5] explanation attributions and knowledge concordance"
python -W ignore -m carehiv.explain --out explanations
python -W ignore -m carehiv.concordance

echo "[5/5] tables and figures"
python -W ignore -m carehiv.tables
python -W ignore -m carehiv.figures

echo "done - see results/"
