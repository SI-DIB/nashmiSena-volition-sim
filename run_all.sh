#!/usr/bin/env bash
set -e
SEEDS=${SEEDS:-10}
N=${N:-2000}
OUT=${OUT:-results}
python run_all.py --seeds "$SEEDS" --n "$N" --out "$OUT"
python make_figures.py --res "$OUT/results.json" --out figures
