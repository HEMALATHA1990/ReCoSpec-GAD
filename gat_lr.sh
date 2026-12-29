#!/bin/bash
# GAT on Elliptic at the two alternative learning rates (selection rule in PROTOCOL.md; lr = 0.01 runs come from run_all.sh).
cd "$(dirname "$0")"
for lr in 0.005 0.001; do
  GAT_LR=$lr LOG_DIR=logs_gatlr/$lr SCORES_DIR=scores_gatlr/$lr python3 run.py elliptic_t GAT 0-4 results/gatlr_elliptic_t_$lr.csv
done
