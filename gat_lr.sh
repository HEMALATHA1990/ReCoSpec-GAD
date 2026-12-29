#!/bin/bash
# validation-based lr selection for GAT on Elliptic (pre-registered in PROTOCOL.md); lr=0.01 runs already exist in v3.
cd "$(dirname "$0")"
for lr in 0.005 0.001; do
  GAT_LR=$lr LOG_DIR=logs_gatlr/$lr SCORES_DIR=scores_gatlr/$lr python3 run.py elliptic_t GAT 0-4 results/gatlr_elliptic_t_$lr.csv >> results/gatlr.log 2>&1
done
echo "$(date +%H:%M) gat lr done" >> results/gatlr.log
