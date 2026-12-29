#!/bin/bash
cd "$(dirname "$0")/.."
for ds in reddit tolokers questions elliptic_t; do python3 official/run_cagnn_official.py $ds results/cagnn_official_$ds.csv >> results/cagnn_official.log 2>&1; done
echo "$(date +%H:%M) done" >> results/cagnn_official.log
