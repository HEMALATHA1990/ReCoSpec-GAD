#!/bin/bash
# Full experimental protocol: 4 data sets x 5 seeds x (ReCoSpec-GAD + 11 baselines + XGB-Graph), run sequentially.
# Resumable: rows already present in results/ are skipped. About 15-20 h on 2 CPU cores.
cd "$(dirname "$0")"; export LOG_DIR=logs_v3 SCORES_DIR=scores_v3 CACHE_TAG=_v3; mkdir -p results
BASE=MLP,GCN,GraphSAGE,XGB-Graph,CAGNN,DHGR,NFGNN,SCSE-GFD,FD-GNN,NLGNN
for ds in reddit questions tolokers elliptic_t; do
  for sd in 0 1 2 3 4; do
    python3 recospec.py "$ds" "$sd-$sd" "results/v3_${ds}_reco.csv"
    python3 run.py "$ds" "$BASE"      "$sd-$sd" "results/v3_${ds}_base.csv"
    python3 run.py "$ds" SNGNN,GAT    "$sd-$sd" "results/v3_${ds}_heavy.csv"   # memory-heavy models, run separately
  done
done
# GAT on Elliptic does not train at lr = 0.01; its lr is then selected on validation AUPRC (see PROTOCOL.md):
bash gat_lr.sh && python3 gat_select.py
