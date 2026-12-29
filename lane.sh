#!/bin/bash
# v3 job queue: each lane claims the next unclaimed job (mkdir lock), marks it done; resume-safe at row level.
cd "$(dirname "$0")"; export LOG_DIR=logs_v3 SCORES_DIR=scores_v3 CACHE_TAG=_v3
BASE=MLP,GCN,GraphSAGE,XGB-Graph,CAGNN,DHGR,NFGNN,SCSE-GFD,FD-GNN,NLGNN
jobs=()
for ds in reddit questions tolokers elliptic_t; do for sd in 0 1 2 3 4; do
  jobs+=("reco $ds $sd" "base $ds $sd" "heavy $ds $sd"); done; done
mkdir -p v3q
for j in "${jobs[@]}"; do
  set -- $j; k="$1_$2_$3"
  [ -e v3q/$k.done ] && continue
  mkdir v3q/$k.lock 2>/dev/null || continue
  echo "$(date +%H:%M) lane $LANE start $k" >> results/v3.log
  case $1 in
    reco)  python3 recospec.py $2 $3-$3 results/v3_$2_reco.csv ;;
    base)  python3 run.py $2 $BASE $3-$3 results/v3_$2_base.csv ;;
    heavy) python3 run.py $2 SNGNN,GAT $3-$3 results/v3_$2_heavy.csv ;;
  esac >> results/v3.log 2>&1 && touch v3q/$k.done
  rmdir v3q/$k.lock
done
echo "$(date +%H:%M) lane $LANE finished" >> results/v3.log
