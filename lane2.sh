#!/bin/bash
# v3 job queue, phase 2. MODE=light: all jobs except the memory-heavy SNGNN/GAT jobs on Tolokers/Elliptic (2 lanes).
# MODE=solo: those heavy jobs, one lane only (they were OOM-killed when run next to another job).
cd "$(dirname "$0")"; export LOG_DIR=logs_v3 SCORES_DIR=scores_v3 CACHE_TAG=_v3
BASE=MLP,GCN,GraphSAGE,XGB-Graph,CAGNN,DHGR,NFGNN,SCSE-GFD,FD-GNN,NLGNN
jobs=()
for ds in reddit questions tolokers elliptic_t; do for sd in 0 1 2 3 4; do
  big=0; [ "$ds" = tolokers ] || [ "$ds" = elliptic_t ] && big=1
  if [ "$MODE" = solo ]; then [ $big = 1 ] && jobs+=("heavy $ds $sd")
  else jobs+=("reco $ds $sd" "base $ds $sd"); [ $big = 0 ] && jobs+=("heavy $ds $sd"); fi
done; done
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
echo "$(date +%H:%M) lane $LANE ($MODE) finished" >> results/v3.log
