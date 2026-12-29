#!/bin/bash
# v3 phase 3 (Elliptic memory limits). MODE=ebase: Elliptic baseline jobs (2 lanes OK, ~2 GB each).
# MODE=solo: ReCoSpec-GAD on Elliptic, SNGNN/GAT on Tolokers and Elliptic - one job at a time (OOM otherwise).
cd "$(dirname "$0")"; export LOG_DIR=logs_v3 SCORES_DIR=scores_v3 CACHE_TAG=_v3
BASE=MLP,GCN,GraphSAGE,XGB-Graph,CAGNN,DHGR,NFGNN,SCSE-GFD,FD-GNN,NLGNN
jobs=()
if [ "$MODE" = ebase ]; then for sd in 0 1 2 3 4; do jobs+=("base elliptic_t $sd"); done
else for sd in 0 1 2 3 4; do jobs+=("heavy tolokers $sd"); done
     for sd in 0 1 2 3 4; do jobs+=("reco elliptic_t $sd" "heavy elliptic_t $sd"); done; fi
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
