# ReCoSpec-GAD: code and reproducibility package

Hemalatha S and Thangarajan R, Department of Computer Science and Design, Kongu Engineering College, Perundurai, Erode, Tamil Nadu, India. Code released under the MIT License (see `LICENSE`); citation details in `CITATION.cff`.

Code, raw per-run results, node scores and per-epoch training logs for the manuscript
"ReCoSpec-GAD" (graph fraud / anomaly detection), submitted to Knowledge-Based Systems.

Every number, table and figure in the manuscript is computed from the files in this folder.
Every run is bit-reproducible on CPU with the library versions in `requirements.txt`.
For the checks that were run before submission, see `VERIFICATION.md`.

## 1. Folder layout
| Path | Content |
|---|---|
| `*.py`, `*.sh` | all code (run every command from this folder) |
| `data/` | put the four data sets here (section 2) |
| `results/v3_final_<ds>.csv` | **raw results**: one row per (model, seed) with test and validation AUROC, AUPRC, Rec@K, macro-F1, G-mean, G-mean*, time, epochs |
| `results/v3_<ds>_{base,heavy,reco}.csv` | the same runs as written by the job queue (`analysis.py` merges them into `v3_final_<ds>.csv`) |
| `scores_v3/<ds>/<model>_<seed>.npy` | test-time node scores of every run, so every metric can be recomputed without retraining |
| `logs_v3/<ds>/` | per-epoch `train_loss, val_loss, val_auprc, selected` for every neural run; boosting curves of the tree models |
| `paper/` | tables (`table_main_<ds>.csv`, `TABLES.md`), significance tests, Friedman/Nemenyi, ablation, sensitivity, efficiency, confusion matrices, leakage audit, final audit |
| `paper/manuscript_figures/` | Figs. 1-8 exactly as in the manuscript (PDF, SVG, 600-dpi PNG) |
| `official/` | the authors' official CAGNN code (verbatim) and a runner for the implementation cross-check |
| `supplementary/` | CAGNN cross-check results and GAT learning-rate selection on Elliptic |
| `PROTOCOL.md` | pre-registered protocol and a dated log of every decision, bug and fix |

Data-set keys: `elliptic_t` (Elliptic, temporal split), `reddit`, `tolokers`, `questions`.

## 2. Data sets (not redistributed; download from the original sources)
| Data set | Source | Command |
|---|---|---|
| Elliptic | https://www.kaggle.com/datasets/ellipticco/elliptic-data-set (download the zip) | `python3 convert_elliptic.py elliptic-data-set.zip data/elliptic_t.npz` |
| Reddit | `reddit.pt.zip` from https://github.com/pygod-team/data (unzip it to `reddit.pt`) | `python3 prepare_reddit.py reddit.pt data/reddit.npz` |
| Tolokers | `tolokers.npz` from https://github.com/yandex-research/heterophilous-graphs (folder `data/`) | copy the file to `data/tolokers.npz` |
| Questions | `questions.npz` from the same repository | copy the file to `data/questions.npz` |

`prepare_reddit.py` does not need torch_geometric. Its output was checked to be byte-for-byte equal to the file used
in the paper (features, edges and labels). Set `DATA_DIR` if the files are kept elsewhere.

Splits (made by `data.py`; no split files are needed):
- **Elliptic:** temporal split. Train time steps 1-29, validation 30-34, test 35-49. Unknown-label nodes take part
  in message passing but are never trained on or evaluated.
- **Reddit, Tolokers, Questions:** stratified 40/20/40 random split with seeds 0-4, following the 40% training ratio of the GADBench fully-supervised setting.

## 3. Installation
```
pip install -r requirements.txt        # exact versions used; CPU only
```

## 4. Reproduce one run (a few minutes)
Write to new files so that the supplied results are not overwritten:
```
export LOG_DIR=my_logs SCORES_DIR=my_scores CACHE_TAG=_mine
python3 run.py reddit MLP,GCN,CAGNN,XGB-Graph 0-0 my_reddit_baselines.csv    # baselines, seed 0
python3 recospec.py reddit 0-0 my_reddit_recospec.csv                        # ReCoSpec-GAD, seed 0
```
Compare `my_*.csv` with the rows for seed 0 in `results/v3_final_reddit.csv`. Every metric should match exactly.

Model names for `run.py`: MLP, GCN, GraphSAGE, GAT, CAGNN, DHGR, NFGNN, SCSE-GFD, FD-GNN, NLGNN, SNGNN, XGB-Graph.
Seeds are given as a range, for example `0-4`.

For GAT on Elliptic, the paper uses the learning rate selected on the validation set (0.005; see PROTOCOL.md and
`supplementary/gat_lr_selection_elliptic.csv`). Run it as:
```
GAT_LR=0.005 python3 run.py elliptic_t GAT 0-4 my_gat_elliptic.csv
```

## 5. Reproduce everything
`lane.sh` runs the full protocol: 4 data sets x 5 seeds x 13 methods. It is resumable and skips rows that already
exist in `results/`. To re-run from scratch:
```
mv results results_supplied; mkdir results
LANE=1 bash lane.sh & LANE=2 bash lane.sh &      # two lanes; about 10 h on 2 CPU cores
bash gat_lr.sh && python3 gat_select.py          # GAT learning-rate selection on Elliptic
python3 analysis.py                              # all tables, tests and per-run CSVs -> paper/
python3 paper_figures.py                         # Figs. 3-8 -> paper/manuscript_figures_regenerated/
python3 fig1_architecture.py; python3 fig2_leakage_controls.py   # Figs. 1-2 (diagrams)
python3 final_audit.py                           # re-scores every run from its saved scores
python3 leakage_audit.py reddit                  # data-leakage audit
bash official/run_all.sh                         # official CAGNN code under the same protocol
```
`analysis.py`, `paper_figures.py` and `final_audit.py` can also be run directly on the supplied results, without
retraining anything.

Figs. 1 and 2 are drawn by their own scripts; Figs. 3-8 by `paper_figures.py`:

| Manuscript | Script output |
|---|---|
| Fig. 1 | `python3 fig1_architecture.py` (writes paper/manuscript_figures/Fig1.*) |
| Fig. 2 | `python3 fig2_leakage_controls.py` (writes paper/manuscript_figures/Fig2.*) |
| Fig. 3 | fig3_cd_diagrams |
| Fig. 4 | fig7_ablation |
| Fig. 5 | fig6_sensitivity |
| Fig. 6 | fig4_confusion_matrices |
| Fig. 7 | fig5_training_dynamics |
| Fig. 8 | fig8_training_loss_all |

## 6. Method (`recospec.py`; configuration frozen before the first test-set evaluation)
1. **Stage-1 tree.** XGBoost on [x, 1-hop mean, 1-hop max, 2-hop mean, max of neighbour means]. Training-node
   scores are produced out-of-fold (5 folds), with early stopping on an inner 15% slice of each fold.
   The validation set is never used by the tree stage.
2. **Refinement.** One round: neighbour aggregates of the stage-1 out-of-fold scores (1-hop mean, 2-hop mean, max,
   sum, log1p-sum) are appended and the tree is refitted out-of-fold.
3. **Multi-band GNN.** Six bands (ego, two low-pass, two high-pass, neighbour difference) with a node-wise softmax
   gate. Trained with weighted cross-entropy plus a pairwise ranking loss, with 5 initialisations whose
   rank-normalised scores are averaged. The input is the standardised node features plus a leak-free label context:
   i->j->i walks are removed, so a node never sees its own label.
4. **Fusion.** score = 0.3 x (mean GNN rank) + 0.7 x rank(refined tree score), the same on every data set.

## 7. Metrics
- AUROC and AUPRC.
- Rec@K, with K = the number of test anomalies.
- Macro-F1 and G-mean at the threshold that maximises macro-F1 on the validation set.
- G-mean* at its own validation-optimal threshold.

Thresholds never use test labels.

## 8. File index
| File | Purpose |
|---|---|
| data.py | loads `data/<name>.npz` and makes the splits |
| convert_elliptic.py, prepare_reddit.py | convert the original downloads to `.npz` |
| common.py | preprocessing, full-batch training loop (per-epoch log), metrics, validation-selected thresholds |
| baselines.py | MLP, GCN, GraphSAGE, GAT, CAGNN, DHGR, NFGNN, SCSE-GFD, FD-GNN, NLGNN, SNGNN, XGB-Graph |
| proposed.py | multi-band gated GNN (MBGate), ranking loss, rank normalisation |
| lcfix.py | leak-free training-label context |
| dev4.py, dev5.py, dev7.py | helpers used by recospec.py: score context, out-of-fold tree training with inner early stopping |
| recospec.py | ReCoSpec-GAD (also writes the component scores used in the ablation) |
| run.py | runs the baselines |
| lane.sh, lane2.sh, lane3.sh, gat_lr.sh, gat_select.py | job queues and GAT learning-rate selection used for the reported runs |
| analysis.py | tables, significance tests, Friedman/Nemenyi, ablation, sensitivity, efficiency, confusion matrices |
| paper_figures.py | manuscript Figs. 3-8 from the result files |
| fig1_architecture.py, fig2_leakage_controls.py | manuscript Figs. 1 and 2 (diagrams) |
| final_audit.py, leakage_audit.py | audits |

## 9. Hardware and determinism
The reported runs used 2 CPU cores (Intel Xeon, 2.1 GHz), Linux, Python 3.13 and the versions in
`requirements.txt`. The XGBoost stages of ReCoSpec-GAD use `n_jobs=2`.

With other library versions, GPUs or CPU instruction sets, floating-point rounding can change individual runs
slightly. Means and standard deviations should then still agree within seed variance. The supplied `scores_v3/`
allow every reported metric to be checked without retraining.
