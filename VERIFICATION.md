# Package verification

- Elliptic: 65 runs, 13 models x 5 seeds; missing logs/scores: none
  - table_main_elliptic_t.csv: all 72 values recomputed from the raw runs: identical
- Reddit: 65 runs, 13 models x 5 seeds; missing logs/scores: none
  - table_main_reddit.csv: all 72 values recomputed from the raw runs: identical
- Tolokers: 65 runs, 13 models x 5 seeds; missing logs/scores: none
  - table_main_tolokers.csv: all 72 values recomputed from the raw runs: identical
- Questions: 65 runs, 13 models x 5 seeds; missing logs/scores: none
  - table_main_questions.csv: all 72 values recomputed from the raw runs: identical

Epoch / boosting log files: 360
## Fresh reproduction check (final, before submission)
Reddit, seed 0, run from scratch with all caches disabled (new CACHE_TAG, new LOG_DIR/SCORES_DIR):
MLP, GCN, CAGNN, XGB-Graph (run.py) and the full ReCoSpec-GAD pipeline (recospec.py).
Result: every per-node score and every test metric is bit-identical to the reported run (max |difference| = 0.0).

## Figures
`paper_figures.py` regenerates the data figures (Figs. 3-8) of the manuscript. It reads only the audited result files
(`results/v3_final_*.csv`, `paper/*.csv`, `logs_v3/`), so every plotted value equals the reported value.

## Clean-copy test of this exact package (final, before submission)
This folder was copied to an empty location with no caches. Reddit was rebuilt from the original `reddit.pt` with
`prepare_reddit.py` (byte-identical to the file used in the paper). The commands in README section 4 were then run.

| Data set (seed 0) | Models re-run | Max difference vs `results/v3_final_<ds>.csv` and `scores_v3/` |
|---|---|---|
| Reddit | MLP, GCN, GraphSAGE, NFGNN, XGB-Graph, ReCoSpec-GAD | 0.0 (metrics and every node score) |
| Tolokers | MLP, CAGNN, XGB-Graph, ReCoSpec-GAD | 0.0 (metrics and every node score) |

The mean ± std values in the 4 main tables (288 cells) were recomputed from `results/v3_final_<ds>.csv`;
all 288 equal the values in the manuscript.

Running `analysis.py` on the supplied raw results regenerated every table file in `paper/`. Every file was identical
to the supplied one: main tables, significance tests, Friedman/Nemenyi, ablation, sensitivity, confusion matrices,
efficiency, and the boosting-curve check. Running time is the only quantity not compared.
Running `paper_figures.py` regenerated Figs. 3-8. Every PNG is pixel-identical to the figures in the manuscript. Figs. 1 and 2 are diagrams drawn by `fig1_architecture.py` and `fig2_leakage_controls.py`.
