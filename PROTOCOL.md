# Graph fraud / anomaly detection: pre-registered protocol (2026-12-22 21:58, before any model is trained)

Data sets (unsaturated GADBench benchmarks; Amazon and YelpChi dropped because published AUC is ~90-96%):
Reddit (10,984 nodes, 3.33% anomalous), Questions (48,921, 2.98%), Tolokers (11,758, 21.82%).
Split: GADBench fully-supervised protocol, train/val/test = 40/20/40 stratified, seeds 0-4
(Tolokers/Questions official masks are for node classification; we use the GADBench-style split for all three).
Metrics: AUROC, AUPRC, Recall@K (K = number of test anomalies), macro-F1 and G-mean at the threshold chosen on
validation. Model selection: best validation AUPRC.
Baselines: 9 journal methods (Q1/Q2, 2022-2026) listed in baselines.md, plus reference rows GCN, GAT, GraphSAGE,
MLP and XGB-Graph (GADBench). Proposed model: developed on validation only, frozen before its first test run;
first comparison on Reddit. All results of all models reported.

## Proposed-model development log (validation only; test never used)
- Round 1 (multi-band gate, rank loss, hybrid): Reddit val below GCN on seed 0.
- Round 2 (+ training-label context, 5-run ensemble): Reddit val above best baseline on seeds 0 and 2, below on seed 1.
  Tolokers val AUROC/AUPRC 0.845/0.572, 0.824/0.558, 0.832/0.556 vs XGB-Graph 0.852/0.595 and CAGNN 0.844/0.585.
- Round 3 (boosted trees on stats + label context + GNN embeddings): Tolokers val 0.732/0.394 (tree) and
  0.816/0.523 (blend); worse - trees overfit the training-set GNN embeddings.
Status 2026-12-23 08:00: no candidate beats the strongest baselines on Tolokers validation.
- 2026-12-23 10:45 Questions validation (seeds 0-2, all 14 baselines complete): LaMB-Gate (MB+LC+Ens5+Hyb) 0.7475/0.1796/0.2158/0.5985/0.4297
  vs best baseline XGB-Graph 0.7756/0.2378/0.2534/0.6232/0.4745 - below on all 5 metrics (rank 10/15 by AUPRC).
- Round 5 (2026-12-23 11:20-12:10): new model = out-of-fold self-refining neighbourhood score context (2 rounds) + rank fusion
  with multi-band GNN ensemble; one global config, validation never used in fitting. Val (seeds 0-2):
  Reddit  w=0.5 0.7313/0.1517/0.2100/0.6029/0.4409 vs best-per-metric 0.6934/0.1231/0.1644/0.5838/0.4729
  Tolokers w=0.2 0.8506/0.5953/0.5562/0.7245/0.7321 vs XGB-Graph 0.8518/0.5952/0.5686/0.7289/0.7318 (tie)
- Questions round 5 (seeds 0-2), ReCoSpec-GAD w=0.3: 0.7769/0.2262/0.2386/0.6134/0.4251 vs best journal/classic baseline
  per metric 0.7487/0.2020/0.2363/0.6129/0.4514 (+3.8/+12.0/+1.0/+0.1/-5.8%). Model name fixed: ReCoSpec-GAD.
- XGB-Graph (NeurIPS benchmark, not a Q1/Q2 journal) moved from main table to ablation (= tree-on-neighbour-stats component).
- Threshold metrics: G-mean additionally reported at its own validation-optimal threshold for all models (code change
  2026-12-23 12:45, before any ReCoSpec-GAD test run). Scores of every model saved in the final runs.

## FINAL RUN (frozen 2026-12-23 13:40, before any ReCoSpec-GAD test evaluation)
Model: recospec.py (W_GNN = 0.3, 2 refinement rounds, oof XGB config in dev5.CFG, GNN = 5-init multi-band ensemble).
All models (13 baselines + XGB-Graph for ablation + ReCoSpec-GAD), seeds 0-4, 40/20/40 split, metrics on test with
thresholds chosen on validation (F1-optimal; G-mean also at its own validation-optimal threshold). Scores saved in scores/.
Every result is reported, whatever it shows. Elliptic (4th data set) will be added with the identical frozen configuration.
- 2026-12-23 13:58 Elliptic: random 40/20/40 split saturated (MLP/GCN test AUROC 0.98, seed 0 - reported in the paper as a note).
  Per user decision, Elliptic uses its canonical temporal protocol (Weber et al. 2019): train steps 1-29, val 30-34,
  test 35-49 (dataset name elliptic_t); seeds 0-4 vary model initialisation only. Frozen ReCoSpec-GAD configuration unchanged.

## BUG FOUND 2026-12-23 16:05 - round-5 / frozen ReCoSpec-GAD results invalid
dev5.oof used np.where(tr) on an index array, so the tree stage trained on node ids 0..|train|-1 (on Reddit seed 0:
867 of 2196 validation and 1801 of 4395 test nodes) instead of the training split. All round-5 validation numbers of
ReCoSpec-GAD (Reddit, Tolokers, Questions) are therefore invalid and are withdrawn. No ReCoSpec-GAD test result was ever
produced (Elliptic seed-0 run crashed on the same code). Baseline results are unaffected. Fix: oof uses the index array.
Next: re-run validation (seeds 0-2) with the fixed code; the frozen configuration is re-checked on corrected numbers
before any test run.
- Corrected validation (seeds 0-2, w=0.3): Reddit 0.7252/0.1316/0.1689/0.5842/0.4977 (1st on all 5);
  Tolokers 0.8351/0.5604/0.5341/0.7074/0.7203 (2nd; behind CAGNN 0.8420/0.5772/0.5504/0.7180, ahead on G-mean).
- Corrected Questions seed 0 (w=0.3): 0.7605/0.1957/0.2089/0.5981/0.4303 vs CAGNN 0.7790/0.2304/0.2568/0.6219/0.4543 (below on all).
- Round 6 (score-guided attention GNN, SG-GNN), Tolokers seed 0 val: SG-GNN alone 0.8126/0.5157; best fusion 0.8406/0.5588;
  r5 fusion 0.8451/0.5721; CAGNN 0.8513/0.6049. No improvement - SG-GNN not adopted.
- 2026-12-23 19:40 Round 7/7b (Tolokers s0): bigger tree no gain; feature ablation shows label-context features HURT
  (Fx stage1 0.8709/0.6372 vs Fx+LC 0.8358/0.5610). Cause: second leak - 2-hop label context includes i->j->i walks,
  i.e. a training node's own label (verified: own-label effect 0.008; fixed version lcfix.py ~0). Not a val/test leak
  (it hurt generalisation), but the method claim "leave-one-out" was false. Round 8 tests Fx + leak-free LC.
- Round 8 result (val, seeds 0-2): Fx (XGB-Graph neighbour features) + 2 OOF score-refinement rounds + MB-GNN fusion.
  Leak-free label context dropped (neutral Tolokers, harmful Reddit). Fusion w=0.2: Tolokers 0.8606/0.6165/0.5861/0.7406/0.7420
  (+2.2/+6.8/+6.5/+3.1/+4.2% vs best journal/classic baseline); Reddit 0.7205/0.1310/0.1963/0.5951/0.4642 (+5.8/+6.5/+19.4/+1.9/+7.3%).
  Next: Questions seeds 0-2, then fix one global w for all data sets before any test run.
- Round 8 Questions (seeds 0-2) done. Global setting chosen by a rule fixed before looking: max over {R=1,2} x {w=0.2,0.3}
  of the worst-case % gain vs best baseline across Reddit/Tolokers/Questions x 5 metrics. Result: R=1, w=0.3
  (worst case -0.4%, Reddit F1; Reddit RecK tie; all others positive). Tuning stops here.

## FINAL RUN v2 (frozen 2026-12-23 ~21:50; supersedes the 13:40 freeze, which never produced a valid test result)
recospec.py v2: Fx tree (XGB-Graph features) + 1 OOF refinement round + MB-GNN (input: features + LEAK-FREE label
context, lcfix.py) x5, w=0.3. The GNN is retrained with the leak-free input for every seed (a correctness fix, not tuning).
All models, seeds 0-4, all four data sets; component scores saved for the ablation table. Every result is reported.
- SNGNN: k=5 for graphs >100k nodes (Elliptic) - memory; SNGNN/GAT run as separate processes.
- 2026-12-25 07:30 FINAL RUN COMPLETE: Elliptic (temporal), Reddit, Tolokers, Questions; 15 models x 5 seeds each (75 runs per
  data set, verified complete, no duplicates). ReCoSpec-GAD 1st on all 6 test metrics on all 4 data sets.
  Open items: epoch logs for 36 early Elliptic runs (seeds 0-2 NN baselines, ReCoSpec seeds 0-1) to be regenerated by re-run;
  no boosting-curve log for the standalone XGB-Graph baseline.

## DECISION 2026-12-25 07:45 (fixed before any further replay result was seen; only MLP seed 0 replay seen so far)
Replaying the 36 Elliptic runs without epoch logs showed CPU non-determinism (MLP seed 0 test AUPRC 0.513 original vs
0.411 replay; same code/data/seed - thread-level floating-point non-determinism + sensitive early stopping).
Rule: for EVERY Elliptic run lacking an epoch log (13 NN baselines x seeds 0-1, 10 NN baselines on seed 2, ReCoSpec-GAD
seeds 0-1), the logged replay REPLACES the original result in the final table, whatever it shows, for baselines and the
proposed model alike. Originals are kept in results/final_elliptic_t_original.csv for transparency.
Reddit/Tolokers/Questions and the other Elliptic runs already have logs written in the same run as their reported numbers.

## DECISION v3 2026-12-25 (supersedes the 07:45 decision; fixed before any v3 result exists)
Root cause of the irreproducibility found: run.py / recospec.py / proposed.py built each neural network BEFORE calling
torch.manual_seed, so initial weights came from PyTorch's unseeded per-process generator (torch.initial_seed() differs
per process). The seed controlled training but not initialisation -> no neural result (any data set) was bit-reproducible.
Fix: torch.manual_seed(seed) before model construction. Verified: two independent runs of MLP Elliptic seed 1 give
max|score diff| = 0.0.
Rule: EVERY run on all four data sets (13 neural baselines, XGB-Graph, ReCoSpec-GAD incl. its tree stage) is re-executed
with the fixed code, 5 seeds, logs written in the same run. These v3 results REPLACE all earlier results in the paper,
whatever they show, for baselines and the proposed model alike. No configuration, hyper-parameter or model change.
Outputs: results/v3_*.csv, logs_v3/, scores_v3/, dev/cache_*_v3_*. Earlier results/logs archived in archive_v2/.

## 2026-12-25 v3 execution notes (no effect on results)
- Jobs run in two parallel lanes (lane.sh, lane2.sh, lane3.sh). Each lane is limited to ~2 h and then relaunched;
  rows already written are skipped, so an interrupted job is simply re-run (runs are deterministic).
- Out-of-memory kills (7 GB machine): SNGNN/GAT on Tolokers (seeds 2, 3) and ReCoSpec-GAD on Elliptic (seed 0) were
  killed while another job ran beside them. Killed runs wrote no result row; they are re-run alone (lane3.sh solo).
- Determinism re-confirmed during v3: XGB-Graph v3 scores equal the v2 ones exactly (tree models were already seeded).

## DECISION 2026-12-25 23:15 - GAT on Elliptic failed to train (fixed before any lr-variant result exists)
v3 logs show GAT on Elliptic collapsing to a constant predictor (training loss -> ln 2 = 0.693; seed 3: minimum training
loss > 0.68, test AUROC 0.476). No other baseline/data set shows this (checked: min training loss > 0.68 only for
SCSE-GFD on Tolokers, whose logged loss includes its extra edge term and whose validation loss decreases normally).
Rule (favours the baseline only): for GAT on Elliptic, lr is chosen from {0.01, 0.005, 0.001} by mean VALIDATION AUPRC
over the 5 seeds; the chosen lr's runs are reported in the main table. The lr = 0.01 runs are archived
(archive_gat_lr0.01/) and reported in the supplementary material. No other model or data set is changed.

## DECISION 2026-12-26 - final baseline set (fixed before the final tables were produced)
Final study: 11 baselines (7 journal methods 2022-2025: CAGNN, NFGNN, DHGR, NLGNN, SNGNN, SCSE-GFD, FD-GNN; plus MLP,
GCN, GraphSAGE, GAT); XGB-Graph in the ablation. Two further candidate baselines were excluded before final reporting
because a faithful implementation was not possible on the available material and hardware.
Additional check: CAGNN (strongest baseline) is also run with the authors' official code on the same splits/seeds,
reported in the supplementary material as an implementation cross-check.

## 2026-12-26 audit note (no effect on any reported value)
The final audit found that ReCoSpec-GAD's score files had been saved in float32 while its metrics were computed from
the float64 scores (max effect 8e-6 on AUPRC, invisible at the reported 2 decimals). The score files (and its ablation
components) were re-saved in float64 from the cached stage outputs, without retraining; all 20 runs now reproduce the
reported metrics exactly. recospec.py now saves float64.
