# Experimental protocol and decision record

This file records the evaluation protocol and every decision that affected the reported results, in the order in
which they were taken. All decisions were fixed before the results they affect were seen.

## 1. Protocol (fixed before any model was trained)
- **Data sets.** Reddit, Tolokers and Questions (GADBench), and Elliptic. Amazon and YelpChi were not used because
  published detectors already reach AUROC of about 0.90-0.96 on them.
- **Splits.** Reddit, Tolokers, Questions: stratified random 40/20/40 train/validation/test split, seeds 0-4, following
  the 40% training ratio of the GADBench fully-supervised setting. Elliptic: the standard temporal split of
  Weber et al. (2019), time steps 1-29 / 30-34 / 35-49; the five seeds change only the model randomness. (A random
  split of Elliptic was tried first; the MLP and GCN baselines reached test AUROC of 0.98 on it, so it cannot separate
  methods. The switch was decided on these baseline results only, before any ReCoSpec-GAD run on Elliptic.)
- **Metrics.** AUROC, AUPRC, Recall@K (K = number of test anomalies); macro-F1 and G-mean at the threshold that
  maximises validation macro-F1; G-mean* at its own validation-optimal threshold. No threshold uses test labels.
- **Model selection.** Neural models: checkpoint with the best validation AUPRC (max 300 epochs, patience 50 after
  epoch 100). Trees: early stopping on data that excludes the test set.
- **Reporting.** Every run of every model is reported.

## 2. Development of ReCoSpec-GAD (validation data only; the test set was never used)
Several candidate designs were compared on validation data, seeds 0-2. Designs that did not beat the strongest
baselines on validation were discarded:
- the multi-band gated GNN alone, with or without a training-label context;
- boosted trees on GNN embeddings, which overfitted the training-set embeddings;
- a score-guided attention GNN.

The adopted design combines an out-of-fold tree with score-context refinement and the multi-band GNN.
Two implementation errors were found and fixed during development, before any test-set evaluation:
1. **Fold indices.** The out-of-fold routine used row positions instead of the training-node index array, so the tree
   was fitted on the wrong nodes. All validation numbers obtained with it were discarded.
2. **Two-hop label context.** The two-hop aggregate contained walks i -> j -> i, which return a training node's own
   label to it. These walks are now removed explicitly (`label_context.py`, Eq. 5).

The final configuration was chosen with a rule fixed in advance: among one or two refinement rounds and fusion weights
w in {0.2, 0.3}, take the setting with the best worst-case gain over the strongest baseline across Reddit, Tolokers
and Questions (validation, 5 metrics). This gave one refinement round and w = 0.3, used unchanged on all four data sets,
Elliptic included.

## 3. Final configuration (frozen before the first test-set evaluation)
`recospec.py`: tree on neighbourhood features F, out of fold (5 folds, inner early stopping on 15% of each fold);
one score-context refinement round; MBGate GNN with leak-free label context, 5 initialisations; fusion
s = 0.3 s_G + 0.7 r(s_T). Baselines: MLP, GCN, GraphSAGE, GAT and seven journal methods (CAGNN, NFGNN, DHGR, NLGNN,
SNGNN, SCSE-GFD, FD-GNN); XGB-Graph (GADBench) is reported in the ablation. Two further candidate baselines were
excluded before the final tables because a faithful implementation was not possible with the available material.

## 4. Reproducibility
- **Seeding.** Every neural network is built after `torch.manual_seed(seed)`, so initialisation and training are both
  seeded. All reported runs were executed with this code, and two independent executions give identical scores.
  An earlier set of runs, in which models were built before seeding, was discarded in full. All models were then
  re-run with the same configuration.
- **Execution.** Runs were resumable, and rows already written were skipped. Runs killed by the 7 GB memory limit
  (SNGNN and GAT on Tolokers, ReCoSpec-GAD on Elliptic) wrote no result and were re-run alone. Because runs are
  deterministic, this does not change any value.
- **Score files.** ReCoSpec-GAD scores are stored in float64, the precision from which its metrics are computed.

## 5. GAT on Elliptic (rule fixed before any alternative run existed)
At the shared learning rate of 0.01, GAT on Elliptic collapsed to a constant predictor: its training loss stayed at
ln 2. For this model and data set only, the learning rate is selected from {0.01, 0.005, 0.001} by mean validation
AUPRC over the five seeds (`gat_lr.sh`, `gat_select.py`). The rule can only favour the baseline. The selected rate
was 0.005. The lr = 0.01 runs are kept in `supplementary/gat_elliptic_lr0.01/`.

## 6. Implementation cross-check
CAGNN, the strongest baseline, was also run with the authors' official code on the same splits and seeds
(`official/`, `supplementary/cagnn_official_crosscheck/`).
