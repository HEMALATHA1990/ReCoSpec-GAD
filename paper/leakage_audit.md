# Data-leakage audit

## A1 Splits

| data set | seed | n_train | n_val | n_test | disjoint | fraud rate tr / va / te | note |
|---|---|---|---|---|---|---|---|
| elliptic_t | 0 | 26381 | 3513 | 16670 | True | 0.1088 / 0.1682 / 0.0650 | time steps tr 1-29, va 30-34, te 35-49 |
| elliptic_t | 1 | 26381 | 3513 | 16670 | True | 0.1088 / 0.1682 / 0.0650 | time steps tr 1-29, va 30-34, te 35-49 |
| elliptic_t | 2 | 26381 | 3513 | 16670 | True | 0.1088 / 0.1682 / 0.0650 | time steps tr 1-29, va 30-34, te 35-49 |
| elliptic_t | 3 | 26381 | 3513 | 16670 | True | 0.1088 / 0.1682 / 0.0650 | time steps tr 1-29, va 30-34, te 35-49 |
| elliptic_t | 4 | 26381 | 3513 | 16670 | True | 0.1088 / 0.1682 / 0.0650 | time steps tr 1-29, va 30-34, te 35-49 |
| reddit | 0 | 4393 | 2196 | 4395 | True | 0.0332 / 0.0332 / 0.0334 |  |
| reddit | 1 | 4393 | 2196 | 4395 | True | 0.0332 / 0.0332 / 0.0334 |  |
| reddit | 2 | 4393 | 2196 | 4395 | True | 0.0332 / 0.0332 / 0.0334 |  |
| reddit | 3 | 4393 | 2196 | 4395 | True | 0.0332 / 0.0332 / 0.0334 |  |
| reddit | 4 | 4393 | 2196 | 4395 | True | 0.0332 / 0.0332 / 0.0334 |  |
| tolokers | 0 | 4702 | 2352 | 4704 | True | 0.2182 / 0.2181 / 0.2183 |  |
| tolokers | 1 | 4702 | 2352 | 4704 | True | 0.2182 / 0.2181 / 0.2183 |  |
| tolokers | 2 | 4702 | 2352 | 4704 | True | 0.2182 / 0.2181 / 0.2183 |  |
| tolokers | 3 | 4702 | 2352 | 4704 | True | 0.2182 / 0.2181 / 0.2183 |  |
| tolokers | 4 | 4702 | 2352 | 4704 | True | 0.2182 / 0.2181 / 0.2183 |  |
| questions | 0 | 19568 | 9784 | 19569 | True | 0.0298 / 0.0298 / 0.0298 |  |
| questions | 1 | 19568 | 9784 | 19569 | True | 0.0298 / 0.0298 / 0.0298 |  |
| questions | 2 | 19568 | 9784 | 19569 | True | 0.0298 / 0.0298 / 0.0298 |  |
| questions | 3 | 19568 | 9784 | 19569 | True | 0.0298 / 0.0298 / 0.0298 |  |
| questions | 4 | 19568 | 9784 | 19569 | True | 0.0298 / 0.0298 / 0.0298 |  |

## A2 Label context invariant to validation/test labels

- elliptic_t: max |difference| after permuting 20183 held-out labels = 0.0e+00
- reddit: max |difference| after permuting 6591 held-out labels = 0.0e+00
- tolokers: max |difference| after permuting 7056 held-out labels = 0.0e+00
- questions: max |difference| after permuting 29353 held-out labels = 0.0e+00

## A3 End-to-end retraining with permuted test labels (scores must be identical to the reported run)

| data set | seed | model | max abs score difference |
|---|---|---|---|
| reddit | 0 | MLP | 0.0e+00 |
| reddit | 0 | GCN | 0.0e+00 |
| reddit | 0 | FD-GNN | 0.0e+00 |
| reddit | 0 | XGB-Graph | 0.0e+00 |
| reddit | 0 | ReCoSpec-GAD | 0.0e+00 |
| tolokers | 0 | MLP | 0.0e+00 |
| tolokers | 0 | GCN | 0.0e+00 |
| tolokers | 0 | FD-GNN | 0.0e+00 |
| tolokers | 0 | XGB-Graph | 0.0e+00 |
| tolokers | 0 | ReCoSpec-GAD | 0.0e+00 |

## A4 Feature-label association on training nodes

- elliptic_t: max |Spearman rho| between a single feature and the label = 0.413 (165 features)
- reddit: max |Spearman rho| between a single feature and the label = 0.064 (64 features)
- tolokers: max |Spearman rho| between a single feature and the label = 0.232 (10 features)
- questions: max |Spearman rho| between a single feature and the label = 0.074 (301 features)