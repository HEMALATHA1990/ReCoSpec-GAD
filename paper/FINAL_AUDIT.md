# Final technical audit

- Elliptic: completeness OK; metrics recomputed from saved scores: 65/65 identical; logs valid: 60/60
- Reddit: completeness OK; metrics recomputed from saved scores: 65/65 identical; logs valid: 60/60
- Tolokers: completeness OK; metrics recomputed from saved scores: 65/65 identical; logs valid: 60/60
- Questions: completeness OK; metrics recomputed from saved scores: 65/65 identical; logs valid: 60/60

## D. Determinism spot-check (re-trained from scratch, compared with the saved scores)

| data set | seed | model | max abs score difference |
|---|---|---|---|
| Reddit | 0 | MLP | 0.0e+00 |
| Reddit | 1 | CAGNN | 0.0e+00 |
| Reddit | 2 | NFGNN | 0.0e+00 |
| Tolokers | 0 | SCSE-GFD | 0.0e+00 |
| Tolokers | 1 | FD-GNN | 0.0e+00 |
| Reddit | 3 | XGB-Graph | 0.0e+00 |

ReCoSpec-GAD determinism and leakage: see leakage_audit.md (scores bit-identical after re-training with scrambled test labels).

## Result: NO PROBLEMS FOUND