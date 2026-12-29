"""Round 5 (validation only). New model: self-refining neighbourhood score context with out-of-fold stacking,
fused with the multi-band spectral GNN ensemble. One global configuration (no per-dataset tuning).
Stage 0  : XGB on [multi-hop neighbour stats NF, training-label context LC, label counts] -> out-of-fold scores
Stage r  : add neighbour aggregates (mean / max / degree-weighted sum at 1 and 2 hops) of the previous stage's scores,
           refit -> new out-of-fold scores  (r = 1, 2)
Fusion   : rank blend with the multi-band GNN ensemble (cached from round 4)."""
import sys, os, numpy as np, pandas as pd, xgboost as xgb
import data, common as C, proposed as P
from dev4 import gnn_scores, label_counts

CFG = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.9, colsample_bytree=0.4, min_child_weight=3,
           tree_method="hist", n_jobs=2)

def score_context(A, Am, s):
    s = s[:, None].astype(np.float32); m1 = Am @ s; m2 = Am @ m1; sm1 = A @ s
    mx = np.zeros_like(s)
    for i in range(A.shape[0]):
        nb = A.indices[A.indptr[i]:A.indptr[i + 1]]
        if len(nb): mx[i] = s[nb].max()
    return np.hstack([m1, m2, mx, sm1, np.log1p(sm1)])

def oof(F_, y, tr, sd, K=5):
    """out-of-fold scores on training nodes; fold-average predictions elsewhere. Fixed rounds: validation unused."""
    tri = np.asarray(tr) if np.asarray(tr).dtype != bool else np.where(tr)[0]  # tr is an index array
    rng = np.random.RandomState(sd); folds = np.zeros(len(tri), int)
    for c in (0, 1):
        idx = np.where(y[tri] == c)[0]; rng.shuffle(idx); folds[idx] = np.arange(len(idx)) % K
    s = np.zeros(len(y)); other = np.ones(len(y), bool); other[tri] = False
    for k in range(K):
        fit, hold = tri[folds != k], tri[folds == k]
        m = xgb.XGBClassifier(random_state=sd * 10 + k, **CFG); m.fit(F_[fit], y[fit])
        p = m.predict_proba(F_)[:, 1]; s[hold] = p[hold]; s[other] += p[other] / K
    return s

def main(ds, seeds):
    out = f"dev/{ds}_r5fix.csv"
    for sd in seeds:
        D = C.prep(data.load(ds, sd)); y = D["y"]; tr = D["tr"]
        A = D["A"].tocsr(); Am = C.row_norm(A)
        base = np.hstack([P.neigh_feats(D), P.label_context(D), label_counts(D)])
        g = gnn_scores(D, ds, sd); S = {}
        s = oof(base, y, tr, sd); S["stage0"] = s
        for r in (1, 2):
            s = oof(np.hstack([base, score_context(A, Am, s)]), y, tr, sd + r); S[f"stage{r}"] = s
        for w in (0.0, 0.2, 0.3, 0.5):
            S[f"stage2+GNN w={w}"] = w * g + (1 - w) * P.rankn(S["stage2"])
        S["GNN only"] = g
        for name, sc in S.items():
            r = C.metrics(sc, y, D["va"], C.best_threshold(sc, y, D["va"]))
            pd.DataFrame([dict(ds=ds, seed=sd, variant=name, **r)]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            print(ds, sd, f"{name:18s}", {a: round(float(b), 4) for a, b in r.items()}, flush=True)

if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2].split(",")])
