"""Round 7 (validation only): higher-capacity tree stage.
Out-of-fold trees with early stopping on an inner 15% slice of each fold's TRAINING nodes (validation never used),
up to 2000 rounds, XGB-Graph-like column sampling. Same refinement (2 rounds) and GNN fusion as round 5."""
import sys, os, numpy as np, pandas as pd, xgboost as xgb
import data, common as C, proposed as P
from dev4 import gnn_scores, label_counts
from dev5 import score_context

CFGS = {
    "T-r5": dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.9, colsample_bytree=0.4, min_child_weight=3),
    "T-big": dict(n_estimators=2000, max_depth=6, learning_rate=0.05, subsample=0.9, colsample_bytree=0.8, min_child_weight=1),
}

TREE_LOG = None  # if set, per-fold boosting curves (inner early-stopping AUPRC per round) are written here

def oof(F_, y, tr, sd, cfg, es, K=5):
    tri = np.asarray(tr); rng = np.random.RandomState(sd); folds = np.zeros(len(tri), int)
    for c in (0, 1):
        idx = np.where(y[tri] == c)[0]; rng.shuffle(idx); folds[idx] = np.arange(len(idx)) % K
    s = np.zeros(len(y)); other = np.ones(len(y), bool); other[tri] = False
    for k in range(K):
        fit, hold = tri[folds != k], tri[folds == k]
        if es:
            r2 = np.random.RandomState(sd * 7 + k); perm = r2.permutation(fit); ns = int(0.15 * len(fit))
            stop, fit2 = perm[:ns], perm[ns:]
            m = xgb.XGBClassifier(random_state=sd * 10 + k, tree_method="hist", n_jobs=2, eval_metric="aucpr", early_stopping_rounds=100, **cfg)
            m.fit(F_[fit2], y[fit2], eval_set=[(F_[stop], y[stop])], verbose=False)
            if TREE_LOG:
                import os; os.makedirs(os.path.dirname(TREE_LOG), exist_ok=True); cur = m.evals_result()["validation_0"]["aucpr"]
                with open(TREE_LOG, "a") as f:
                    for it, v in enumerate(cur): f.write(f"{sd},{k},{it},{v:.6f},{int(it == m.best_iteration)}\n")
        else:
            m = xgb.XGBClassifier(random_state=sd * 10 + k, tree_method="hist", n_jobs=2, **cfg); m.fit(F_[fit], y[fit])
        p = m.predict_proba(F_)[:, 1]; s[hold] = p[hold]; s[other] += p[other] / K
    return s

def main(ds, seeds, variants):
    out = f"dev/{ds}_r7.csv"
    for sd in seeds:
        D = C.prep(data.load(ds, sd)); y = D["y"]; tr = D["tr"]; A = D["A"].tocsr(); Am = C.row_norm(A)
        base = np.hstack([P.neigh_feats(D), P.label_context(D), label_counts(D)]); g = gnn_scores(D, ds, sd)
        for v in variants:
            cfg = CFGS[v.split("+")[0]]; es = "ES" in v
            s0 = oof(base, y, tr, sd, cfg, es); s = s0
            for r in (1, 2): s = oof(np.hstack([base, score_context(A, Am, s)]), y, tr, sd + r, cfg, es)
            S = {f"{v} stage0": s0, f"{v} stage2": s, f"{v} stage2+GNN w=0.3": 0.3 * g + 0.7 * P.rankn(s),
                 f"{v} stage2+GNN w=0.2": 0.2 * g + 0.8 * P.rankn(s)}
            for name, sc in S.items():
                r = C.metrics(sc, y, D["va"], C.best_threshold(sc, y, D["va"]))
                pd.DataFrame([dict(ds=ds, seed=sd, variant=name, **r)]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
                print(ds, sd, f"{name:28s}", {a: round(float(b), 4) for a, b in r.items()}, flush=True)

if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3].split(","))
