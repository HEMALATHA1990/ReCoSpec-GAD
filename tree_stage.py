"""Tree branch of ReCoSpec-GAD: out-of-fold XGBoost scoring and the neighbourhood score context (Eqs. 2-4)."""
import os, numpy as np, xgboost as xgb

# XGBoost configuration of both tree stages (fixed before any test-set evaluation)
CFG = dict(n_estimators=2000, max_depth=6, learning_rate=0.05, subsample=0.9, colsample_bytree=0.8, min_child_weight=1)

TREE_LOG = None  # if set to a path, the inner early-stopping AUPRC of every boosting round is appended to it


def score_context(A, Am, s):
    """c(s): 1-hop mean, 2-hop mean, maximum, sum and log(1 + sum) of the neighbours' scores (Eq. 3)."""
    s = s[:, None].astype(np.float32); m1 = Am @ s; m2 = Am @ m1; sm1 = A @ s
    mx = np.zeros_like(s)
    for i in range(A.shape[0]):
        nb = A.indices[A.indptr[i]:A.indptr[i + 1]]
        if len(nb): mx[i] = s[nb].max()
    return np.hstack([m1, m2, mx, sm1, np.log1p(sm1)])


def oof(F_, y, tr, sd, cfg=CFG, es=True, K=5):
    """Out-of-fold scores (Eq. 2): every training node is scored by the fold model that did not see its label;
    all other nodes receive the mean of the K fold models. Early stopping uses an inner 15% slice of each fold's
    fitting nodes, so the validation set is never used."""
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
                os.makedirs(os.path.dirname(TREE_LOG), exist_ok=True); cur = m.evals_result()["validation_0"]["aucpr"]
                with open(TREE_LOG, "a") as f:
                    for it, v in enumerate(cur): f.write(f"{sd},{k},{it},{v:.6f},{int(it == m.best_iteration)}\n")
        else:
            m = xgb.XGBClassifier(random_state=sd * 10 + k, tree_method="hist", n_jobs=2, **cfg); m.fit(F_[fit], y[fit])
        p = m.predict_proba(F_)[:, 1]; s[hold] = p[hold]; s[other] += p[other] / K
    return s
