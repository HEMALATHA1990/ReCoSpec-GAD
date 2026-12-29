"""Round 4 (validation only): tuned GNN/tree blend + stronger tree.
GNN ensemble scores are cached per (dataset, seed). Blend weight and tree config are chosen on one half of the
validation set and scored on the other half (2-fold swap), so reported numbers are not selection-biased."""
import sys, os, numpy as np, pandas as pd, torch, xgboost as xgb
import data, common as C, proposed as P

def gnn_scores(D, ds, sd):
    f = f"dev/cache_gnn_{ds}_{sd}.npy"
    if os.path.exists(f): return np.load(f)
    Lc = P.label_context(D); D2 = dict(D)
    D2["Xt"] = torch.cat([D["Xt"], torch.tensor((Lc - Lc[D["tr"]].mean(0)) / (Lc[D["tr"]].std(0) + 1e-6))], 1)
    sc = []
    for r in range(5):
        net = P.MBGate(D2["Xt"].shape[1]); s, _ = C.fit_nn(net, D2, sd * 100 + r, extra_loss=P.rank_loss(1.0)); sc.append(P.rankn(s))
    s = np.mean(sc, 0); np.save(f, s); return s

def label_counts(D):
    """raw counts (not fractions) of known fraud / normal neighbours at 1 and 2 hops + degree."""
    y = D["y"]; tr = D["tr"]; n = len(y); L = np.zeros((n, 2), np.float32); L[tr, y[tr]] = 1
    A = D["A"].tocsr(); h1 = A @ L; h2 = A @ h1; deg = np.asarray(A.sum(1)).ravel()[:, None]
    return np.hstack([h1, h2, np.log1p(h1), h1 / (deg + 1), deg]).astype(np.float32)

TREES = {
    "T0": dict(n_estimators=400, max_depth=6, learning_rate=0.05, colsample_bytree=0.7, min_child_weight=1),
    "T1": dict(n_estimators=1000, max_depth=4, learning_rate=0.03, colsample_bytree=0.5, min_child_weight=3),
    "T2": dict(n_estimators=1000, max_depth=8, learning_rate=0.03, colsample_bytree=0.5, min_child_weight=5),
}

def tree_scores(D, sd, feats, cfg, va_fit):
    y = D["y"]; m = xgb.XGBClassifier(subsample=0.9, random_state=sd, eval_metric="aucpr", n_jobs=2, early_stopping_rounds=60, **cfg)
    m.fit(feats[D["tr"]], y[D["tr"]], eval_set=[(feats[va_fit], y[va_fit])], verbose=False)
    return P.rankn(m.predict_proba(feats)[:, 1])

def main(ds, seeds):
    out = f"dev/{ds}_r4.csv"; rng = np.random.RandomState(0)
    for sd in seeds:
        D = C.prep(data.load(ds, sd)); y = D["y"]; va = np.where(D["va"])[0] if D["va"].dtype == bool else D["va"]
        g = gnn_scores(D, ds, sd); Lc = P.label_context(D); NF = P.neigh_feats(D)
        FS = {"NF+LC": np.hstack([NF, Lc]), "NF+LC+cnt": np.hstack([NF, Lc, label_counts(D)])}
        # two disjoint, stratified halves of the validation set
        halves = [[], []]
        for c in (0, 1):
            idx = va[y[va] == c].copy(); rng.shuffle(idx); halves[0] += list(idx[::2]); halves[1] += list(idx[1::2])
        halves = [np.array(h) for h in halves]
        res = []
        for k in (0, 1):
            sel, ev = halves[k], halves[1 - k]
            best = None
            for fname, F_ in FS.items():
                for tname, cfg in TREES.items():
                    t = tree_scores(D, sd, F_, cfg, sel)
                    for w in np.linspace(0, 1, 11):
                        s = w * g + (1 - w) * t
                        from sklearn.metrics import average_precision_score as ap
                        v = ap(y[sel], s[sel])
                        if best is None or v > best[0]: best = (v, fname, tname, w, s)
            _, fname, tname, w, s = best
            mask = np.zeros(len(y), bool); mask[sel] = True; emask = np.zeros(len(y), bool); emask[ev] = True
            thr = C.best_threshold(s, y, mask); r = C.metrics(s, y, emask, thr)
            res.append(r); print(ds, sd, f"half{k}", fname, tname, f"w={w:.1f}", {a: round(float(b), 4) for a, b in r.items()}, flush=True)
            pd.DataFrame([dict(ds=ds, seed=sd, half=k, model="LaMB-Gate-r4", feats=fname, tree=tname, w=w, **r)]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            # reference: GADBench XGB-Graph re-scored under the identical half protocol (early stopping on `sel`)
            xg = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.9, colsample_bytree=0.8, random_state=sd,
                                   eval_metric="aucpr", n_jobs=2, early_stopping_rounds=30)
            Fg = np.hstack([D["X"]] + [NF[:, D["X"].shape[1] * (1 + 3 * h): D["X"].shape[1] * (3 + 3 * h)] for h in range(2)])
            xg.fit(Fg[D["tr"]], y[D["tr"]], eval_set=[(Fg[sel], y[sel])], verbose=False); sx = xg.predict_proba(Fg)[:, 1]
            r = C.metrics(sx, y, emask, C.best_threshold(sx, y, mask))
            pd.DataFrame([dict(ds=ds, seed=sd, half=k, model="XGB-Graph", feats="", tree="", w=np.nan, **r)]).to_csv(out, mode="a", header=False, index=False)
            print(ds, sd, f"half{k}", "XGB-Graph", {a: round(float(b), 4) for a, b in r.items()}, flush=True)

if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2].split(",")])
