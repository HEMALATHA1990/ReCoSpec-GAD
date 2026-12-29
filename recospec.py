"""ReCoSpec-GAD: Refined score Context and Spectral fusion for Graph Anomaly Detection.
Configuration fixed on validation data before any test-set evaluation:
  1. Tree branch: XGBoost on neighbourhood features F (x, mean and max of 1- and 2-hop neighbours), scored out of fold
     (5 folds) with early stopping on an inner 15% slice of each fold's fitting nodes (validation never used).
  2. One refinement round: the score context c(s) of the stage-1 out-of-fold scores is appended to F and the tree is
     refitted out of fold.
  3. Multi-band spectral gated GNN (5 initialisations; input = standardised features + leak-free label context).
  4. Rank fusion: s = 0.3 * s_G + 0.7 * r(s_T), identical on every data set.
Usage: python3 recospec.py <dataset> <lo-hi seeds> <out.csv>"""
import sys, os, time, numpy as np, pandas as pd, torch
import data, common as C, proposed as P, label_context as LC, tree_stage as T

W_GNN, ROUNDS = 0.3, 1
os.makedirs("cache", exist_ok=True)
TAG = os.environ.get("CACHE_TAG", "")          # separates cached stage outputs of different runs
LD = os.environ.get("LOG_DIR", "logs"); SD = os.environ.get("SCORES_DIR", "scores")


def gnn_scores(D, ds, sd):
    """s_G: mean of the rank-normalised scores of 5 MBGate initialisations."""
    f = f"cache/gnn{TAG}_{ds}_{sd}.npy"
    if os.path.exists(f): return np.load(f)
    os.makedirs(f"{LD}/{ds}", exist_ok=True); Lc = LC.label_context(D); D2 = dict(D)
    D2["Xt"] = torch.cat([D["Xt"], torch.tensor((Lc - Lc[D["tr"]].mean(0)) / (Lc[D["tr"]].std(0) + 1e-6))], 1)
    sc = []
    for r in range(5):                                     # each initialisation is cached, so a run can be resumed
        fr = f"cache/gnn{TAG}_{ds}_{sd}_init{r}.npy"
        if os.path.exists(fr): sc.append(np.load(fr)); continue
        C.LOG = f"{LD}/{ds}/ReCoSpec-GAD_GNN_seed{sd}_init{r}.csv"
        torch.manual_seed(sd * 100 + r); net = P.MBGate(D2["Xt"].shape[1]); s, _ = C.fit_nn(net, D2, sd * 100 + r, extra_loss=P.rank_loss(1.0)); C.LOG = None
        np.save(fr, P.rankn(s)); sc.append(P.rankn(s))
    s = np.mean(sc, 0); np.save(f, s); return s


def tree(D, sd, ds=None):
    """s_T: stage-1 out-of-fold tree, then one score-context refinement round."""
    if ds:
        f0, f1 = f"cache/tree{TAG}_{ds}_{sd}_s0.npy", f"cache/tree{TAG}_{ds}_{sd}_s{ROUNDS}.npy"
        if os.path.exists(f0) and os.path.exists(f1): return np.load(f0), np.load(f1)
    y, tr = D["y"], D["tr"]; A = D["A"].tocsr(); Am = C.row_norm(A)
    NF = P.neigh_feats(D); d = D["X"].shape[1]
    Fx = np.hstack([D["X"]] + [NF[:, d * (1 + 3 * h): d * (3 + 3 * h)] for h in range(2)])     # F, Eq. (1)
    os.makedirs(f"{LD}/{ds}", exist_ok=True)
    if ds:
        T.TREE_LOG = f"{LD}/{ds}/ReCoSpec-GAD_tree_seed{sd}.csv"
        with open(T.TREE_LOG, "w") as f: f.write("stage_seed,fold,round,inner_aucpr,best_round\n")
    s = T.oof(Fx, y, tr, sd); s0 = s
    for r in range(1, ROUNDS + 1):
        s = T.oof(np.hstack([Fx, T.score_context(A, Am, s)]), y, tr, sd + r)              # Eq. (4)
    if ds: np.save(f"cache/tree{TAG}_{ds}_{sd}_s0.npy", s0); np.save(f"cache/tree{TAG}_{ds}_{sd}_s{ROUNDS}.npy", s)
    return s0, s


def recospec(D, ds, sd):
    s0, s = tree(D, sd, ds); g = gnn_scores(D, ds, sd)
    return W_GNN * g + (1 - W_GNN) * P.rankn(s), dict(tree0=s0, tree_refined=s, gnn=g)     # Eq. (9)


if __name__ == "__main__":
    ds, (lo, hi), out = sys.argv[1], map(int, sys.argv[2].split("-")), sys.argv[3]
    done = set(pd.read_csv(out).query("model == 'ReCoSpec-GAD'").seed) if os.path.exists(out) else set()
    for sd in range(lo, hi + 1):
        if sd in done: continue
        t = time.time(); D = C.prep(data.load(ds, sd)); s, parts = recospec(D, ds, sd)
        os.makedirs(f"{SD}/{ds}", exist_ok=True); os.makedirs(f"{LD}/{ds}", exist_ok=True)
        np.save(f"{SD}/{ds}/ReCoSpec-GAD_{sd}.npy", np.asarray(s, np.float64))                       # metrics are computed from s
        for k, v in parts.items(): np.save(f"{SD}/{ds}/ReCoSpec-GAD_{k}_{sd}.npy", np.asarray(v, np.float64))  # ablation components
        r = dict(dataset=ds, model="ReCoSpec-GAD", seed=sd, time=time.time() - t, epochs=0, **C.evaluate(s, D))
        pd.DataFrame([r]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        print(ds, sd, "ReCoSpec-GAD done", flush=True)
