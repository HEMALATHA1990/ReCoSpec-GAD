"""Data-leakage audit (writes paper/leakage_audit.md).
A1 splits: train/val/test disjoint, stratified (random protocol) or strictly time-ordered (Elliptic).
A2 label context (GNN input of ReCoSpec-GAD) is invariant to permuting all validation+test labels.
A3 end-to-end: test labels are permuted, the models are retrained from scratch, and every score must be bit-identical
   to the reported run (proves that no test label can influence training, early stopping, or model selection).
A4 no single raw feature is a near-copy of the label (max |Spearman rho| with the label on training nodes)."""
import os, sys, numpy as np, torch
from scipy import stats
import data, common as C, label_context as LCm, baselines as B
os.environ.update(CACHE_TAG="_audit", LOG_DIR="audit_tmp/logs", SCORES_DIR="audit_tmp/scores")
import recospec as RS
L = ["# Data-leakage audit\n"]
DSS = ["elliptic_t", "reddit", "tolokers", "questions"]

L.append("## A1 Splits\n\n| data set | seed | n_train | n_val | n_test | disjoint | fraud rate tr / va / te | note |\n|---|---|---|---|---|---|---|---|")
for ds in DSS:
    for sd in range(5):
        D = data.load(ds, sd); tr, va, te, y = D["tr"], D["va"], D["te"], D["y"]
        dis = len(set(tr) & set(va)) + len(set(tr) & set(te)) + len(set(va) & set(te)) == 0
        note = ""
        if ds.endswith("_t"):
            T = np.load(f"{data.ROOT}/{ds}.npz")["time_step"]; note = f"time steps tr {T[tr].min()}-{T[tr].max()}, va {T[va].min()}-{T[va].max()}, te {T[te].min()}-{T[te].max()}"
            assert T[tr].max() < T[va].min() and T[va].max() < T[te].min()
        assert dis
        L.append(f"| {ds} | {sd} | {len(tr)} | {len(va)} | {len(te)} | {dis} | {y[tr].mean():.4f} / {y[va].mean():.4f} / {y[te].mean():.4f} | {note} |")

L.append("\n## A2 Label context invariant to validation/test labels\n")
for ds in DSS:
    D = data.load(ds, 0); a = LCm.label_context(D); D2 = dict(D); y = D["y"].copy()
    ho = np.concatenate([D["va"], D["te"]]); y[ho] = np.random.RandomState(1).permutation(y[ho]); D2["y"] = y
    b = LCm.label_context(D2); L.append(f"- {ds}: max |difference| after permuting {len(ho)} held-out labels = {np.abs(a - b).max():.1e}")
    assert np.abs(a - b).max() == 0

ds_list = sys.argv[1].split(",") if len(sys.argv) > 1 else ["reddit"]
L.append("\n## A3 End-to-end retraining with permuted test labels (scores must be identical to the reported run)\n")
L.append("| data set | seed | model | max abs score difference |\n|---|---|---|---|")
for ds in ds_list:
    sd = 0; D = data.load(ds, sd); y = D["y"].copy(); te = D["te"]
    y[te] = np.random.RandomState(7).permutation(y[te]); y[te] = 1 - y[te]          # scrambled AND flipped test labels
    D["y"] = y; D = C.prep(D)
    out = {}
    for m in ["MLP", "GCN", "FD-GNN"]:
        cls, ex = (B.REF[m], None) if m in B.REF else B.JOURNAL[m]
        torch.manual_seed(sd); np.random.seed(sd); net = cls(D["Xt"].shape[1])
        extra = (lambda mod, DD, o, ex=ex: getattr(mod, ex)(DD, o)) if ex else None
        out[m], _ = C.fit_nn(net, D, sd, lr=0.001 if m == "FD-GNN" else 0.01, extra_loss=extra)
    out["XGB-Graph"] = B.xgb_graph(D, sd)
    s, parts = RS.recospec(D, ds, sd); out["ReCoSpec-GAD"] = s
    for m, v in out.items():
        diff = float(np.abs(np.asarray(v, np.float32) - np.load(f"scores_v3/{ds}/{m}_{sd}.npy")).max())
        L.append(f"| {ds} | {sd} | {m} | {diff:.1e} |")

L.append("\n## A4 Feature-label association on training nodes\n")
for ds in DSS:
    D = data.load(ds, 0); X, y, tr = D["X"], D["y"], D["tr"]
    r = [abs(stats.spearmanr(X[tr, j], y[tr]).correlation) for j in range(X.shape[1]) if X[tr, j].std() > 0]
    L.append(f"- {ds}: max |Spearman rho| between a single feature and the label = {np.nanmax(r):.3f} ({X.shape[1]} features)")
os.makedirs("paper", exist_ok=True); open("paper/leakage_audit.md", "w").write("\n".join(L)); print("\n".join(L))
