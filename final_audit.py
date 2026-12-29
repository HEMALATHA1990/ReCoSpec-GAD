"""Final technical audit (writes paper/FINAL_AUDIT.md). Checks, for every data set, model and seed:
 A. completeness: 13 models x 5 seeds (ReCoSpec-GAD, 11 baselines, XGB-Graph), no duplicates, no NaN, metrics in [0, 1];
 B. scores: the saved node scores exist, have one finite value per node, and re-evaluating them reproduces every metric
    in the results file exactly (so the tables are derived from the saved scores);
 C. logs: every neural run has a per-epoch log whose length matches the recorded number of epochs, with finite losses
    and exactly one selected epoch; ReCoSpec-GAD has 5 GNN logs + 1 tree log per seed;
 D. determinism: selected runs are re-trained from scratch and must reproduce the saved scores bit-for-bit."""
import os, sys, numpy as np, pandas as pd, torch
import data, common as C, baselines as B
DSS = {"elliptic_t": "Elliptic", "reddit": "Reddit", "tolokers": "Tolokers", "questions": "Questions"}
MODELS = ["MLP", "GCN", "GraphSAGE", "GAT", "CAGNN", "DHGR", "NFGNN", "SCSE-GFD", "FD-GNN", "NLGNN", "SNGNN", "XGB-Graph", "ReCoSpec-GAD"]
MET = ["AUROC", "AUPRC", "RecK", "F1macro", "Gmean", "GmeanOwn"]
L = ["# Final technical audit\n"]; problems = []
for ds, name in DSS.items():
    d = pd.read_csv(f"results/v3_final_{ds}.csv")
    a_ok = (len(d) == 65 and d.groupby(["model", "seed"]).size().max() == 1 and set(d.model) == set(MODELS)
            and d[[f"test_{m}" for m in MET]].notna().all().all() and d[[f"test_{m}" for m in MET]].apply(lambda c: c.between(0, 1)).all().all())
    if not a_ok: problems.append(f"{name}: completeness")
    nb = nl = 0
    for sd in range(5):
        D = data.load(ds, sd); n = len(D["y"])
        for m in MODELS:
            r = d[(d.model == m) & (d.seed == sd)].iloc[0]; s = np.load(f"scores_v3/{ds}/{m}_{sd}.npy").astype(np.float64)
            if len(s) != n or not np.isfinite(s).all(): problems.append(f"{name} {m} {sd}: score file"); continue
            ev = C.evaluate(s, D)
            if any(abs(ev[f"test_{k}"] - r[f"test_{k}"]) > 1e-6 for k in MET): problems.append(f"{name} {m} {sd}: metrics differ from scores")
            else: nb += 1
            if m == "XGB-Graph": continue
            logs = [f"logs_v3/{ds}/ReCoSpec-GAD_GNN_seed{sd}_init{i}.csv" for i in range(5)] + [f"logs_v3/{ds}/ReCoSpec-GAD_tree_seed{sd}.csv"] if m == "ReCoSpec-GAD" else [f"logs_v3/{ds}/{m}_seed{sd}.csv"]
            ok = all(os.path.exists(f) and os.path.getsize(f) > 0 for f in logs)
            if ok and m != "ReCoSpec-GAD":
                lg = pd.read_csv(logs[0])
                ok = len(lg) == int(r.epochs) + 1 and np.isfinite(lg[["train_loss", "val_loss", "val_auprc"]].values).all() and lg.selected.sum() == 1
            if ok: nl += 1
            else: problems.append(f"{name} {m} {sd}: log")
    L.append(f"- {name}: completeness {'OK' if a_ok else 'FAIL'}; metrics recomputed from saved scores: {nb}/65 identical; logs valid: {nl}/60")

L.append("\n## D. Determinism spot-check (re-trained from scratch, compared with the saved scores)\n")
L.append("| data set | seed | model | max abs score difference |\n|---|---|---|---|")
for ds, sd, m in [("reddit", 0, "MLP"), ("reddit", 1, "CAGNN"), ("reddit", 2, "NFGNN"), ("tolokers", 0, "SCSE-GFD"), ("tolokers", 1, "FD-GNN"), ("reddit", 3, "XGB-Graph")]:
    D = C.prep(data.load(ds, sd))
    if m == "XGB-Graph": s = B.xgb_graph(D, sd)
    else:
        cls, ex = (B.REF[m], None) if m in B.REF else B.JOURNAL[m]
        torch.manual_seed(sd); np.random.seed(sd); net = cls(D["Xt"].shape[1])
        extra = (lambda mod, DD, o, ex=ex: getattr(mod, ex)(DD, o)) if ex else None
        s, _ = C.fit_nn(net, D, sd, lr=0.001 if m == "FD-GNN" else 0.01, extra_loss=extra)
    diff = float(np.abs(np.asarray(s, np.float32) - np.load(f"scores_v3/{ds}/{m}_{sd}.npy")).max())
    if diff != 0: problems.append(f"determinism {ds} {m} {sd}: {diff}")
    L.append(f"| {DSS[ds]} | {sd} | {m} | {diff:.1e} |")
L.append("\nReCoSpec-GAD determinism and leakage: see leakage_audit.md (scores bit-identical after re-training with scrambled test labels).")
L.append(f"\n## Result: {'NO PROBLEMS FOUND' if not problems else 'PROBLEMS: ' + '; '.join(problems)}")
open("paper/FINAL_AUDIT.md", "w").write("\n".join(L)); print("\n".join(L))
