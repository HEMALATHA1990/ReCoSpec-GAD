import sys, os, time, numpy as np, pandas as pd, torch
import data, common as C, baselines as B
def run(ds, models, seeds, out):
    """Train and evaluate the baselines; the scores of every run are saved for re-scoring and significance tests."""
    done = set()
    if os.path.exists(out): d = pd.read_csv(out); done = set(zip(d.model, d.seed))
    for sd in seeds:
        D = C.prep(data.load(ds, sd))
        for m in models:
            if (m, sd) in done: continue
            t = time.time()
            if m == "XGB-Graph": s = B.xgb_graph(D, sd); ep = 0
            else:
                cls, ex = (B.REF[m], None) if m in B.REF else B.JOURNAL[m]
                torch.manual_seed(sd); np.random.seed(sd); net = cls(D["Xt"].shape[1]);  # seed before initialisation
                extra = (lambda mod, DD, o, ex=ex: getattr(mod, ex)(DD, o)) if ex else None
                lr = 0.001 if m == "FD-GNN" else 0.01
                if m == "GAT" and os.environ.get("GAT_LR"): lr = float(os.environ["GAT_LR"])   # validation-selected lr (Elliptic only, see PROTOCOL.md)
                LD = os.environ.get("LOG_DIR", "logs"); os.makedirs(f"{LD}/{ds}", exist_ok=True); C.LOG = f"{LD}/{ds}/{m}_seed{sd}.csv"
                s, ep = C.fit_nn(net, D, sd, lr=lr, extra_loss=extra)
                C.LOG = None
            r = dict(dataset=ds, model=m, seed=sd, time=time.time() - t, epochs=ep, **C.evaluate(s, D))
            SD = os.environ.get("SCORES_DIR", "scores"); os.makedirs(f"{SD}/{ds}", exist_ok=True); np.save(f"{SD}/{ds}/{m}_{sd}.npy", np.asarray(s, np.float32))
            pd.DataFrame([r]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            print(ds, sd, f"{m:10s} AUROC {r['test_AUROC']:.4f} AUPRC {r['test_AUPRC']:.4f} F1 {r['test_F1macro']:.4f} ({r['time']:.0f}s)", flush=True)
if __name__ == "__main__":
    ds = sys.argv[1]; models = sys.argv[2].split(","); lo, hi = map(int, sys.argv[3].split("-"))
    run(ds, models, range(lo, hi + 1), sys.argv[4])
