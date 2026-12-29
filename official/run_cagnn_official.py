"""Cross-check: the authors' official CAGNN model code trained under our identical v3 protocol (same data, splits,
seeds, standardisation, weighted cross-entropy, validation-AUPRC model selection, metrics). Official hyper-parameters:
2 layers, gcn convolution, convex gate, l2 norm, hidden 64, dropout 0.5, lr 0.01, weight decay 5e-4; graph = row-normalised
adjacency without self-loops (official choice for heterophilous data sets)."""
import sys, os, time, numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, common as C
from cagnn_official_model import CAGNN
class Wrap(nn.Module):
    def __init__(s, D):
        super().__init__(); s.m = CAGNN(D["Amean"], D["Xt"].shape[1], 64, 2, num_layers=2, dropout=0.5, norm_type="l2", conv_type="gcn", gate_type="convex")
    def forward(s, D): return s.m(D["Xt"])
ds, out = sys.argv[1], sys.argv[2]; done = set()
if os.path.exists(out): done = set(pd.read_csv(out).seed)
for sd in range(5):
    if sd in done: continue
    D = C.prep(data.load(ds, sd)); t = time.time()
    torch.manual_seed(sd); np.random.seed(sd); net = Wrap(D)
    os.makedirs(f"logs_cagnn_official/{ds}", exist_ok=True); C.LOG = f"logs_cagnn_official/{ds}/CAGNN-official_seed{sd}.csv"
    s, ep = C.fit_nn(net, D, sd, lr=0.01, wd=5e-4); C.LOG = None
    os.makedirs(f"scores_cagnn_official/{ds}", exist_ok=True); np.save(f"scores_cagnn_official/{ds}/CAGNN-official_{sd}.npy", np.asarray(s, np.float32))
    r = dict(dataset=ds, model="CAGNN-official", seed=sd, time=time.time() - t, epochs=ep, **C.evaluate(s, D))
    pd.DataFrame([r]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
    print(ds, sd, f"AUROC {r['test_AUROC']:.4f} AUPRC {r['test_AUPRC']:.4f}", flush=True)
