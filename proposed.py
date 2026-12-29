"""Proposed model (development). Multi-band spectral encoder with ego/neighbour/difference channels and a node-wise
band gate, ranking-aware loss, and a validation-weighted boosted hybrid on neighbourhood statistics + GNN embeddings."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import common as C, baselines as B


class MBGate(nn.Module):
    def __init__(s, d, h=64, K=2, p=0.2):
        super().__init__(); s.inp = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h)); s.K = K; s.p = p
        nb = 2 * K + 2                                   # ego, K low-pass, K high-pass, ego-minus-neighbour
        s.band = nn.ModuleList([nn.Linear(h, h) for _ in range(nb)]); s.gate = nn.Linear(nb * h, nb); s.o = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2))
    def bands(s, D, h):
        out = [h]; lo = h; hi = h
        for _ in range(s.K):
            lo = torch.sparse.mm(D["Asym"], lo); out.append(lo)
            hi = hi - torch.sparse.mm(D["Asym"], hi); out.append(hi)
        out.append(h - torch.sparse.mm(D["Amean"], h)); return out
    def forward(s, D):
        h = F.relu(s.inp(D["Xt"])); bs = [F.relu(l(b)) for l, b in zip(s.band, s.bands(D, h))]
        g = F.softmax(s.gate(torch.cat(bs, 1)), 1); z = sum(g[:, i:i + 1] * b for i, b in enumerate(bs))
        z = F.dropout(z, s.p, s.training); return s.o(z), z


def rank_loss(lam=1.0, m=4096):
    def f(model, D, out):
        lg = out[0]; s = lg[:, 1] - lg[:, 0]; tr = D["tr"]; y = D["y"][tr]
        pos = torch.tensor(tr[y == 1]); neg = torch.tensor(tr[y == 0])
        if len(pos) == 0: return 0
        i = pos[torch.randint(0, len(pos), (m,))]; j = neg[torch.randint(0, len(neg), (m,))]
        return lam * F.softplus(-(s[i] - s[j])).mean()
    return f


def neigh_feats(D):
    if "nf" in D: return D["nf"]
    X = D["X"]; A = D["A"].tocsr(); Am = C.row_norm(A); feats = [X]; H = X
    for _ in range(2):
        mean = Am @ H; mx = np.zeros_like(H)
        for i in range(A.shape[0]):
            nb = A.indices[A.indptr[i]:A.indptr[i + 1]]
            if len(nb): mx[i] = H[nb].max(0)
        feats += [mean, mx, X - mean]; H = mean
    deg = np.asarray(A.sum(1)).ravel()[:, None]; D["nf"] = np.hstack(feats + [np.log1p(deg)]).astype(np.float32); return D["nf"]


def rankn(s):
    from scipy.stats import rankdata
    return rankdata(s) / len(s)


def fit(D, seed, variant):
    torch.manual_seed(seed); net = MBGate(D["Xt"].shape[1]); ex = rank_loss(variant.get("rank", 1.0)) if variant.get("rank", 1.0) > 0 else None
    s_gnn, _ = C.fit_nn(net, D, seed, lr=variant.get("lr", 0.01), extra_loss=ex)
    if not variant.get("hybrid", True): return s_gnn
    net.eval()
    with torch.no_grad(): z = net(D)[1].numpy()
    import xgboost as xgb
    Fx = np.hstack([neigh_feats(D), z]); y = D["y"]
    m = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.9, colsample_bytree=0.7, random_state=seed,
                          eval_metric="aucpr", n_jobs=1, early_stopping_rounds=40, scale_pos_weight=float((y[D["tr"]] == 0).sum() / max(1, (y[D["tr"]] == 1).sum())))
    m.fit(Fx[D["tr"]], y[D["tr"]], eval_set=[(Fx[D["va"]], y[D["va"]])], verbose=False); s_xgb = m.predict_proba(Fx)[:, 1]
    from sklearn.metrics import average_precision_score as ap
    r1, r2 = rankn(s_gnn), rankn(s_xgb); best, bw = -1, 0.5
    for w in np.linspace(0, 1, 11):
        v = ap(y[D["va"]], (w * r1 + (1 - w) * r2)[D["va"]])
        if v > best: best, bw = v, w
    return bw * r1 + (1 - bw) * r2


def label_context(D, hops=2):
    """fraction of known (training) fraudsters / normals among 1- and 2-hop neighbours; training nodes' own labels
    are hidden from themselves (leave-one-out) to avoid leakage."""
    import scipy.sparse as sp
    y = D["y"]; n = len(y); tr = D["tr"]; L = np.zeros((n, 3), np.float32); L[tr, y[tr]] = 1; L[:, 2] = 1 - L[:, :2].sum(1)
    A = D["A"].tocsr(); Am = C.row_norm(A); feats = []; H = L
    for _ in range(hops):
        H = Am @ H; feats.append(H)
    return np.hstack(feats).astype(np.float32)


def fit2(D, seed, variant):
    import torch
    Lc = label_context(D); D2 = dict(D)
    if variant.get("lc", True):
        D2["Xt"] = torch.cat([D["Xt"], torch.tensor((Lc - Lc[D["tr"]].mean(0)) / (Lc[D["tr"]].std(0) + 1e-6))], 1)
    scores = []
    for r in range(variant.get("ens", 1)):
        torch.manual_seed(seed * 100 + r); net = MBGate(D2["Xt"].shape[1]); s, _ = C.fit_nn(net, D2, seed * 100 + r, extra_loss=rank_loss(1.0)); scores.append(rankn(s))
    s_gnn = np.mean(scores, 0)
    if not variant.get("hybrid", False): return s_gnn
    import xgboost as xgb
    Fx = np.hstack([neigh_feats(D), Lc]); y = D["y"]
    m = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.9, colsample_bytree=0.7, random_state=seed,
                          eval_metric="aucpr", n_jobs=1, early_stopping_rounds=40)
    m.fit(Fx[D["tr"]], y[D["tr"]], eval_set=[(Fx[D["va"]], y[D["va"]])], verbose=False)
    return 0.5 * s_gnn + 0.5 * rankn(m.predict_proba(Fx)[:, 1])


def fit3(D, seed, variant):
    """GNN ensemble (with label context) -> embeddings; boosted trees on [neighbourhood stats, label context,
    mean GNN embedding]; validation-weighted rank blend."""
    import torch, xgboost as xgb
    from sklearn.metrics import average_precision_score as ap
    Lc = label_context(D); D2 = dict(D)
    D2["Xt"] = torch.cat([D["Xt"], torch.tensor((Lc - Lc[D["tr"]].mean(0)) / (Lc[D["tr"]].std(0) + 1e-6))], 1)
    scores, embs = [], []
    for r in range(variant.get("ens", 5)):
        torch.manual_seed(seed * 100 + r); net = MBGate(D2["Xt"].shape[1]); s, _ = C.fit_nn(net, D2, seed * 100 + r, extra_loss=rank_loss(1.0)); scores.append(rankn(s))
        net.eval()
        with torch.no_grad(): embs.append(net(D2)[1].numpy())
    s_gnn = np.mean(scores, 0); Z = np.mean(embs, 0); y = D["y"]
    Fx = np.hstack([neigh_feats(D), Lc, Z])
    m = xgb.XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.03, subsample=0.9, colsample_bytree=0.6, min_child_weight=2,
                          random_state=seed, eval_metric="aucpr", n_jobs=1, early_stopping_rounds=60)
    m.fit(Fx[D["tr"]], y[D["tr"]], eval_set=[(Fx[D["va"]], y[D["va"]])], verbose=False); s_t = rankn(m.predict_proba(Fx)[:, 1])
    if variant.get("mode") == "tree": return s_t
    best, bw = -1, 0.5
    for w in np.linspace(0, 1, 11):
        v = ap(y[D["va"]], (w * s_gnn + (1 - w) * s_t)[D["va"]])
        if v > best: best, bw = v, w
    return bw * s_gnn + (1 - bw) * s_t
