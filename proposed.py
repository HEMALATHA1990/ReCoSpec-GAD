"""Multi-band spectral gated GNN (MBGate, Eqs. 6-7), pairwise ranking loss (Eq. 8), neighbourhood features (Eq. 1)
and rank normalisation used by ReCoSpec-GAD."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import common as C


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
