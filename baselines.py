"""Baselines: MLP, GCN, GraphSAGE, GAT, XGB-Graph and 7 journal methods, re-implemented from the original papers
(adaptations are described in Section 5.2 of the paper).
All operate on a single-relation graph; multi-relation components reduce to one relation."""
import numpy as np, scipy.sparse as sp, torch, torch.nn as nn, torch.nn.functional as F, torch.utils.checkpoint
import common as C


def mlp(i, h, o, p=0.2):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, o))


# ------------------------------------------------------------------ general-purpose baselines
class MLP(nn.Module):
    def __init__(s, d, h=64): super().__init__(); s.f = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(.2), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2))
    def forward(s, D): return s.f(D["Xt"])


class GCN(nn.Module):
    def __init__(s, d, h=64): super().__init__(); s.l1, s.l2, s.o = nn.Linear(d, h), nn.Linear(h, h), nn.Linear(h, 2)
    def forward(s, D):
        A = D["Asym"]; h = F.relu(torch.sparse.mm(A, s.l1(D["Xt"]))); h = F.dropout(h, .2, s.training)
        return s.o(F.relu(torch.sparse.mm(A, s.l2(h))))


class SAGE(nn.Module):
    def __init__(s, d, h=64): super().__init__(); s.s1, s.n1, s.s2, s.n2, s.o = nn.Linear(d, h), nn.Linear(d, h), nn.Linear(h, h), nn.Linear(h, h), nn.Linear(h, 2)
    def forward(s, D):
        A, X = D["Amean"], D["Xt"]; h = F.relu(s.s1(X) + s.n1(torch.sparse.mm(A, X))); h = F.dropout(h, .2, s.training)
        return s.o(F.relu(s.s2(h) + s.n2(torch.sparse.mm(A, h))))


def edge_softmax(e, dst, n):
    ex = torch.exp(e - e.detach().max()); den = torch.zeros(n).index_add_(0, dst, ex); return ex / (den[dst] + 1e-12)


class GAT(nn.Module):
    def __init__(s, d, h=64): super().__init__(); s.W1, s.W2 = nn.Linear(d, h, bias=False), nn.Linear(h, h, bias=False); s.a = nn.ParameterList([nn.Parameter(torch.randn(2 * h) * .1) for _ in range(2)]); s.o = nn.Linear(h, 2)
    def layer(s, D, h, W, a):
        n = h.shape[0]; src = torch.cat([D["src"], torch.arange(n)]); dst = torch.cat([D["dst"], torch.arange(n)])
        z = W(h); e = F.leaky_relu((torch.cat([z[src], z[dst]], 1) * a).sum(1), .2); al = edge_softmax(e, dst, n)
        return F.elu(torch.zeros_like(z).index_add_(0, dst, al[:, None] * z[src]))
    def forward(s, D):
        h = s.layer(D, D["Xt"], s.W1, s.a[0]); h = F.dropout(h, .2, s.training); return s.o(s.layer(D, h, s.W2, s.a[1]))


def xgb_graph(D, seed):
    """GADBench XGB-Graph: XGBoost on [x, mean/max of 1- and 2-hop neighbour features]."""
    import xgboost as xgb
    X = D["X"]; A = D["A"].tocsr(); Am = C.row_norm(A); feats = [X]; H = X
    for _ in range(2):
        mean = Am @ H; mx = np.zeros_like(H)
        for i in range(A.shape[0]):
            nb = A.indices[A.indptr[i]:A.indptr[i + 1]]
            if len(nb): mx[i] = H[nb].max(0)
        feats += [mean, mx]; H = mean
    F_ = np.hstack(feats); y = D["y"]
    m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.9, colsample_bytree=0.8, random_state=seed,
                          eval_metric="aucpr", n_jobs=1, early_stopping_rounds=30)
    m.fit(F_[D["tr"]], y[D["tr"]], eval_set=[(F_[D["va"]], y[D["va"]])], verbose=False)
    return m.predict_proba(F_)[:, 1]


# ------------------------------------------------------------------ FD-GNN (BDMA 2026)
class FDGNN(nn.Module):
    """feature amplification; decomposition into natural (top-k dims) and neighbourhood parts with prototype and
    neighbour-consistency constraints; difference + neighbour aggregation; concatenation of layer outputs."""
    def __init__(s, d, h=64, topk=18):
        super().__init__(); s.amp = nn.Linear(d, h); s.k = topk; s.agg = nn.Linear(3 * h, h); s.o = nn.Linear(2 * h, 2)
        s.register_buffer("proto", torch.zeros(2, topk))
    def forward(s, D):
        h0 = F.relu(s.amp(D["Xt"])); src, dst = D["src"], D["dst"]; n = h0.shape[0]
        diff = torch.zeros_like(h0).index_add_(0, dst, h0[dst] - h0[src]); nbr = torch.sparse.mm(D["Amean"], h0)
        deg = torch.zeros(n).index_add_(0, dst, torch.ones(len(dst))).clamp(min=1)[:, None]
        h1 = F.relu(s.agg(torch.cat([h0, diff / deg, nbr], 1)))
        return s.o(F.dropout(torch.cat([h0, h1], 1), .2, s.training)), h0
    def constraint(s, D, out):
        h0 = out[1]; nat = F.softmax(h0[:, :s.k], 1); sur = F.softmax(h0[:, s.k:], 1); tr = torch.tensor(D["tr"]); y = D["yt"][tr]
        with torch.no_grad():
            for c in (0, 1):
                m = nat[tr][y == c]
                if len(m): s.proto[c] = 0.9 * s.proto[c] + 0.1 * m.mean(0) if s.proto[c].sum() > 0 else m.mean(0)
        P = (s.proto + 1e-8) / (s.proto + 1e-8).sum(1, keepdim=True)
        kl = lambda p, q: (p * (torch.log(p + 1e-8) - torch.log(q + 1e-8))).sum(-1)
        Lnat = (kl(nat[tr], P[y]) - kl(nat[tr], P[1 - y])).mean()
        e = torch.randint(0, len(D["src"]), (min(20000, len(D["src"])),)); neg = torch.randint(0, h0.shape[0], (len(e),))
        Lsur = kl(sur[D["src"][e]], sur[D["dst"][e]]).mean() - kl(sur[D["src"][e]], sur[neg]).mean()
        return 0.1 * torch.exp((Lnat + Lsur).clamp(max=5))


# ------------------------------------------------------------------ SCSE-GFD (Symmetry 2025)
class SCSE(nn.Module):
    """adaptive polynomial spectral filter (learnable theta_k on the normalised Laplacian), input skip connections in
    every layer and at the output, relation-aware edge scorer trained with an auxiliary edge loss (gamma = 0.5)."""
    def __init__(s, d, h=64, K=3, L=2):
        super().__init__(); s.inp = nn.Linear(d, h); s.th = nn.Parameter(torch.ones(L, K + 1) / (K + 1)); s.W = nn.ModuleList([nn.Linear(h, h) for _ in range(L)])
        s.K, s.L = K, L; s.edge = nn.Linear(3 * h, 1); s.o = nn.Linear(h, 2)
    def forward(s, D):
        x0 = s.inp(D["Xt"]); h = x0
        for l in range(s.L):
            t, acc = h, s.th[l, 0] * h
            for k in range(1, s.K + 1):
                t = t - torch.sparse.mm(D["Asym"], t); acc = acc + s.th[l, k] * t      # L t = (I - A_sym) t
            h = F.relu(s.W[l](acc)) + x0; h = F.dropout(h, .2, s.training)
        h = h + x0; return s.o(h), h
    def edge_loss(s, D, out):
        h = out[1]; tr = set(D["tr"].tolist()); e = torch.randint(0, len(D["src"]), (min(20000, len(D["src"])),))
        u, v = D["src"][e], D["dst"][e]; m = torch.tensor([int(a) in tr and int(b) in tr for a, b in zip(u, v)])
        if m.sum() == 0: return 0
        u, v = u[m], v[m]; tgt = (D["yt"][u] == D["yt"][v]).float()
        sc = s.edge(torch.cat([h[u], h[v], (h[u] - h[v]).abs()], 1)).squeeze(-1)
        return 0.5 * F.binary_cross_entropy_with_logits(sc, tgt)


# ------------------------------------------------------------------ CAGNN (TNNLS 2024)
class CAGNN(nn.Module):
    """conv-agnostic framework: each node's representation is decoupled into a discriminative part (MLP) and an
    aggregation part (GNN); a learned node-wise gate (neighbour effect) mixes them."""
    def __init__(s, d, h=64): super().__init__(); s.dis = mlp(d, h, h); s.agg = GCN(d, h); s.agg.o = nn.Identity(); s.g = nn.Linear(2 * h, 1); s.o = nn.Linear(h, 2)
    def forward(s, D):
        a, b = F.relu(s.dis(D["Xt"])), s.agg(D); g = torch.sigmoid(s.g(torch.cat([a, b], 1))); return s.o(g * a + (1 - g) * b)


# ------------------------------------------------------------------ NFGNN (TPAMI 2024)
class NFGNN(nn.Module):
    """node-oriented spectral filtering: polynomial filter with node-specific coefficients generated from each node's
    representation (generalised from a global filter to a node-wise one)."""
    def __init__(s, d, h=64, K=4): super().__init__(); s.f = mlp(d, h, h); s.c = nn.Linear(h, K + 1); s.K = K; s.o = nn.Linear(h, 2)
    def forward(s, D):
        h = F.relu(s.f(D["Xt"])); th = torch.tanh(s.c(h)); acc, t = th[:, :1] * h, h
        for k in range(1, s.K + 1): t = torch.sparse.mm(D["Asym"], t); acc = acc + th[:, k:k + 1] * t
        return s.o(F.dropout(acc, .2, s.training))


# ------------------------------------------------------------------ DHGR (TKDE 2024)
class DHGR(nn.Module):
    """graph rewiring for heterophily: edges are added between nodes with similar (feature + neighbour-label-distribution)
    profiles and the most dissimilar existing edges are removed; a GCN runs on the rewired graph."""
    def __init__(s, d, h=64, k=5): super().__init__(); s.g = GCN(d, h); s.k = k
    def forward(s, D):
        if "A_dhgr" not in D:
            from sklearn.neighbors import NearestNeighbors
            y = D["y"].astype(float).copy(); lab = np.zeros((len(y), 2)); tr = D["tr"]; lab[tr, y[tr].astype(int)] = 1
            nd = C.row_norm(D["A"]) @ lab; Z = np.c_[D["Xt"].numpy() / np.sqrt(D["Xt"].shape[1]), nd]
            nb = NearestNeighbors(n_neighbors=s.k + 1).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
            n = len(y); add = sp.csr_matrix((np.ones(n * s.k), (np.repeat(np.arange(n), s.k), nb.ravel())), shape=(n, n))
            A = sp.coo_matrix(D["A"]); sim = (Z[A.row] * Z[A.col]).sum(1) / (np.linalg.norm(Z[A.row], axis=1) * np.linalg.norm(Z[A.col], axis=1) + 1e-8)
            keep = sim > np.quantile(sim, 0.2); A2 = sp.csr_matrix((np.ones(keep.sum()), (A.row[keep], A.col[keep])), shape=(n, n))
            A2 = ((A2 + add + add.T) > 0).astype(np.float32); D["A_dhgr"] = C.to_t(C.sym_norm(A2))
        D2 = dict(D); D2["Asym"] = D["A_dhgr"]; return s.g(D2)


# ------------------------------------------------------------------ NLGNN (TPAMI 2022)
class NLGNN(nn.Module):
    """non-local aggregation: a local encoder (MLP) gives node embeddings, an attention score sorts all nodes into a
    1-D sequence, and a 1-D convolution over the sorted sequence aggregates distant but similar nodes."""
    def __init__(s, d, h=64, ks=5): super().__init__(); s.enc = mlp(d, h, h); s.att = nn.Linear(h, 1); s.conv = nn.Conv1d(h, h, ks, padding=ks // 2); s.o = nn.Linear(2 * h, 2)
    def forward(s, D):
        z = F.relu(s.enc(D["Xt"])); a = s.att(z).squeeze(-1); order = torch.argsort(a)
        zs = (z * torch.sigmoid(a)[:, None])[order].t()[None]; c = F.relu(s.conv(zs))[0].t(); back = torch.empty_like(c); back[order] = c
        return s.o(F.dropout(torch.cat([z, back], 1), .2, s.training))


# ------------------------------------------------------------------ SNGNN (Information Sciences 2023)
class SNGNN(nn.Module):
    """similarity-navigated aggregation: neighbours from the input graph and from a feature-similarity (kNN) graph,
    each weighted by learned similarity, aggregated in separate channels and combined."""
    def __init__(s, d, h=64, k=10): super().__init__(); s.enc = nn.Linear(d, h); s.k = k; s.c1, s.c2 = nn.Linear(h, h), nn.Linear(h, h); s.o = nn.Linear(3 * h, 2)
    def forward(s, D):
        if "knn" not in D:
            from sklearn.neighbors import NearestNeighbors
            X = D["Xt"].numpy(); s.k = s.k if len(X) < 100000 else 5  # memory: k=5 on >100k-node graphs (Elliptic), documented
            nb = NearestNeighbors(n_neighbors=s.k + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]
            D["knn"] = (torch.arange(len(X)).repeat_interleave(s.k), torch.tensor(nb.ravel()))
        z = F.relu(s.enc(D["Xt"])); n = z.shape[0]
        def agg(src, dst, lin):
            w = F.cosine_similarity(z[src], z[dst]); al = edge_softmax(w * 5, dst, n)
            return F.relu(lin(torch.zeros_like(z).index_add_(0, dst, al[:, None] * z[src])))
        g = agg(D["src"], D["dst"], s.c1); kn = agg(D["knn"][1], D["knn"][0], s.c2)
        return s.o(F.dropout(torch.cat([z, g, kn], 1), .2, s.training))


REF = {"MLP": MLP, "GCN": GCN, "GAT": GAT, "GraphSAGE": SAGE}
JOURNAL = {"FD-GNN": (FDGNN, "constraint"), "SCSE-GFD": (SCSE, "edge_loss"), 
           "CAGNN": (CAGNN, None), "NFGNN": (NFGNN, None), "DHGR": (DHGR, None), "NLGNN": (NLGNN, None), "SNGNN": (SNGNN, None)}
