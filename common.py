"""Shared training / evaluation for graph fraud detection (see PROTOCOL.md)."""
import numpy as np, scipy.sparse as sp, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, recall_score

torch.set_num_threads(1)


def to_t(M):
    M = sp.coo_matrix(M); i = torch.tensor(np.vstack([M.row, M.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(i, torch.tensor(M.data, dtype=torch.float32), M.shape).coalesce()


def sym_norm(A, self_loop=True):
    A = A + sp.eye(A.shape[0]) if self_loop else A
    d = np.asarray(A.sum(1)).ravel(); d[d == 0] = 1; d = d ** -0.5
    return sp.diags(d) @ A @ sp.diags(d)


def row_norm(A):
    d = np.asarray(A.sum(1)).ravel(); d[d == 0] = 1; return sp.diags(1 / d) @ A


def prep(D):
    X = D["X"].copy(); mu, sd = X[D["tr"]].mean(0), X[D["tr"]].std(0) + 1e-6
    D["Xt"] = torch.tensor((X - mu) / sd, dtype=torch.float32)
    D["yt"] = torch.tensor(D["y"]); D["Asym"] = to_t(sym_norm(D["A"])); D["Amean"] = to_t(row_norm(D["A"]))
    A = sp.coo_matrix(D["A"]); D["src"], D["dst"] = torch.tensor(A.row, dtype=torch.long), torch.tensor(A.col, dtype=torch.long)
    return D


def metrics(score, y, idx, thr):
    s, t = score[idx], y[idx]; pred = (s >= thr).astype(int); K = int(t.sum())
    top = np.argsort(-s)[:K]
    rec_pos = recall_score(t, pred, pos_label=1, zero_division=0); rec_neg = recall_score(t, pred, pos_label=0, zero_division=0)
    return dict(AUROC=roc_auc_score(t, s), AUPRC=average_precision_score(t, s), RecK=t[top].mean(),
                F1macro=f1_score(t, pred, average="macro"), Gmean=float(np.sqrt(rec_pos * rec_neg)))


def best_threshold(score, y, idx):
    s, t = score[idx], y[idx]; best, bt = -1, 0.5
    for q in np.unique(np.quantile(s, np.linspace(0.5, 0.999, 120))):
        f = f1_score(t, (s >= q).astype(int), average="macro")
        if f > best: best, bt = f, q
    return bt


LOG = None   # if set to a path, fit_nn writes one row per epoch (verification log; does not affect training)


def fit_nn(model, D, seed, lr=0.01, wd=5e-4, epochs=300, patience=50, extra_loss=None, pos_weight=True):
    """full-batch training, weighted CE for imbalance, model selection by validation AUPRC."""
    torch.manual_seed(seed); np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    y = D["yt"]; tr = torch.tensor(D["tr"]); yn = D["y"]
    w = torch.tensor([1.0, float((yn[D["tr"]] == 0).sum() / max((yn[D["tr"]] == 1).sum(), 1))], dtype=torch.float32) if pos_weight else None
    best, bad, state = -1, 0, None; rows = []
    for ep in range(epochs):
        model.train(); opt.zero_grad(); out = model(D)
        logit = out[0] if isinstance(out, tuple) else out
        loss = F.cross_entropy(logit[tr], y[tr], weight=w)
        if extra_loss is not None: loss = loss + extra_loss(model, D, out)
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            o = model(D); lg = o[0] if isinstance(o, tuple) else o
            s = F.softmax(lg, -1)[:, 1].numpy()
        v = average_precision_score(yn[D["va"]], s[D["va"]])
        with torch.no_grad(): vl = float(F.cross_entropy(lg[torch.tensor(D["va"])], y[torch.tensor(D["va"])], weight=w))
        rows.append((ep, float(loss), vl, v))
        if v > best + 1e-6: best, bad, state, sbest = v, 0, {k: x.clone() for k, x in model.state_dict().items()}, s
        else:
            bad += 1
            if bad >= patience and ep >= 100: break
    if LOG:
        import os; os.makedirs(os.path.dirname(LOG), exist_ok=True); b = max(rows, key=lambda r: r[3])[0]
        with open(LOG, "w") as f:
            f.write("epoch,train_loss,val_loss,val_auprc,selected\n")
            for e, tl, vl_, va in rows: f.write(f"{e},{tl:.6f},{vl_:.6f},{va:.6f},{int(e == b)}\n")
    return sbest, ep


def best_threshold_gmean(score, y, idx):
    """validation-optimal threshold for G-mean (searched over the full score range)."""
    s, t = score[idx], y[idx]; best, bt = -1, 0.5
    for q in np.unique(np.quantile(s, np.linspace(0.0, 0.999, 200))):
        p = (s >= q).astype(int); g = np.sqrt(recall_score(t, p, pos_label=1, zero_division=0) * recall_score(t, p, pos_label=0, zero_division=0))
        if g > best: best, bt = g, q
    return bt


def evaluate(score, D):
    thr = best_threshold(score, D["y"], D["va"]); thg = best_threshold_gmean(score, D["y"], D["va"])
    out = dict(**{f"test_{k}": v for k, v in metrics(score, D["y"], D["te"], thr).items()},
               **{f"val_{k}": v for k, v in metrics(score, D["y"], D["va"], thr).items()})
    out["test_GmeanOwn"] = metrics(score, D["y"], D["te"], thg)["Gmean"]; out["val_GmeanOwn"] = metrics(score, D["y"], D["va"], thg)["Gmean"]
    return out
