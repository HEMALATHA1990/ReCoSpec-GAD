"""Leak-free training-label context: 2-hop aggregates exclude walks that return to the node itself
(i -> j -> i), so a training node's own label never appears in its own features."""
import numpy as np
import common as C

def _L(D):
    y = D["y"]; n = len(y); tr = D["tr"]; L = np.zeros((n, 3), np.float32); L[tr, y[tr]] = 1; L[:, 2] = 1 - L[:, :2].sum(1)
    return L

def label_context(D):
    A = D["A"].tocsr(); Am = C.row_norm(A); L = _L(D)
    h1 = Am @ L
    back = np.asarray(Am.multiply(Am.T).sum(1)).ravel()[:, None]      # weight of i->j->i walks
    h2 = Am @ h1 - back * L
    return np.hstack([h1, h2]).astype(np.float32)

def label_counts(D):
    A = D["A"].tocsr(); L = _L(D)[:, :2]; deg = np.asarray(A.sum(1)).ravel()[:, None]
    h1 = A @ L; h2 = A @ h1 - deg * L                                   # remove i->j->i walks
    return np.hstack([h1, h2, np.log1p(h1), h1 / (deg + 1), deg]).astype(np.float32)

if __name__ == "__main__":  # self-check: own label must not influence own features
    import data
    D = C.prep(data.load("tolokers", 0)); i = D["tr"][0]
    a = label_context(D)[i].copy(); y0 = D["y"][i]; D["y"] = D["y"].copy(); D["y"][i] = 1 - y0
    b = label_context(D)[i]; print("own-label effect on own features (should be ~0):", float(np.abs(a - b).max()))
