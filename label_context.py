"""Leak-free training-label context (Eq. 5). The two-hop aggregate excludes walks that return to the node itself
(i -> j -> i), so a training node's own label never appears in its own input."""
import numpy as np
import common as C


def _L(D):
    """Y: one-hot of (fraudulent training node, legitimate training node, neither)."""
    y = D["y"]; n = len(y); tr = D["tr"]; L = np.zeros((n, 3), np.float32); L[tr, y[tr]] = 1; L[:, 2] = 1 - L[:, :2].sum(1)
    return L


def label_context(D):
    A = D["A"].tocsr(); Am = C.row_norm(A); L = _L(D)
    h1 = Am @ L                                                          # L(1) = A_bar Y
    back = np.asarray(Am.multiply(Am.T).sum(1)).ravel()[:, None]         # rho_i: weight of i -> j -> i walks
    h2 = Am @ h1 - back * L                                              # L(2) = A_bar L(1) - diag(rho) Y
    return np.hstack([h1, h2]).astype(np.float32)


if __name__ == "__main__":  # self-check: a node's own label must not change its own features
    import data
    D = C.prep(data.load("tolokers", 0)); i = D["tr"][0]
    a = label_context(D)[i].copy(); y0 = D["y"][i]; D["y"] = D["y"].copy(); D["y"][i] = 1 - y0
    b = label_context(D)[i]; print("own-label effect on own features (should be ~0):", float(np.abs(a - b).max()))
