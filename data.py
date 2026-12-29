import numpy as np, scipy.sparse as sp
import os
ROOT = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
def load(name, seed):
    d = np.load(f"{ROOT}/{name}.npz"); X = d["node_features"].astype(np.float32); y = d["node_labels"].astype(int)
    e = d["edges"]; n = len(y)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr(); A = ((A + A.T) > 0).astype(np.float32); A.setdiag(0); A.eliminate_zeros()
    if name.endswith("_t"):  # temporal protocol (Weber et al. 2019): train steps 1-29, val 30-34, test 35-49
        T = d["time_step"]; lab = y >= 0
        return dict(X=X, A=A, y=y, tr=np.where(lab & (T <= 29))[0], va=np.where(lab & (T >= 30) & (T <= 34))[0],
                    te=np.where(lab & (T >= 35))[0], name=name)
    rng = np.random.RandomState(seed); idx = {c: rng.permutation(np.where(y == c)[0]) for c in (0, 1)}
    tr, va, te = [], [], []
    for c, ix in idx.items():
        a, b = int(0.4 * len(ix)), int(0.6 * len(ix)); tr += list(ix[:a]); va += list(ix[a:b]); te += list(ix[b:])
    return dict(X=X, A=A, y=y, tr=np.array(tr), va=np.array(va), te=np.array(te), name=name)
if __name__ == "__main__":
    for n in ["reddit", "questions", "tolokers"]:
        D = load(n, 0); h = D["A"].multiply(np.equal.outer(D["y"], D["y"]) if len(D["y"]) < 20000 else 1)
        print(n, D["X"].shape, D["A"].nnz // 2, "anom", D["y"].mean().round(4), "split", len(D["tr"]), len(D["va"]), len(D["te"]))
