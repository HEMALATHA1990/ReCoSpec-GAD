"""Convert the Kaggle Elliptic Data Set (Weber et al., KDD-W 2019) to the project's npz format.
All 203,769 transactions and 234,355 edges are kept as the graph; labels: illicit = 1, licit = 0, unknown = -1.
Unknown nodes take part in message passing but never appear in train/val/test (data.load splits classes 0 and 1 only),
as in GADBench. Features: the 165 transaction features (txId and time step dropped)."""
import sys, os, zipfile, numpy as np, pandas as pd

def find(names, key):
    return [n for n in names if n.endswith(key)][0]

src = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "data/elliptic_t.npz"
z = zipfile.ZipFile(src); names = z.namelist()
feat = pd.read_csv(z.open(find(names, "elliptic_txs_features.csv")), header=None)
cls = pd.read_csv(z.open(find(names, "elliptic_txs_classes.csv")))
edg = pd.read_csv(z.open(find(names, "elliptic_txs_edgelist.csv")))
ids = feat[0].values; pos = {t: i for i, t in enumerate(ids)}
X = feat.iloc[:, 2:].values.astype(np.float32)
lab = dict(zip(cls.iloc[:, 0], cls.iloc[:, 1].astype(str)))
y = np.array([1 if lab[t] == "1" else 0 if lab[t] == "2" else -1 for t in ids], dtype=np.int64)
E = np.array([[pos[a], pos[b]] for a, b in zip(edg.iloc[:, 0], edg.iloc[:, 1])], dtype=np.int64)
T = feat[1].values.astype(np.int64)
np.savez_compressed(out, node_features=X, edges=E, node_labels=y, time_step=T)
print("nodes", len(y), "edges", len(E), "features", X.shape[1], "labelled", int((y >= 0).sum()),
      "illicit", int((y == 1).sum()), f"rate {(y == 1).sum() / (y >= 0).sum():.4f}")
