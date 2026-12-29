"""Convert the PyGOD Reddit file (reddit.pt, https://github.com/pygod-team/data) to data/reddit.npz
without needing torch_geometric: PyG classes are replaced by a plain attribute container while unpickling."""
import sys, types, pickle, numpy as np, torch
class _Obj:
    def __init__(self, *a, **k): pass
    def __setstate__(self, s): self.__dict__.update(s if isinstance(s, dict) else {"state": s})
class _Finder(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod.startswith("torch_geometric"): return _Obj
        return super().find_class(mod, name)
pickle_module = types.SimpleNamespace(Unpickler=_Finder, load=pickle.load, __name__="pickle")
src = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "data/reddit.npz"
d = torch.load(src, weights_only=False, pickle_module=pickle_module)
def find(o, key, depth=0):
    if isinstance(o, dict):
        if key in o: return o[key]
        for v in o.values():
            r = find(v, key, depth + 1)
            if r is not None: return r
    elif hasattr(o, "__dict__") and depth < 6: return find(o.__dict__, key, depth + 1)
    return None
x, ei, y = find(d, "x"), find(d, "edge_index"), find(d, "y")
np.savez(out, node_features=x.numpy(), edges=ei.numpy().T, node_labels=y.numpy().astype(int))
print(out, x.shape, ei.shape, int(y.sum()))
