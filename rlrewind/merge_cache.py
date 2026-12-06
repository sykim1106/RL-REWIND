"""Merge pool (2,400 x 8) and pool2 (8,000 x 4) into pool_all (10,400 windows x 4 candidates). Windows are disjoint."""
import numpy as np, common as C
a = dict(np.load(C.CACHE / "pool.npz")); b = dict(np.load(C.CACHE / "pool2.npz"))
assert not set(a["fid"]) & set(b["fid"]), "overlap"
K = min(a["pos_base"].shape[1], b["pos_base"].shape[1])
out = {}
for k in a:
    if k == "split":
        out[k] = a[k]; continue
    x, y = a[k], b[k]
    if k in ("pos_base", "hp_base"):
        x, y = x[:, :K], y[:, :K]
    out[k] = np.concatenate([x, y])
np.savez(C.CACHE / "pool_all.npz", **out)
print({k: v.shape for k, v in out.items()})
