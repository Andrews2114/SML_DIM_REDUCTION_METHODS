"""Save / load a dataset as a compressed .npz plus a flat .csv."""
import os
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def save(name, X, meta, extra=None, out_dir=DATA_DIR):
    """X: (n, d) features fed to t-SNE. meta: dict of length-n columns (labels, pseudotime, ...).
    extra: other arrays stored only in the .npz (e.g. raw pixels)."""
    os.makedirs(out_dir, exist_ok=True)
    X = np.asarray(X, np.float32)
    meta = {k: np.asarray(v) for k, v in meta.items()}
    # plain unicode arrays so the .npz loads with allow_pickle=False
    meta = {k: (v.astype(str) if v.dtype.kind in "OTU" else v) for k, v in meta.items()}
    np.savez_compressed(os.path.join(out_dir, name + ".npz"), X=X, **meta, **(extra or {}))
    df = pd.DataFrame(meta)
    feats = pd.DataFrame(X, columns=["x%d" % i for i in range(X.shape[1])])
    pd.concat([df, feats], axis=1).to_csv(os.path.join(out_dir, name + ".csv"), index=False, float_format="%.6g")
    print("saved %s: X %s, columns %s" % (name, X.shape, list(meta)))


def load(name, data_dir=DATA_DIR):
    """Returns (X, meta): X as float64, meta a dict of the per-point columns (and any extra arrays)."""
    z = np.load(os.path.join(data_dir, name + ".npz"), allow_pickle=False)
    X = z["X"].astype(np.float64)
    meta = {k: z[k] for k in z.files if k != "X"}
    return X, meta
