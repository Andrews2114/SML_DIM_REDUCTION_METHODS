"""Paul et al. 2015 mouse myeloid progenitors (2730 cells, scRNA-seq) via scanpy.

recipe_zheng17 -> PCA 50 -> 15-NN graph -> diffusion map -> DPT pseudotime from the stored root cell.
X = 50 PCs. Columns: cell, label (paul15_clusters, e.g. '7MEP'), label_id (int code),
pseudotime (DPT), branch ('erythroid', 'myeloid' or '').
Usage: python -m datasets.make_paul15
"""
import os
import numpy as np
import scanpy as sc
from datasets.io import save

RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "raw")

ERY = ["7MEP", "6Ery", "5Ery", "4Ery", "3Ery", "2Ery", "1Ery"]
MYE = ["10GMP", "9GMP", "14Mo", "15Mo", "16Neu", "17Neu"]


def main():
    sc.settings.datasetdir = RAW          # download cache (raw/paul15.h5)
    a = sc.datasets.paul15()
    sc.pp.recipe_zheng17(a)
    sc.tl.pca(a, n_comps=50, random_state=0)
    sc.pp.neighbors(a, n_neighbors=15, n_pcs=50, random_state=0)
    sc.tl.diffmap(a)
    a.uns["iroot"] = int(a.uns["iroot"])
    sc.tl.dpt(a)
    lab = a.obs["paul15_clusters"].astype(str).values
    branch = np.where(np.isin(lab, ERY), "erythroid", np.where(np.isin(lab, MYE), "myeloid", ""))
    cats = sorted(set(lab), key=lambda s: (int("".join(c for c in s if c.isdigit())), s))
    save("paul15", a.obsm["X_pca"], dict(
        cell=a.obs_names.values.astype(str), label=lab, label_id=np.array([cats.index(l) for l in lab]),
        pseudotime=a.obs["dpt_pseudotime"].values.astype(float), branch=branch))


if __name__ == "__main__":
    main()
