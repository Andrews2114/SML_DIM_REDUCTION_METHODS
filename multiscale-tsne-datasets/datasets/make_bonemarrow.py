"""Human CD34+ bone marrow (Setty et al. 2019, 5780 cells; same file as scvelo.datasets.bonemarrow()), 3000-cell subsample.

NOTE: the exact 3000-cell subsample used in the original experiments (sub3000_bonemarrow.h5ad) is not
public. By default this script draws a seeded subsample instead (np.random.RandomState(0), without
replacement) BEFORE preprocessing, so numbers will be close to, but not identical with, the original ones.
If you have sub3000_bonemarrow.h5ad, pass it as the first argument to use it instead.

filter_genes(min_cells=10) -> normalize_total(1e4) -> log1p -> 2000 HVGs (seurat) -> scale(max 10) -> PCA 50.
X = 50 PCs. Columns: cell, label (clusters), label_id, pseudotime (palantir_pseudotime),
branch_erythroid / branch_monocyte (bool; HSC_1, HSC_2 and Precursors belong to both).
Usage: python -m datasets.make_bonemarrow [sub3000_bonemarrow.h5ad] [--n 3000] [--seed 0]
"""
import argparse, os
import numpy as np
import scanpy as sc
from datasets.io import save

STEM = ["HSC_1", "HSC_2", "Precursors"]
ERY = STEM + ["Ery_1", "Ery_2"]
MONO = STEM + ["Mono_1", "Mono_2"]
RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "raw")
# the file behind scvelo.datasets.bonemarrow(); downloaded directly so scvelo is not needed
URL = "https://ndownloader.figshare.com/files/27686835"


def download(path=os.path.join(RAW, "human_cd34_bone_marrow.h5ad")):
    if not os.path.exists(path):
        import urllib.request
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print("downloading", URL, "(170 MB)")
        urllib.request.urlretrieve(URL, path)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("h5ad", nargs="?", default=None)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.h5ad:
        a = sc.read_h5ad(args.h5ad)
        name = "bonemarrow_sub3000_exact"
    else:
        a = sc.read_h5ad(download())
        idx = np.sort(np.random.RandomState(args.seed).choice(a.n_obs, args.n, replace=False))
        a = a[idx].copy()
        name = "bonemarrow_sub%d_seed%d" % (args.n, args.seed)
    sc.pp.filter_genes(a, min_cells=10)
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=2000, flavor="seurat")
    a = a[:, a.var.highly_variable].copy()
    sc.pp.scale(a, max_value=10)
    sc.tl.pca(a, n_comps=50, random_state=0)
    lab = a.obs["clusters"].astype(str).values
    cats = sorted(set(lab))
    save(name, a.obsm["X_pca"], dict(
        cell=a.obs_names.values.astype(str), label=lab, label_id=np.array([cats.index(l) for l in lab]),
        pseudotime=a.obs["palantir_pseudotime"].values.astype(float),
        branch_erythroid=np.isin(lab, ERY), branch_monocyte=np.isin(lab, MONO)))


if __name__ == "__main__":
    main()
