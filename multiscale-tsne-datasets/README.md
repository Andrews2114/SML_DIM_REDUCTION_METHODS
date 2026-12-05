# Multiscale t-SNE: datasets and code

Five benchmark datasets for comparing single-perplexity t-SNE with **multiscale t-SNE**
(t-SNE on a weighted mixture of joint affinity matrices), the scripts that build them,
and the scripts that run both methods and compute the local (L) and global (G) scores.

```
data/        the five datasets, ready to use (.npz and .csv)
datasets/    scripts that rebuild data/ from the raw sources
mstsne/      t-SNE (single and multiscale) and the L/G scores
scripts/     command-line runners: one run, or the full comparison
```

## Quick start

```bash
pip install -r requirements.txt
python scripts/run_tsne.py tiny_n8_off3.0 --perplexity 30
python scripts/run_tsne.py tiny_n8_off3.0 --mix 10 100 --weights 0.5 0.5 --plot
python scripts/compare.py tiny_n8_off3.0 tiny_n5_off2.5 --seeds 5
```

From Python:

```python
from datasets.io import load
from mstsne import tsne, multiscale_tsne, score

X, meta = load("paul15")                    # X: (2730, 50) PCs; meta: labels, pseudotime, branch, ...
Y1 = tsne(X, perplexity=30, seed=0)
Y2 = multiscale_tsne(X, perplexities=[10, 100], weights=[0.5, 0.5], seed=0)
print(score("paul15", Y2, X, meta))        # (L, G)
```

## The datasets (`data/`)

Each dataset is saved twice: `<name>.npz` (load with `datasets.io.load(name)` or `np.load`) and
`<name>.csv` (one row per point: the metadata columns first, then the features `x0, x1, ...`).
`X` is exactly what goes into t-SNE.

| file | points | X | metadata columns |
|---|---|---|---|
| `tiny_n8_off3.0` | 632 | 30-D raw (no PCA) | `label` (0-5 blobs, 6-9 tiny), `blob`, `tiny` |
| `tiny_n5_off2.5` | 620 | 30-D raw (no PCA) | same |
| `coil_digits` | 1720 | 50 PCs of 32×32 pixels | `label` (0-9 COIL objects, 10-19 digits), `source`, `coil_object`, `pose`, `digit`; the .npz also has `X_pixels` |
| `paul15` | 2730 | 50 PCs | `cell`, `label` (paul15_clusters), `label_id`, `pseudotime` (DPT), `branch` |
| `bonemarrow_sub3000_seed0` | 3000 | 50 PCs | `cell`, `label` (clusters), `label_id`, `pseudotime` (Palantir), `branch_erythroid`, `branch_monocyte` |

1–2. **Tiny clusters** (`datasets/make_tiny_clusters.py`). Six blobs of 100 points (30-D, sd 1) spaced 7
   apart along a line; four tiny clusters (sd 0.6) beside blobs 2–5, pushed sideways off the line.
   `n8_off3.0`: 8 points per tiny cluster, 3.0 away. `n5_off2.5`: 5 points, 2.5 away. Seed 0.
3. **COIL-20 loops + digits** (`datasets/make_coil_digits.py`). The 10 odd-numbered COIL-20 objects
   (processed set, 72 poses each, greyscale, 32×32 bilinear, [0, 1]) plus 1000 sklearn digits (100 per
   class, `RandomState(0)`, upscaled 8×8 → 32×32, [0, 1]); stacked and reduced with `PCA(50, random_state=0)`.
4. **Paul15** (`datasets/make_paul15.py`). `scanpy.datasets.paul15()`, `recipe_zheng17`, PCA 50,
   15-NN graph, diffusion map, DPT pseudotime from the stored root cell.
5. **Bone marrow** (`datasets/make_bonemarrow.py`). Setty et al. 2019 CD34+ bone marrow (the file behind
   `scvelo.datasets.bonemarrow()`, 5780 cells), 3000-cell subsample, then filter genes (min 10 cells),
   normalise to 1e4, log1p, 2000 HVGs (seurat), scale (max 10), PCA 50.

> **Bone marrow subsample is not the original one.** The 3000-cell subsample used in the original
> experiments (`sub3000_bonemarrow.h5ad`) is not public, so this repository draws a seeded subsample
> (`np.random.RandomState(0).choice(5780, 3000, replace=False)`, before preprocessing). Results on it will
> be close to, but not identical with, the original numbers. If you have the original file, run
> `python -m datasets.make_bonemarrow path/to/sub3000_bonemarrow.h5ad`, which writes
> `data/bonemarrow_sub3000_exact.*`.

### Rebuilding the data

```bash
python -m datasets.make_all          # or one at a time: python -m datasets.make_paul15, ...
```

Raw downloads are cached in `raw/` (git-ignored): `coil-20-proc.zip` from Columbia CAVE (12 MB),
`paul15.h5` through scanpy, and the bone-marrow `.h5ad` from figshare (170 MB). Everything is seeded,
so the rebuilt files match the ones in `data/`.

## The methods (`mstsne/`)

- **Single-perplexity t-SNE**: the usual symmetric joint affinities P for one perplexity.
- **Multiscale t-SNE**: compute the joint affinity matrix P_k for each perplexity k (each sums to 1) and
  use the weighted sum P = Σ_k w_k P_k (weights sum to 1). The objective is the ordinary KL(P‖Q).

Both use openTSNE (exact kNN with k = 3 × perplexity, FFT gradients) with random initialisation
(N(0, 1e-4)), 250 early-exaggeration iterations (factor 12) and 500 more. `--backend numpy` switches to a
dense exact NumPy implementation (`mstsne/exact.py`) as a reference; it is O(n²) in memory.

The comparison grid (`scripts/compare.py`):
- singles: perplexity 10, 30, 100, 200;
- mixtures: {10,100} ½–½, {10,100} ¼–¾, {30,200} ½–½, {5,15,50,150} equal.

## The scores (`mstsne/scores.py`)

| dataset | L (local) | G (global) |
|---|---|---|
| tiny clusters | for tiny-cluster points, fraction of their 5 nearest map neighbours in the same tiny cluster | Spearman between blob-centroid map distances and the true order \|i − j\| |
| COIL + digits | per COIL object, Spearman between circular pose distance (out of 72) and map distance; mean over objects | Spearman between group-centroid distances in X and in the map (10 objects + 10 digit classes) |
| Paul15 | per branch, Spearman between \|Δ pseudotime\| and map distance over 20 000 random cell pairs; mean of the 2 branches | Spearman between cluster-centroid distances in X (PCA) and in the map |
| bone marrow | same as Paul15 | same as Paul15, with `clusters` |

Branches: Paul15 erythroid = 7MEP, 6Ery, 5Ery, 4Ery, 3Ery, 2Ery, 1Ery; myeloid = 10GMP, 9GMP, 14Mo, 15Mo,
16Neu, 17Neu. Bone marrow erythroid = HSC_1, HSC_2, Precursors, Ery_1, Ery_2; monocyte = HSC_1, HSC_2,
Precursors, Mono_1, Mono_2.

`compare.py` averages L and G over seeds, rescales each to the range spanned by the four singles
(L' = (L − min) / (max − min)), takes **score = min(L', G')** and reports **gain = score − best single**.
A positive gain means the mixture beats every single perplexity on the weaker of the two scores.

## Findings on the tiny-cluster sets

**n8 off3.0: a real trade-off, so multiscale wins.**
Perplexity 30 keeps the tiny clusters (L = 0.85) but scrambles the blob order (G = 0.72). Perplexity 100
gets the blob order right (G = 0.97) but dissolves the tiny clusters (L = 0.48). No single perplexity gets
both. The {10,100} mixture does: it keeps almost all the local purity (0.82) and the full blob order
(0.97). Its small-scale part holds the 8-point clusters together, and its large-scale part pulls the blobs
into line.

**n5 off2.5: no trade-off, so multiscale can't win.**
No perplexity resolves the tiny clusters: L stays between 0.19 and 0.34 for everything. The maximum
possible here is 0.8, because each point has only 4 siblings. So perplexity 100 is already best on both
scores, and there is nothing for a mixture to combine. Adding a small-scale part only costs a little local
purity (0.27 against 0.34), so every mixture ties or loses.
A likely reason, not yet tested: even perplexity 10 spreads each point's affinity over about 10 neighbours.
A 5-point cluster has only 4, so more than half of each row's weight goes to blob points and the cluster's
signal is drowned out. Consistent with this, the mixture that includes perplexity 5 does best on L among
the mixtures (0.32), but still not enough.

These numbers are from the original runs. Rerunning `python scripts/compare.py tiny_n8_off3.0
tiny_n5_off2.5 --seeds 3` with this code gives the same picture (n8: perplexity 30 L 0.83 / G 0.71,
perplexity 100 L 0.51 / G 0.97, {10,100} mixture L 0.81 / G 0.97; n5: every mixture has negative gain).
Small differences come from the seeds and the openTSNE version.
