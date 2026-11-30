# Adaptive per-point multiscale: oracle test on the tiny-cluster dataset

Data: designed2 (chain of 6 blobs of 100 points + 4 tiny clusters of 8 points, d=30, n=632), 8 seeds. order = Spearman of blob-centroid distances vs chain position (global); tiny = purity@5 of tiny-cluster points (local); blobp = blob purity@5. Values are mean (s.e.).

| policy | order | tiny | blob purity |
|---|---|---|---|
| S5 | -0.021 (0.100) | 0.590 (0.010) | 0.959 (0.001) |
| S15 | 0.332 (0.086) | 0.798 (0.013) | 0.971 (0.001) |
| S30 | 0.619 (0.075) | 0.832 (0.009) | 0.975 (0.001) |
| S50 | 0.863 (0.016) | 0.661 (0.018) | 0.967 (0.001) |
| S75 | 0.968 (0.000) | 0.601 (0.013) | 0.966 (0.001) |
| S150 | 0.968 (0.000) | 0.382 (0.012) | 0.960 (0.001) |
| fixed mix {5,150} 50/50 | 0.968 (0.000) | 0.610 (0.007) | 0.964 (0.001) |
| fixed mix {5,15,50,150} uniform | 0.967 (0.002) | 0.713 (0.020) | 0.971 (0.001) |
| oracle: tiny->5, blob->50 | 0.968 (0.000) | 0.945 (0.009) | 0.979 (0.001) |
| oracle: tiny->5, blob->150 | 0.968 (0.000) | 0.891 (0.009) | 0.977 (0.000) |
| oracle (wrong way): tiny->150, blob->5 | 0.472 (0.079) | 0.218 (0.017) | 0.952 (0.001) |

## Reading

- Oracle assignment (tiny points -> small scale, blob points -> large scale) reaches global order 0.968 AND tiny purity 0.89-0.95. No single perplexity does both (S30: 0.62 / 0.83; S75: 0.97 / 0.60), and fixed mixes reach 0.97 / 0.61-0.71.
- The wrong-way assignment is bad (0.47 / 0.22), so the gain comes from matching scale to point, not from mixing per se.
- The oracle uses the true tiny-cluster labels. Two automatic scale detectors were tried and failed on this data (see below), so this shows potential only.

## Detectors tried (rule fixed before running; changed after the first failed)

1. Gap in sorted neighbour distances (max ratio d(k+1)/d(k) over k in [4,300], threshold 1.2): max ratio ~1.05 for every point (tiny clusters have no distance gap in 30-D), so every point fell back to the default scale. No adaptation.
2. Reciprocity (largest scale whose k neighbours mostly list i back, theta 0.5): reciprocity is ~0.97 for tiny points at k=150 as well (k=150 is 24% of n), so every point got the largest scale. No adaptation.

Caveats: one synthetic dataset, n=632; scales [5,15,50,150] and Gaussian log-scale weights (tau=0.8) fixed a priori; oracle uses labels; not yet tested on PBMC rare cells.