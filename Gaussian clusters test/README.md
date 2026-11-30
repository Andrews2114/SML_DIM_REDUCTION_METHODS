# Gaussian clusters test

Does multiscale t-SNE beat a tuned single perplexity on hierarchically clustered data?

**Data** (`hier_gauss.py`): G=3 super-clusters x M=4 sub-clusters, 100 points each (n=1200), d=30.
Super-centres ~ N(0, D^2/d I), sub-offsets ~ N(0, s^2/d I) with s=6, noise sigma=2.2.
Gap ratio r = D/s in {1.5, 3, 6, 12}. High-d fine kNN accuracy is ~0.86-0.87, so the local task has headroom.

**Policies**: single perplexity {5,10,30,100,200,300}; multiscale (averaged affinities, openTSNE Multiscale subclass `WMS`)
MS-E{10,100}, MS-E{30,300} (weights proportional to perplexity), MS-U{30,300} (uniform). 3 seeds (data and t-SNE seed shared).

**Metrics**: fine_acc (local), sep = mean between-super / within-super centroid distance (global), sib, glob (see results.md).
`sib` is 1.0 for every policy, so it does not discriminate; `glob` is noisy and non-monotone, so I read the table via (fine_acc, sep).

**Files**: hier_gauss.py (experiment), analyse.py (tables + figure), results.md, frontier.png, out/ (json, embeddings of seed 0).
Run: `python hier_gauss.py && python analyse.py`. Needs openTSNE, scikit-learn, scipy, matplotlib and `sweep.py`/`ms_tsne.py` from `experiments/`.
