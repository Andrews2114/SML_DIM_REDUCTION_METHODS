# Pre-registration: fair tuning of method 2a (written before running)
Grid (12 configs): LID neighbours k in {10, 20, 40} x perplexity pair (low, high) in {(10,100), (30,100), (10,200), (30,200)}. Split rule unchanged (2-means on log LID).
Tuning datasets: curve+blobs (data seeds 0-2), tiny-cluster designed2 (seeds 0-2), full PBMC 3k (seeds 0-1).
Per dataset two metrics (L local, G global): curve: curve_order / blob_order; tiny: tiny purity / order; PBMC: rare4 purity / cpd.
Score of any policy = min( (L-Lmin)/(Lmax-Lmin), (G-Gmin)/(Gmax-Gmin) ), with min/max over the single perplexities {10,30,100,200} on that dataset
(so a balanced policy scores high; a policy above the single-perplexity frontier can exceed every single perplexity's score).
Gain = score(config) - max score(single). Selected config = highest mean gain over the 3 tuning datasets. Frozen, then tested once on:
Paul15 (traj_order / cpd, 5 seeds) and digits rare-digit (rare purity / global, same 6 cells, 3 seeds), scored the same way.
Success on a test set: gain > 0 with both metrics no worse than 0.02 below the best single on that metric... (reported, not only the gain).
