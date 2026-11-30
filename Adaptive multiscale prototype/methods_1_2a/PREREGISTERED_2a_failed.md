# Pre-registration: method 2a on the cases where earlier ideas failed (written before running)
Rule unchanged (no retuning): Levina-Bickel LID (k=20), 2-means on log LID, low group -> T=10, high group -> T=100; variable perplexity.
Cases and comparison (same subsets/seeds/metrics as the earlier runs):
 1. Tiny-cluster data (designed2, 5 seeds): order, tiny purity. vs S30, S75, correct-scale (tiny 5, blobs 50).
 2. Digits with 8 images of a rare digit (6 cells x 3 seeds): rare purity, global. vs earlier single perplexities.
 3. Full PBMC 3k (5 seeds): rare4 purity, cpd, trust. vs earlier single perplexities.
 4. PBMC with 10 DCs kept (fresh subsets from run_fixed: 4 x 2 seeds): DC purity, cpd. vs S30, S100, S200, correct scale.
Prediction made now: 2a will NOT help on 1-4, because rare clusters are full-dimensional blobs, so LID does not single them out.
Success per case: beats the best single perplexity on the local metric with global within 0.03.
