# Pre-registration: methods 1 and 2a (written before any embedding run)
Per-point perplexity T_i, single Gaussian per row (variable perplexity, no mixing; earlier control showed mixing adds nothing consistent).
Method 1 (density): d_15 rank q_i in [0,1]; T_i = exp(ln100 - q_i(ln100-ln10)) snapped: densest -> 100, sparsest -> 10.
Method 2a (LID): Levina-Bickel MLE, k=20; 2-means on log LID; low-LID group -> T=10, high -> T=100.
GT (ceiling, curve data only): curve points T=10, blob points T=100.
Baselines: single perplexity {5,10,30,100,200}. 5 seeds.

A. Curve + blobs (curve_blobs.py, seeds 0..4 for data and t-SNE). Metrics: curve_cont (overlap of 10 map-NN with 10 along-curve NN),
   curve_order (Spearman of along-curve distance vs map distance), blob_order (Spearman of blob-centroid distances vs chain).
   Ceiling question: does GT beat every single perplexity on min(curve_cont-normalised?, ...) -> criterion: GT >= best single on BOTH
   curve_cont and blob_order within 0.02, while no single perplexity achieves both.
   Detector question: does LID assign low T to >= 80% of curve points and <= 20% of blob points, and come within 0.03 of GT on both metrics?
B. Method 1 on earlier data: tiny-cluster (designed2: order, tiny purity), digits with rare class (same 6 cells as before, rare purity & glob),
   full PBMC 3k (rare4 purity, cpd, trust). Success: beats best single perplexity on the local metric with global within 0.03.
