# Pre-registration: COIL-20 (written after the label-free dimension check, before any embedding)
Data: COIL-20 processed, 32x32, PCA-50. A = all 20 objects (1440 images). B = 10 objects (odd ids, 720 images) + 1000 digits
(100 per class, upsampled 8x8 -> 32x32), joint PCA-50.
Label-free check (already run): A: D=2.48, dBIC/n=+0.007 (no split). B: D=3.37, dBIC/n=+0.085, LID ratio ~2.4 (borderline on the post-hoc cutoffs).
Policies: single perplexity {10,30,100,200}; method 2a with the default rule (LID k=20, 2-means, low->10, high->100). 5 t-SNE seeds.
Metrics: L = loop order = mean over COIL objects of Spearman(circular pose distance, map distance) on 3000 random within-object pairs;
G = cpd = Spearman of group-centroid distances (B: 10 objects + 10 digit classes; A: 20 objects), map vs PCA-50. Also reported: kNN10 group purity.
Gain as in the diagnostic study (min of the two metrics rescaled to the singles' range; minus best single).
Predictions: A: gain <= 0 (no split). B: gain > 0 (the split matches the true loop/blob structure; ratio > 2), but uncertain because D is below the post-hoc cutoff.
