# Pre-registration: a label-free "check before you use it" diagnostic for adaptive per-point perplexity (written before running)

Question: can a statistic computed from the data alone (no labels, no embeddings) predict whether method 2a beats tuned single-perplexity t-SNE?

Diagnostic (from X only): local dimension by Levina-Bickel MLE (k=20); split log-LID into two groups by 2-means (exactly the 2a split).
Primary statistic: Ashman's D = sqrt(2)|mu1-mu2| / sqrt(s1^2+s2^2) of the two groups (D > 2 is the standard threshold for clean bimodality).
Secondary: LID ratio (median high group / median low group); fraction of points in the low group.

Outcome (uses labels): singles {10,30,100,200} and method 2a (default rule: k=20, perplexities 10/100), 3 t-SNE seeds each, means.
Two dataset-specific metrics (L local, G global), each rescaled to the min-max range of the four singles (range floored at 0.02).
score = min(L_rescaled, G_rescaled); gain = score(2a) - max_s score(s).

Panel (15 datasets, fixed now): curve+blobs noise {0.05,0.15,0.3,0.5}; tiny-cluster (n_tiny,offset) {(5,2.5),(8,3),(15,4)};
hierarchical Gaussian (G=3,M=4, r=6); 10 equal Gaussian blobs (null); swiss roll + chain of 4 blobs; digits (all); digits with 8 images of 4;
digits with 8 images of 8; PBMC 3k; Paul15.

Predictions: (1) Spearman(D, gain) > 0 (permutation p-value reported); (2) rule "D > 2 => gain > 0" classifies the 15 datasets better than chance;
report accuracy and every misclassified dataset.
