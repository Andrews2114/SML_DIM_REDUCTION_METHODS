# Pre-registration: downsampled-DC test (written before running)
Rare group: true DCs = cells in full-data Leiden(res 1.0) cluster 6 that also score as DC by markers (30 cells).
Datasets: remove ALL DC-scoring cells and all cluster-6 cells, then add back n_keep in {5, 10} of the 30 true DCs (3 random subsets each).
Preprocessing redone on each subset from raw counts (QC filter as before, HVG 2000, scale, PCA 50) so the PCs are not computed with the removed DCs.
Policies: single perplexity {10, 30, 100, 200}; D1 = Leiden(res 1.0) cluster size; D2 = size of connected component in the mutual 10-NN graph
(no clustering); GT = ground-truth scale (kept DCs T=5, others T=200). For D1/D2: T_i = clip(size/2, 5, 200) snapped to the log grid; variable perplexity, no mixing.
Seeds: 2 per subset (6 runs per policy per n_keep).
Metrics: dc_purity = mean over kept DCs of the fraction of their (n_keep-1) map neighbours that are kept DCs;
cpd = Spearman of marker-type centroid distances (DC excluded), map vs PCA; trust@15.
Questions: (a) does dc_purity fall with perplexity (is there a failure to fix)? (b) do D1/D2 assign small T to the kept DCs? (c) does D1/D2 beat the best single perplexity on dc_purity at cpd within 0.03?
