# Pre-registration: method 2a on Paul15 (written before any embedding run)
Preprocessing: scanpy recipe_zheng17 (1000 HVGs), PCA 50. Labels: paul15_clusters (from the original paper, independent of this pipeline).
Trajectory reference: diffusion pseudotime (DPT) from the dataset's own root cell (uns['iroot']), on a 15-NN graph in PCA-50.
Branches: erythroid = {7MEP, 6Ery, 5Ery, 4Ery, 3Ery, 2Ery, 1Ery}; myeloid = {10GMP, 9GMP, 14Mo, 15Mo, 16Neu, 17Neu}.
Metrics: traj_order = mean over the two branches of Spearman(|dpt_i - dpt_j|, map distance) on 4000 random within-branch pairs;
purity = kNN10 label purity in the map; cpd = Spearman of the 19 cluster-centroid distances, map vs PCA-50; trust@15.
Policies: single perplexity {10, 30, 100, 200}; method 2a (rule unchanged: LID k=20, 2-means on log LID, low -> 10, high -> 100). 5 seeds.
Success: 2a beats the best single perplexity on traj_order with cpd within 0.03 and purity within 0.02 of that perplexity.
Caveat stated in advance: DPT is computed on the same PCA space, so it is a reference geometry, not ground truth.
