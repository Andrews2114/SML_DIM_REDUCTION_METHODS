# Pre-registration (written before any detector run)
Detector D1 (graph-cluster size): Leiden (res 1.0, random_state 0) on the PCA-50 kNN graph (k=15). m_i = size of point i's cluster.
T_i = clip(m_i / 2, 5, 200), snapped to the log grid {5,7,10,15,20,30,50,75,100,150,200}.
Primary policy: VARIABLE PERPLEXITY (one Gaussian row per point calibrated to T_i, rows truncated to 3*T_i neighbours, no mixing),
because the earlier control showed mixing adds nothing consistent. No tuning of D1 on results.
Baselines: single perplexities {5,10,20,30,50,100,200}; global multiscale MS-E{10,100} (weights prop. to perplexity). 5 seeds, same random inits.
Evaluation labels: per-cell marker-gene types (independent of the Leiden clustering used by the detector).
Metrics: rare_purity (kNN10 purity in the map of the rare types: Megakaryocyte, DC, FCGR3A-mono, NK), acc (5-fold kNN15 accuracy, all assigned types),
cpd (Spearman of type-centroid distances, map vs PCA-50: global structure), trust@15, knnpres@15.
Success: D1 is "above the single-perplexity frontier" if no single perplexity is >= D1 on BOTH rare_purity and cpd (point estimates, 5 seeds); report s.e.
