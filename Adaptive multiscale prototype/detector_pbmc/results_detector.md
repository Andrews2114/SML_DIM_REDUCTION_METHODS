# Detector D1 (graph-cluster size -> per-point perplexity) on PBMC 3k

Pre-registration: PREREGISTERED_detector.md. 5 seeds. Evaluation labels: marker-gene scores (z > 1), independent of the Leiden clustering.

| policy | rare4 | rare2 (Mk+DC) | acc | cpd | trust | knnpres |
|---|---|---|---|---|---|---|
| S5 | 0.673 ± 0.002 | 0.447 ± 0.004 | 0.783 ± 0.001 | 0.206 ± 0.073 | 0.880 | 0.187 |
| S10 | 0.686 ± 0.002 | 0.447 ± 0.003 | 0.787 ± 0.003 | 0.271 ± 0.040 | 0.886 | 0.200 |
| S20 | 0.685 ± 0.001 | 0.450 ± 0.002 | 0.793 ± 0.001 | 0.354 ± 0.034 | 0.893 | 0.210 |
| S30 | 0.686 ± 0.001 | 0.443 ± 0.004 | 0.799 ± 0.002 | 0.345 ± 0.022 | 0.895 | 0.211 |
| S50 | 0.686 ± 0.003 | 0.441 ± 0.009 | 0.798 ± 0.002 | 0.349 ± 0.023 | 0.895 | 0.191 |
| S100 | 0.684 ± 0.002 | 0.442 ± 0.006 | 0.794 ± 0.001 | 0.326 ± 0.021 | 0.890 | 0.153 |
| S200 | 0.673 ± 0.001 | 0.406 ± 0.003 | 0.798 ± 0.002 | 0.365 ± 0.021 | 0.885 | 0.125 |
| MS-E{10,100} | 0.680 ± 0.002 | 0.426 ± 0.008 | 0.794 ± 0.002 | 0.325 ± 0.014 | 0.892 | 0.165 |
| D1 variable perplexity | 0.676 ± 0.002 | 0.410 ± 0.001 | 0.794 ± 0.002 | 0.360 ± 0.009 | 0.886 | 0.136 |

Verdict (pre-registered rule): not above the frontier. S20 and S50 beat D1 on rare purity with comparable cpd (S20: 0.685 / 0.354; D1: 0.676 / 0.360, cpd s.e. ~0.01-0.03); D1 behaves like S200 because 2,442 of 2,638 cells got T >= 150.

Why: (1) rare-type purity is almost flat in perplexity (0.673-0.686), so PBMC 3k has no rare-cell failure for a detector to fix;
(2) the detector found only the two groups Leiden already isolates (15 megakaryocytes, 34 DCs), and these are separated at every perplexity;
(3) evaluation labels are noisy: 39 cells score as megakaryocyte but only 15 form the real cluster; the rest sit inside T-cell clusters (likely platelet contamination), which caps rare2 for every policy.
