# Label-free diagnostic for adaptive per-point perplexity (pre-registration: PREREGISTERED_diagnostic.md)

| dataset | Ashman D | LID ratio | frac low | gain of 2a | 2a (L / G) | best single (L / G) | D>2 predicts | 2a helped |
|---|---|---|---|---|---|---|---|---|
| curve+blobs noise 0.05 | 14.21 | 7.95 | 0.42 | +0.64 | 0.968 / 0.968 | S30: 0.546 / 0.429 | yes | yes |
| curve+blobs noise 0.15 | 9.09 | 4.54 | 0.42 | +0.56 | 0.954 / 0.968 | S30: 0.498 / 0.596 | yes | yes |
| swiss roll + blobs | 8.82 | 7.01 | 0.67 | +0.26 | 0.788 / 0.926 | S30: 0.634 / 0.689 | yes | yes |
| tiny clusters n15 off4.0 | 5.41 | 3.32 | 0.09 | +0.24 | 0.991 / 0.968 | S100: 0.886 / 0.968 | yes | yes |
| curve+blobs noise 0.3 | 3.87 | 2.16 | 0.41 | +0.52 | 0.603 / 0.968 | S30: 0.359 / 0.506 | yes | yes |
| curve+blobs noise 0.5 | 2.75 | 1.47 | 0.44 | -0.54 | 0.207 / 0.968 | S30: 0.272 / 0.631 | yes | no |
| 10 equal blobs (null) | 2.60 | 1.32 | 0.53 | +0.00 | 1.000 / 0.200 | S10: 1.000 / 0.206 | yes | no |
| hierarchical Gaussian | 2.57 | 1.35 | 0.54 | -0.96 | 0.849 / 3.637 | S200: 0.903 / 14.079 | yes | no |
| tiny clusters n5 off2.5 | 2.49 | 1.32 | 0.55 | -0.01 | 0.337 / 0.964 | S100: 0.337 / 0.968 | yes | no |
| digits (all) | 2.41 | 1.61 | 0.54 | -0.08 | 0.954 / 0.762 | S30: 0.959 / 0.737 | yes | no |
| digits rare 8 | 2.37 | 1.59 | 0.53 | +0.33 | 0.339 / 0.735 | S30: 0.315 / 0.663 | yes | yes |
| Paul15 | 2.29 | 1.53 | 0.50 | -0.19 | 0.717 / 0.566 | S30: 0.759 / 0.492 | yes | no |
| tiny clusters n8 off3.0 | 2.25 | 1.38 | 0.44 | +0.33 | 0.879 / 0.961 | S30: 0.848 / 0.717 | yes | yes |
| digits rare 4 | 2.22 | 1.59 | 0.54 | +0.01 | 0.536 / 0.764 | S100: 0.536 / 0.761 | yes | yes |
| PBMC 3k | 2.10 | 1.46 | 0.42 | -0.50 | 0.675 / 0.321 | S100: 0.685 / 0.343 | yes | no |

Spearman(D, gain) = 0.47, one-sided permutation p = 0.0379 (20,000 permutations, n = 15).
Rule D > 2: accuracy 0.53 (8/15). Misclassified: curve+blobs noise 0.5, 10 equal blobs (null), hierarchical Gaussian, tiny clusters n5 off2.5, digits (all), Paul15, PBMC 3k.
## Problem with the pre-registered threshold
Splitting ANY single-peaked distribution into two halves by 2-means gives Ashman's D of about 2.7, so "D > 2" is passed by every dataset,
including the null (10 equal blobs, D = 2.60). The threshold rule is therefore uninformative (8/15). The rank correlation (prediction 1) is unaffected.

## Post-hoc (chosen after seeing the results; a hypothesis, not a test)
1. Gap in the table: all 5 datasets with D >= 3.87 gained clearly (+0.24 to +0.64). The 10 datasets with D <= 2.75 range from -0.96 to +0.33.
2. Threshold-free bimodality check: BIC of 1 vs 2 Gaussian components on log local dimension (posthoc_bic.json). Spearman(dBIC per point, gain) = 0.67.
   dBIC per point is > 0.2 for exactly the 5 big winners. PBMC is +0.16, but its minor component holds only 5% of cells (a tail, not two populations), and 2a lost.
   All other real datasets: 0.00 to 0.04.
Reading: the diagnostic is one-directional. Clear bimodality in local dimension -> adaptive scale reliably helps (5/5, all synthetic).
No clear bimodality -> no reliable prediction (gains scattered around zero, both signs). All real datasets tested fall in the second regime.
