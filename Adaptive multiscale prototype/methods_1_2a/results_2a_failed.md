# Method 2a on the cases where earlier ideas failed
Pre-registration: PREREGISTERED_2a_failed.md (rule unchanged; prediction written beforehand was "will not help on any case").

| case | method 2a (local / global) | best single perplexity | correct scale (labels) | verdict |
|---|---|---|---|---|
| Tiny clusters (designed) | 0.856 tiny / 0.968 order | S30 0.84 / 0.62; S75 0.60 / 0.97 | 0.945 / 0.968 | WIN |
| Digits, 8 images of a rare digit | 0.31 rare / 0.70 global | S30 0.32 / 0.69 | 0.30 / 0.80 | no gain (on the curve) |
| PBMC 3k, full | 0.675 rare / 0.315 cpd | S30 0.686 / 0.345 | - | slightly worse |
| PBMC, 10 DCs kept | 0.79 DC / 0.25 cpd | S30 0.90 / 0.24 | 0.82 / 0.33 | worse |

Tiny-cluster robustness: same 9 dataset variants (tiny size 5/8/15 x offset 2.5/3/4, 4 seeds) as the earlier oracle test.
Score = min(order, tiny purity). Method 2a beats the best single perplexity (tuned per variant) in 9/9 variants: mean +0.106, min +0.022, max +0.144,
and reaches the label-informed ceiling in 4/9.

Why the split: on designed data the estimator flags the tiny clusters (estimated dimension 7.0 vs 14.2 in blobs) because its 20-neighbour window
is larger than the cluster, so the distance profile jumps at the cluster edge and the MLE reads that as low dimension. It also flags 41% of blob points.
On real data it flags about half of all cells (PBMC 47-55%, digits 53-55%) and does not single out the rare groups (digits rare images 0-12% flagged),
so it behaves like a noisy global mix.
