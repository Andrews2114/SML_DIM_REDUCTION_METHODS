# COIL-20: method 2a on real image loops (pre-registration: PREREGISTERED_coil.md)
5 t-SNE seeds; mean (s.e.). Loop order = within-object Spearman of rotation-angle distance vs map distance; global = group-centroid distance correlation.

## B: 10 COIL objects (720 images, each a 360-degree rotation) + 1000 handwritten digits
Label-free check: D = 3.37, dBIC/n = +0.085; detector put 88% of COIL images and 7% of digits in the low-dimension group.
| policy | loop order | global | purity |
|---|---|---|---|
| perplexity 10 | 0.437 (0.004) | 0.465 (0.038) | 0.965 |
| perplexity 30 | 0.382 (0.005) | 0.674 (0.013) | 0.935 |
| perplexity 100 | 0.348 (0.005) | 0.736 (0.009) | 0.922 |
| perplexity 200 | 0.339 (0.002) | 0.730 (0.015) | 0.914 |
| method 2a | 0.456 (0.003) | 0.750 (0.013) | 0.946 |
Paired by seed: 2a - S10 loop +0.019 (s.e. 0.006); 2a - S100 global +0.015 (s.e. 0.018); 2a - S30: loop +0.074 (0.004), global +0.077 (0.010).
Gain (pre-registered score) = +0.61. Prediction (gain > 0) confirmed. 2a matches/exceeds the best single perplexity on BOTH metrics at once.

## A: COIL-20 alone (all loops, no second kind of structure)
Label-free check: D = 2.48, dBIC/n = +0.007 (no split). Gain = 0.00. Prediction (gain <= 0) confirmed.
2a lands at perplexity 30's loop order (0.425) with somewhat better global (0.664 vs 0.596, s.e. ~0.035).

## For the diagnostic study
B is the first real-image dataset where the detector separates two kinds of structure, and 2a wins there as the diagnostic predicts.
B has D = 3.37, below the post-hoc cutoff of 3.9 from the 15-dataset panel, so that cutoff was too strict; the LID ratio (> 2) classified it correctly.
Caveat: B is a constructed mixture of two real image sets (semi-real), not a naturally occurring dataset.
