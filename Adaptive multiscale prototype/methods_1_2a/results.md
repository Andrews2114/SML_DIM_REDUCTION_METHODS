# Methods 1 (density-adaptive perplexity) and 2a (dimension-adaptive perplexity)
Pre-registration: PREREGISTERED.md. All per-point versions use one Gaussian per row (variable perplexity, no mixing).

## A. Folded curve + chain of blobs (5 seeds; mean, s.e.)
| policy | curve order | blob order |
|---|---|---|
| perplexity 5 | 0.648 (0.038) | 0.224 (0.189) |
| perplexity 10 | 0.921 (0.017) | 0.342 (0.133) |
| perplexity 30 | 0.551 (0.003) | 0.776 (0.097) |
| perplexity 100 | 0.194 (0.017) | 0.968 (0.000) |
| perplexity 200 | 0.181 (0.015) | 0.968 (0.000) |
| correct scale (curve 10, blobs 100) | 0.954 (0.010) | 0.968 (0.000) |
| method 2a: dimension rule | 0.954 (0.010) | 0.968 (0.000) |
| method 1: density rule | 0.260 (0.025) | 0.449 (0.169) |
Method 2a assigned the small scale to 100% of curve points and 0% of blob points (estimated dimension 1.8 vs 14.3), so it equals the correct-scale version.
Pre-registered criteria: ceiling met (correct scale beats every single perplexity on both); detector met.

## Noise stress test for 2a (3 seeds; curve order / blob order)
| noise | dimension curve / blob | curve points flagged | blob points flagged | perplexity 10 | perplexity 100 | correct scale | method 2a |
|---|---|---|---|---|---|---|---|
| 0.05 | 1.8 / 14.3 | 100% | 0% | 0.92 / 0.17 | 0.20 / 0.97 | 0.95 / 0.97 | 0.95 / 0.97 |
| 0.15 | 3.1 / 14.3 | 100% | 0% | 0.90 / 0.26 | 0.19 / 0.97 | 0.91 / 0.97 | 0.91 / 0.97 |
| 0.30 | 6.6 / 14.3 | 96% | 2% | 0.60 / 0.31 | 0.17 / 0.97 | 0.66 / 0.97 | 0.58 / 0.97 |
| 0.50 | 10.3 / 14.3 | 77% | 21% | 0.30 / 0.25 | 0.20 / 0.97 | 0.29 / 0.97 | 0.20 / 0.97 |
At noise 0.5 the noise (norm ~2.7 in 30-D) exceeds the arm spacing (2), so the curve is not recoverable by any setting.

## B. Method 1 on earlier data (fails everywhere)
- Tiny-cluster data: gives the tiny clusters perplexity 100 (they are locally dense) and blobs 30. Order 0.71 / tiny purity 0.56, worse than perplexity 30 (0.68/0.84) and 75 (0.97/0.60).
- Digits with a rare digit: rare purity 0.34, global 0.63; on the single-perplexity curve (perplexity 5: 0.34/0.37; 30: 0.32/0.69).
- PBMC 3k: rare purity 0.681, global 0.29, trust 0.892; perplexity 30: 0.686/0.345/0.895. Worse.

## Caveats
Synthetic data designed for this failure; detector tested only on low-noise curves in a clean ambient space. Not yet tested on a real trajectory dataset (e.g. Paul15).
