# Robustness of the oracle adaptive multiscale (tiny-cluster dataset)

score = min(global order, tiny-cluster purity): both goals must hold.

## A. Seed spread (20 seeds, default dataset)

| policy | order | tiny | score (mean, sd) |
|---|---|---|---|
| S30 | 0.579 | 0.826 | 0.579 (sd 0.196) |
| S75 | 0.968 | 0.609 | 0.609 (sd 0.051) |
| oracle | 0.968 | 0.942 | 0.941 (sd 0.021) |
| fixed mix {5,150} | 0.968 | 0.607 | 0.607 (sd 0.023) |

## B. Wrong scale assignments (6 seeds)

| assignment error | order | tiny | score |
|---|---|---|---|
| tiny_recall=1 | 0.968 | 0.950 | 0.950 |
| tiny_recall=0.75 | 0.968 | 0.892 | 0.892 |
| tiny_recall=0.5 | 0.968 | 0.861 | 0.861 |
| tiny_recall=0.25 | 0.968 | 0.771 | 0.771 |
| tiny_recall=0 | 0.968 | 0.693 | 0.693 |
| symmetric_flip=0 | 0.968 | 0.950 | 0.950 |
| symmetric_flip=0.02 | 0.968 | 0.965 | 0.957 |
| symmetric_flip=0.05 | 0.968 | 0.945 | 0.944 |
| symmetric_flip=0.1 | 0.968 | 0.939 | 0.939 |
| symmetric_flip=0.25 | 0.960 | 0.862 | 0.862 |

## C. Dataset variants (4 seeds each); score of oracle vs best single perplexity (chosen per variant, i.e. tuned) vs default S30 vs fixed uniform mix

| variant | oracle | best single (tuned) | S30 | fixed mix |
|---|---|---|---|---|
| n_tiny=5,off=2.5 | 0.605 | 0.432 (S30) | 0.432 | 0.400 |
| n_tiny=5,off=3.0 | 0.698 | 0.522 (S30) | 0.522 | 0.557 |
| n_tiny=5,off=4.0 | 0.775 | 0.643 (S30) | 0.643 | 0.735 |
| n_tiny=8,off=2.5 | 0.886 | 0.683 (S50) | 0.620 | 0.614 |
| n_tiny=8,off=3.0 | 0.931 | 0.727 (S50) | 0.620 | 0.716 |
| n_tiny=8,off=4.0 | 0.962 | 0.824 (S50) | 0.634 | 0.920 |
| n_tiny=15,off=2.5 | 0.957 | 0.803 (S75) | 0.474 | 0.718 |
| n_tiny=15,off=3.0 | 0.968 | 0.833 (S75) | 0.525 | 0.837 |
| n_tiny=15,off=4.0 | 0.968 | 0.947 (S75) | 0.600 | 0.948 |

Oracle minus tuned-best-single score across 9 variants: mean +0.149, min +0.022, max +0.205.