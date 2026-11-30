# Fair tuning of method 2a (pre-registration: PREREGISTERED_tuning.md)
Grid: k in {10,20,40} x perplexity pair in {(10,100),(30,100),(10,200),(30,200)}. Tuned on curve+blobs, tiny-cluster, full PBMC; tested frozen on Paul15 and digits.
Score = min of the two metrics, each rescaled to the range of the single perplexities {10,30,100,200} on that dataset; gain = score - best single.

Selected: k=40, perplexities (10,100). Tuning gains: curve +0.52, tiny +0.60, PBMC -0.43 (no config had a positive PBMC gain).

## Frozen test
| Paul15 | trajectory order | cpd |
|---|---|---|
| perplexity 10 | 0.684 | 0.545 |
| perplexity 30 | 0.757 | 0.491 |
| perplexity 100 | 0.807 | 0.445 |
| perplexity 200 | 0.805 | 0.492 |
| 2a default (k=20) | 0.717 | 0.568 |
| 2a tuned (k=40) | 0.721 | 0.560 |
Gain vs best single: tuned -0.17 (default -0.20). Fails.

| Digits (rare digit) | rare purity | global |
|---|---|---|
| perplexity 10 | 0.312 | 0.522 |
| perplexity 30 | 0.321 | 0.694 |
| perplexity 100 | 0.294 | 0.769 |
| perplexity 200 | 0.226 | 0.759 |
| 2a tuned | 0.320 | 0.724 |
Gain vs best single: +0.11 in rescaled units, i.e. same rare purity as perplexity 30 with global +0.03.
Per-run sd of global at perplexity 30 is 0.071 (18 runs, s.e. ~0.017), so +0.03 is about 1.8 s.e.: suggestive, not established.
