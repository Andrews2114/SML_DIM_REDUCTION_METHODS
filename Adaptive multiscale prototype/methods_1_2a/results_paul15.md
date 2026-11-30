# Method 2a on Paul15 (pre-registration: PREREGISTERED_paul15.md)
5 seeds, mean (s.e.).
| policy | trajectory order | label purity | global (cpd) | trust |
|---|---|---|---|---|
| perplexity 10 | 0.684 (0.006) | 0.525 | 0.545 (0.006) | 0.908 |
| perplexity 30 | 0.757 (0.002) | 0.538 | 0.491 (0.002) | 0.914 |
| perplexity 100 | 0.807 (0.005) | 0.552 | 0.445 (0.017) | 0.912 |
| perplexity 200 | 0.805 (0.005) | 0.566 | 0.492 (0.017) | 0.905 |
| method 2a | 0.717 (0.002) | 0.538 | 0.568 (0.003) | 0.908 |
Verdict: fails the pre-registered criterion (trajectory order 0.717 vs 0.807 for perplexity 100).
2a does beat perplexity 10 on both trajectory order and cpd, and has the highest cpd of all policies.
Why: the real trajectory is not a thin folded curve. Estimated local dimension along the branches is 16-25 (synthetic curve: 1.8),
and larger perplexity improves trajectory order here (no short-circuiting to fix). The detector flags 50% of cells, mostly small clusters and
branch ends (Eos 89%, DC 87%, 1Ery 93%), i.e. it acts as an edge detector, as on the tiny-cluster data.
