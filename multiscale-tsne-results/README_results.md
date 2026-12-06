# Numerical results and Paul15 figures (slides)

Three scripts that go in `scripts/` of the multiscale-tsne repository (next to `compare.py`); they use
`datasets/` and `mstsne/` from the repository unchanged. Run from the repository root:

```bash
python scripts/tune.py --seeds 5     # grid search on the five datasets (~25 min on 4 cores)
python scripts/plot_results.py       # results slide figures + LaTeX table
python scripts/plot_paul15.py        # Paul15 maps for the conclusion slide
```

`scripts/style.py` holds the shared figure style (serif text, the deck's blue/orange; figures are
saved with a transparent background, as PDF and PNG).

## What is tuned

* single-scale: perplexity K in {5, 10, 20, 30, 50, 100, 200, 300}
* multiscale: P_alpha = alpha P_s + (1 - alpha) P_l with K_s in {5, 10, 30}, K_l in {100, 300},
  alpha in {0.1, 0.25, 0.5, 0.75, 0.9}
* 5 seeds (random initialisation) per configuration; openTSNE settings as in `mstsne.embed`.
* Selection rule (same as `compare.py`): rescale L and G to the range spanned by the single
  perplexities, score = min(L', G'), keep the best single and the best multiscale configuration.
  The selection uses the same seeds as the reported means, so the "best" numbers are slightly optimistic
  for both methods alike.
* On the tiny-cluster sets (620 and 632 points) a perplexity above (n - 1)/3 is capped at (n - 1)/3
  (about 206), so K = 200 and K = 300 are almost the same there.

## Outputs

`figures/`
* `results_metrics.{pdf,png}`: for each dataset, L, G and min(L', G') for perplexity 30, the best
  single perplexity and the best multiscale configuration (mean over seeds, whiskers = 1 sd).
* `results_tradeoff.{pdf,png}`: L against G for every configuration, one panel per dataset; the single
  perplexities form a curve and multiscale wins where its dots lie above/right of it.
* `paul15_side_by_side.{pdf,png}`, `paul15_single.{pdf,png}`, `paul15_multiscale.{pdf,png}`: Paul15
  maps coloured by cell type, best single K and best (K_s, K_l, alpha). The multiscale map is
  rotated/reflected onto the single-scale one (Procrustes) so they read the same way. Each map uses
  the seed whose (L, G) is closest to the configuration's mean over seeds.
* `paul15_side_by_side_pseudotime.{pdf,png}`: the same two maps coloured by DPT pseudotime.

`results/`
* `tuning_runs.csv` (every run), `tuning_summary.csv` (means, sds, rescaled scores),
  `best_configs.json`, `results_table.tex` (selected configurations and their L, G),
  `paul15_embeddings.npz` (the two Paul15 embeddings, so the figures can be restyled without rerunning).
