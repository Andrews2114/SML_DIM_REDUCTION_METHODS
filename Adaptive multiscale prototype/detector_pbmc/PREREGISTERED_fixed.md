# Pre-registration: fixed detector D2b (written before running)
D2b: mutual-10NN connected-component size m_i. m<=2 -> T=200 (background); 3<=m<=50 -> T=max(5, m/2); m>50 -> T=min(200, m/2); snap to grid.
Variable perplexity, no mixing. FRESH subsets (seeds differ from the first run: 100*n_keep+sub), n_keep in {5,10}, 4 subsets x 2 seeds.
Baselines: S30, S100, S200, D2 (original), GT (kept DCs T=5, others 200). Same metrics. Success: D2b dc_purity >= best single perplexity's AND cpd within 0.03 of S200, mean over subsets, and D2b gives small T (<30) to <=10% of cells.
