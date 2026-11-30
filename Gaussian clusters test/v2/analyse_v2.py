"""Analysis v2. Frontier test: for each seed, interpolate the single-perplexity curve fine_acc(sep) piecewise-linearly
(in sep) and compare each multiscale point against it. excess = fine_acc(MS) - fine_acc_curve(sep(MS)).
Positive = above the single-perplexity frontier. Mean +/- s.e. over seeds, plus sign count.
Only meaningful when sep(MS) lies inside the range of the single-perplexity seps (else 'outside')."""
import json, os, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = 'out_v2'; SINGLE = ['S10', 'S30', 'S50', 'S100', 'S150', 'S200']
MS = ['MS-E{10,100}', 'MS-E{30,200}', 'MS-U{30,200}', 'MS-E{10,50,200}']
RATIOS = sorted(float(f[1:-5]) for f in os.listdir(OUT) if f.startswith('r') and f.endswith('.json') and 'partial' not in f)
R = {r: json.load(open(f'{OUT}/r{r}.json')) for r in RATIOS}
def arr(r, p, k): return np.array([d[k] for d in R[r][p]])
L = ['# v2 results: larger, heterogeneous hierarchical Gaussian test\n',
     'n = 4200 (sub-cluster sizes 150 / 300 / 600 in super-clusters 1 / 2 / 3), d = 30, perplexities <= 200, 5 seeds.\n',
     'fine_acc = fine-cluster kNN accuracy in the map; sep = between-super / within-super centroid distance.\n']
for r in RATIOS:
    L.append(f'\n## gap ratio r = {r}\n\n| policy | fine_acc | s.e. | sep | fine_acc super1 (150/sub) | super2 (300) | super3 (600) |\n|---|---|---|---|---|---|---|')
    for p in SINGLE + MS:
        fa = arr(r, p, 'fine_acc'); L.append(f'| {p} | {fa.mean():.3f} | {fa.std(ddof=1)/np.sqrt(len(fa)):.3f} | {arr(r,p,"sep").mean():.2f} | ' +
            ' | '.join(f'{arr(r,p,f"fine_acc_super{g}").mean():.3f}' for g in (1, 2, 3)) + ' |')
    L.append('\nFrontier test (excess fine_acc over interpolated single-perplexity curve at the same sep, paired by seed):\n')
    ns = len(arr(r, SINGLE[0], 'sep'))
    for q in MS:
        ex = []
        for s in range(ns):
            xs = np.array([arr(r, p, 'sep')[s] for p in SINGLE]); ys = np.array([arr(r, p, 'fine_acc')[s] for p in SINGLE])
            o = np.argsort(xs); xq = arr(r, q, 'sep')[s]
            if xs.min() <= xq <= xs.max(): ex.append(arr(r, q, 'fine_acc')[s] - np.interp(xq, xs[o], ys[o]))
        if len(ex) < ns: L.append(f'- {q}: sep outside single-perplexity range in {ns-len(ex)}/{ns} seeds (test on {len(ex)} seeds)' + (f': excess {np.mean(ex):+.4f} +/- {np.std(ex,ddof=1)/np.sqrt(len(ex)):.4f}' if len(ex) > 1 else ''))
        else: L.append(f'- {q}: excess {np.mean(ex):+.4f} +/- {np.std(ex,ddof=1)/np.sqrt(len(ex)):.4f} (s.e.); positive in {sum(e>0 for e in ex)}/{len(ex)} seeds')
open('results_v2.md', 'w').write('\n'.join(L)); print('\n'.join(L))
fig, ax = plt.subplots(1, len(RATIOS), figsize=(4.4*len(RATIOS), 3.9), sharey=True); ax = np.atleast_1d(ax)
cols = ['#eb6834', '#1baf7a', '#6250d6', '#eda100']
for a, r in zip(ax, RATIOS):
    xs = [arr(r, p, 'sep').mean() for p in SINGLE]; ys = [arr(r, p, 'fine_acc').mean() for p in SINGLE]
    es = [arr(r, p, 'fine_acc').std(ddof=1)/np.sqrt(len(arr(r, p, 'fine_acc'))) for p in SINGLE]
    a.errorbar(xs, ys, yerr=es, fmt='-o', color='#2a78d6', lw=1.5, ms=5, label='single perplexity', capsize=2)
    for p, x, y in zip(SINGLE, xs, ys): a.annotate(p[1:], (x, y), textcoords='offset points', xytext=(3, 5), fontsize=7)
    for q, c in zip(MS, cols):
        f = arr(r, q, 'fine_acc'); a.errorbar(arr(r, q, 'sep').mean(), f.mean(), yerr=f.std(ddof=1)/np.sqrt(len(f)), fmt='s', color=c, ms=7, label=q, capsize=2)
    a.set_title(f'gap ratio r = {r}'); a.set_xlabel('global separation (sep) →'); a.grid(alpha=.2)
ax[0].set_ylabel('local: fine-cluster kNN accuracy →'); ax[0].legend(fontsize=6)
plt.tight_layout(); plt.savefig('frontier_v2.png', dpi=150)
