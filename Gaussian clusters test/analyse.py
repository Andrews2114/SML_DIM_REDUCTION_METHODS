import json, numpy as np, os, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = 'out'; RATIOS = [1.5, 3.0, 6.0, 12.0]
SINGLE = ['S5', 'S10', 'S30', 'S100', 'S200', 'S300']; MS = ['MS-E{10,100}', 'MS-E{30,300}', 'MS-U{30,300}']
MET = ['fine_acc', 'sib', 'sep', 'glob', 'coarse_acc']
R = {r: json.load(open(f'{OUT}/r{r}.json')) for r in RATIOS if os.path.exists(f'{OUT}/r{r}.json')}
def m(r, p, k): return np.array([d[k] for d in R[r][p]])
lines = ['# Hierarchical Gaussian test: results\n',
         'Metrics (mean over 3 seeds): fine_acc = fine-cluster kNN accuracy in the map (local); '
         'sib = fraction of sub-cluster centroids whose nearest map-neighbour sub-cluster is in the same super-cluster; '
         'sep = mean between-super / within-super centroid distance (global separation); '
         'glob = Spearman of centroid distances vs high-d.\n']
for r in R:
    lines.append(f'\n## gap ratio r = {r}  (high-d fine kNN acc {np.mean(R[r]["_hd_fine_acc"]):.3f})\n')
    lines.append('| policy | fine_acc | sib | sep | glob |\n|---|---|---|---|---|')
    for p in SINGLE + MS:
        lines.append(f'| {p} | ' + ' | '.join(f'{m(r,p,k).mean():.3f}' for k in ['fine_acc','sib','sep','glob']) + ' |')
    # frontier test: does any single perplexity weakly dominate each multiscale policy on (fine_acc, sep)?
    for q in MS:
        fa, sp_ = m(r,q,'fine_acc').mean(), m(r,q,'sep').mean()
        dom = [s for s in SINGLE if m(r,s,'fine_acc').mean() >= fa - 0.005 and m(r,s,'sep').mean() >= sp_ * 0.98]
        lines.append(f'\n- {q}: single perplexities matching it within tolerance on (fine_acc, sep): {dom if dom else "NONE (above the single-perplexity frontier)"}')
open('results.md', 'w').write('\n'.join(lines))
print('\n'.join(lines))
fig, ax = plt.subplots(1, len(R), figsize=(4.2*len(R), 3.8), sharey=True)
ax = np.atleast_1d(ax)
for a, r in zip(ax, R):
    xs = [m(r,s,'sep').mean() for s in SINGLE]; ys = [m(r,s,'fine_acc').mean() for s in SINGLE]
    a.plot(xs, ys, '-o', color='#1f77b4', label='single perplexity')
    for s, x, y in zip(SINGLE, xs, ys): a.annotate(s[1:], (x, y), textcoords='offset points', xytext=(3, 4), fontsize=7)
    for q, c in zip(MS, ['#d62728', '#2ca02c', '#9467bd']):
        a.plot(m(r,q,'sep').mean(), m(r,q,'fine_acc').mean(), 's', color=c, ms=8, label=q)
    a.set_title(f'gap ratio r={r}'); a.set_xlabel('global separation (sep) →')
ax[0].set_ylabel('local: fine-cluster kNN acc →'); ax[0].legend(fontsize=6)
plt.tight_layout(); plt.savefig('frontier.png', dpi=150)
