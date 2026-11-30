import sys, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, '.'); import os
os.environ.setdefault('EXP', '/home/claude/exp'); os.environ.setdefault('OUT', 'out')
import importlib.util
src = open('hier_gauss.py').read().replace("os.environ.get('EXP', '../experiments')", "'/home/claude/exp'")
ns = {}; exec(compile(src, 'hg', 'exec'), ns)
make_data = ns['make_data']
RAT = [1.5, 3.0, 6.0, 12.0]; COLS = ['S10', 'S30', 'S100', 'S300', 'MS-E{30,300}']
SUP = ['#2a78d6', '#eb6834', '#1baf7a']; MK = ['o', 's', '^', 'D']
INK, INK2, BG = '#0b0b0b', '#52514e', '#fcfcfb'
fig, axs = plt.subplots(len(RAT), len(COLS), figsize=(3.1*len(COLS), 3.0*len(RAT)), facecolor=BG)
for i, r in enumerate(RAT):
    X, fine, coarse = make_data(r, 0)
    for j, nm in enumerate(COLS):
        ax = axs[i, j]; ax.set_facecolor(BG)
        Y = np.load(f'out/emb_r{r}_{nm}_s0.npy')
        for k in range(12):
            m = fine == k; g, s = k // 4, k % 4
            ax.scatter(Y[m, 0], Y[m, 1], s=9, marker=MK[s], c=SUP[g], alpha=.8, linewidths=0, edgecolors='none')
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color('#d8d7d2'); sp.set_linewidth(.8)
        if i == 0: ax.set_title(nm.replace('MS-E', 'multiscale ') if nm.startswith('MS') else 'perplexity ' + nm[1:], fontsize=11, color=INK)
        if j == 0: ax.set_ylabel(f'gap ratio r = {r}', fontsize=11, color=INK)
h = [Line2D([], [], marker='o', ls='', color=c, label=f'super-cluster {g+1}') for g, c in enumerate(SUP)]
h += [Line2D([], [], marker=m, ls='', color=INK2, label=f'sub-cluster {s+1} (within each)') for s, m in enumerate(MK)]
fig.legend(handles=h, loc='lower center', ncol=7, frameon=False, fontsize=9, labelcolor=INK2)
fig.suptitle('Hierarchical Gaussian data: t-SNE embeddings (seed 0). Colour = super-cluster, marker shape = sub-cluster', fontsize=12, color=INK, y=.995)
plt.tight_layout(rect=[0, .035, 1, .975]); plt.savefig('embeddings_grid.png', dpi=140, facecolor=BG)
