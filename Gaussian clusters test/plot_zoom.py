import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
src = open('hier_gauss.py').read().replace("os.environ.get('EXP', '../experiments')", "'/home/claude/exp'")
ns = {}; exec(compile(src, 'hg', 'exec'), ns); make_data = ns['make_data']
COLS = ['S30', 'S100', 'S300', 'MS-E{30,300}']; RAT = [6.0, 12.0]
SUBC = ['#1a4f94', '#2a78d6', '#79a9e6', '#b9d2f2']; MK = ['o', 's', '^', 'D']
fig, axs = plt.subplots(len(RAT), len(COLS), figsize=(3.2*len(COLS), 3.2*len(RAT)), facecolor='#fcfcfb')
for i, r in enumerate(RAT):
    X, fine, coarse = make_data(r, 0)
    for j, nm in enumerate(COLS):
        ax = axs[i, j]; ax.set_facecolor('#fcfcfb'); Y = np.load(f'out/emb_r{r}_{nm}_s0.npy')
        for s in range(4):
            m = fine == s   # super-cluster 1, sub-clusters 0..3
            ax.scatter(Y[m, 0], Y[m, 1], s=14, marker=MK[s], c=SUBC[s], alpha=.9, linewidths=.3, edgecolors='#fcfcfb')
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color('#d8d7d2')
        if i == 0: ax.set_title(nm.replace('MS-E', 'multiscale ') if nm.startswith('MS') else 'perplexity ' + nm[1:], fontsize=11)
        if j == 0: ax.set_ylabel(f'gap ratio r = {r}', fontsize=11)
fig.suptitle('Zoom on super-cluster 1 only: are its 4 sub-clusters still distinguishable? (shade and shape = sub-cluster)', fontsize=11)
plt.tight_layout(rect=[0, 0, 1, .96]); plt.savefig('zoom_supercluster1.png', dpi=140, facecolor='#fcfcfb')
