import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import adaptive as A, designed2 as D, sweep as S
X, blob, tiny, K = D.make(); tm = tiny >= 0
runs = [('perplexity 30', S.make_aff(X, [30], [1.0])), ('perplexity 75', S.make_aff(X, [75], [1.0])),
        ('fixed mix {5,150}', A.adaptive_P(X, fixed_weights=[.5, 0, 0, .5])),
        ('oracle adaptive\n(tiny→5, blobs→50)', A.adaptive_P(X, T_override=np.where(tm, 5.0, 50.0)))]
BL = ['#bcd4f2', '#8fb8ea', '#5b9be6', '#2a78d6', '#1a56a3', '#143f78']      # chain position 0..5, light -> dark
TC = ['#eb6834', '#1baf7a', '#6250d6', '#c2185b']; TM = ['D', 'D', 'D', 'D']   # tiny clusters
fig, axs = plt.subplots(1, 4, figsize=(16, 4.4), facecolor='#fcfcfb')
for ax, (nm, aff) in zip(axs, runs):
    Y = A.embed(X, aff, 0); ax.set_facecolor('#fcfcfb')
    for k in range(K): m = blob == k; ax.scatter(Y[m, 0], Y[m, 1], s=9, c=BL[k], alpha=.85, linewidths=0)
    for t in range(4): m = tiny == t; ax.scatter(Y[m, 0], Y[m, 1], s=46, c=TC[t], marker='D', edgecolors='#0b0b0b', linewidths=.6, zorder=3)
    ax.set_title(nm, fontsize=11); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color('#d8d7d2')
from matplotlib.lines import Line2D
h = [Line2D([], [], marker='o', ls='', color=BL[k], label=f'blob {k+1}') for k in (0, 5)] + \
    [Line2D([], [], marker='D', ls='', color=TC[t], mec='#0b0b0b', label=f'tiny cluster {t+1} (8 pts)') for t in range(4)]
fig.legend(handles=h, loc='lower center', ncol=6, frameon=False, fontsize=9)
fig.suptitle('Chain of 6 blobs (light→dark = chain order) with 4 tiny clusters of 8 points (diamonds); seed 0', fontsize=12)
plt.tight_layout(rect=[0, .07, 1, .94]); plt.savefig('oracle_embeddings.png', dpi=140, facecolor='#fcfcfb')
