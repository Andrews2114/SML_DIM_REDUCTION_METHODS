import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import curve_blobs as C, vp, sweep as S, adaptive as A
X, ic, b, t, K = C.make(0); Tl, _ = vp.lid_T(X)
runs = [('perplexity 10', S.make_aff(X, [10], [1.])), ('perplexity 100', S.make_aff(X, [100], [1.])),
        ('method 1: density rule', vp.var_perp(X, vp.density_T(X))), ('method 2a: dimension rule', vp.var_perp(X, Tl))]
BL = ['#d9d9d6', '#b5b4ae', '#8f8e88', '#6b6a65', '#47463f', '#22211d']
fig, axs = plt.subplots(1, 4, figsize=(16, 4.4), facecolor='#fcfcfb')
for ax, (nm, aff) in zip(axs, runs):
    Y = A.embed(X, aff, 0); ax.set_facecolor('#fcfcfb')
    for k in range(K): m = b == k; ax.scatter(Y[m, 0], Y[m, 1], s=7, c=BL[k], linewidths=0)
    sc = ax.scatter(Y[ic, 0], Y[ic, 1], s=9, c=t[ic], cmap='viridis', linewidths=0)
    ax.set_title(nm, fontsize=11); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color('#d8d7d2')
cb = fig.colorbar(sc, ax=axs, fraction=.012, pad=.01); cb.set_label('position along curve')
fig.suptitle('Folded curve (coloured by position along it) next to a chain of 6 blobs (grey, light→dark = chain order); seed 0', fontsize=12)
plt.savefig('curve_blobs_embeddings.png', dpi=140, facecolor='#fcfcfb', bbox_inches='tight')
