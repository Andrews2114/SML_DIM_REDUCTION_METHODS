import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import vp, sweep as S, adaptive as A
Z = np.load('coil_sets.npz'); X, grp, pose, ic = Z['XB'], Z['grpB'], Z['poseB'], Z['iscoilB']; T, _ = vp.lid_T(X)
runs = [('perplexity 10', S.make_aff(X, [10], [1.])), ('perplexity 30 (default)', S.make_aff(X, [30], [1.])),
        ('perplexity 100', S.make_aff(X, [100], [1.])), ('method 2a (adaptive scale)', vp.var_perp(X, T))]
fig, axs = plt.subplots(1, 4, figsize=(18, 4.9), facecolor='#fcfcfb')
for ax, (nm, aff) in zip(axs, runs):
    Y = A.embed(X, aff, 0); ax.set_facecolor('#fcfcfb'); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color('#d8d7d2')
    ax.scatter(Y[~ic, 0], Y[~ic, 1], s=5, c='#b5b4ae', linewidths=0)
    for g in np.unique(grp[~ic]): c = Y[grp == g].mean(0); ax.annotate(str(g - 100), c, fontsize=10, color='#0b0b0b', ha='center', va='center', weight='bold')
    sc = ax.scatter(Y[ic, 0], Y[ic, 1], s=8, c=pose[ic] * 5, cmap='twilight', vmin=0, vmax=360, linewidths=0)
    ax.set_title(nm, fontsize=11)
cb = fig.colorbar(sc, ax=axs, fraction=.01, pad=.01); cb.set_label('rotation angle (degrees)')
fig.suptitle('COIL-20 objects (coloured by rotation angle: each object should be a closed loop) mixed with handwritten digits (grey, labelled); seed 0', fontsize=12)
plt.savefig('coil_digits_embeddings.png', dpi=130, facecolor='#fcfcfb', bbox_inches='tight')
