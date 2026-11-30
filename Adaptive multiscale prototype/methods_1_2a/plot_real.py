import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import vp, sweep as S, adaptive as A
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
BG = '#fcfcfb'
# ---------- Paul15 ----------
D = np.load('paul_prep.npz', allow_pickle=True); X, lab, dpt = D['X'], D['lab'], D['dpt']
GROUPS = [('MEP', ['7MEP'], '#52514e'), ('Erythroid', ['6Ery', '5Ery', '4Ery', '3Ery', '2Ery', '1Ery'], '#eb6834'),
          ('Megakaryocyte', ['8Mk'], '#6250d6'), ('Basophil/Eos', ['12Baso', '13Baso', '18Eos'], '#1baf7a'),
          ('GMP', ['9GMP', '10GMP'], '#143f78'), ('Monocyte', ['14Mo', '15Mo'], '#2a78d6'), ('Neutrophil', ['16Neu', '17Neu'], '#79a9e6'),
          ('DC', ['11DC'], '#c2185b'), ('Lymphoid', ['19Lymph'], '#a07a3c')]
T20, _ = vp.lid_T(X); T40, _ = vp.lid_T(X, k=40)
runs = [('perplexity 30', S.make_aff(X, [30], [1.])), ('perplexity 100', S.make_aff(X, [100], [1.])),
        ('method 2a (original, k=20)', vp.var_perp(X, T20)), ('method 2a (tuned, k=40)', vp.var_perp(X, T40))]
fig, axs = plt.subplots(2, 4, figsize=(17, 8.6), facecolor=BG)
for j, (nm, aff) in enumerate(runs):
    Y = A.embed(X, aff, 0)
    for row in (0, 1):
        ax = axs[row, j]; ax.set_facecolor(BG); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color('#d8d7d2')
        if row == 0:
            for g, members, c in GROUPS:
                m = np.isin(lab, members); ax.scatter(Y[m, 0], Y[m, 1], s=4, c=c, linewidths=0)
            ax.set_title(nm, fontsize=11)
        else:
            sc = ax.scatter(Y[:, 0], Y[:, 1], s=4, c=dpt, cmap='viridis', linewidths=0)
axs[0, 0].set_ylabel('coloured by cell type', fontsize=11); axs[1, 0].set_ylabel('coloured by pseudotime', fontsize=11)
fig.legend(handles=[Line2D([], [], marker='o', ls='', color=c, label=g) for g, _, c in GROUPS], loc='upper center', ncol=9, frameon=False, fontsize=9, bbox_to_anchor=(.5, .955))
cb = fig.colorbar(sc, ax=axs[1, :], fraction=.012, pad=.01); cb.set_label('pseudotime (differentiation)')
fig.suptitle('Paul15 blood progenitors (seed 0)', fontsize=13)
plt.savefig('paul15_embeddings.png', dpi=130, facecolor=BG, bbox_inches='tight')
# ---------- digits (rare digit 4, subset 0) ----------
d = load_digits(); Xall = PCA(30, random_state=0).fit_transform(StandardScaler().fit_transform(d.data)); yall = d.target
r = 4; rng = np.random.RandomState(1000*r); kept = rng.choice(np.where(yall == r)[0], 8, replace=False)
idx = np.sort(np.concatenate([np.where(yall != r)[0], kept])); Xd = Xall[idx]; y = yall[idx]; isr = np.isin(idx, kept)
T40d, _ = vp.lid_T(Xd, k=40)
runs = [('perplexity 30', S.make_aff(Xd, [30], [1.])), ('perplexity 100', S.make_aff(Xd, [100], [1.])), ('method 2a (tuned, k=40)', vp.var_perp(Xd, T40d))]
PAL = ['#2a78d6', '#eb6834', '#1baf7a', '#6250d6', None, '#a07a3c', '#c2185b', '#52514e', '#79a9e6', '#eda100']
fig, axs = plt.subplots(1, 3, figsize=(15, 5.2), facecolor=BG)
for ax, (nm, aff) in zip(axs, runs):
    Y = A.embed(Xd, aff, 0); ax.set_facecolor(BG); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color('#d8d7d2')
    for c in range(10):
        if c == r: continue
        m = y == c; ax.scatter(Y[m, 0], Y[m, 1], s=5, c=PAL[c], alpha=.55, linewidths=0)
        ax.annotate(str(c), Y[m].mean(0), fontsize=12, color='#0b0b0b', ha='center', va='center', weight='bold')
    ax.scatter(Y[isr, 0], Y[isr, 1], s=90, marker='*', c='#0b0b0b', edgecolors='#fcfcfb', linewidths=.6, zorder=3)
    ax.set_title(nm, fontsize=11)
fig.suptitle('Digits with only 8 images of digit 4 (black stars); other digits labelled at their centres (seed 0)', fontsize=12)
plt.tight_layout(rect=[0, 0, 1, .94]); plt.savefig('digits_rare4_embeddings.png', dpi=130, facecolor=BG)
