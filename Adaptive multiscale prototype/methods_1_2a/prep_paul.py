import numpy as np, scanpy as sc, warnings; warnings.filterwarnings('ignore')
import vp
a = sc.read_h5ad('/mnt/user-data/uploads/SML_DIM_REDUCTION_METHODS/data/paul/paul15.h5ad')
sc.pp.recipe_zheng17(a); sc.tl.pca(a, n_comps=50, random_state=0)
sc.pp.neighbors(a, n_neighbors=15, n_pcs=50, random_state=0); sc.tl.diffmap(a); a.uns['iroot'] = int(a.uns['iroot']); sc.tl.dpt(a)
X = a.obsm['X_pca'].astype(np.float64); lab = a.obs['paul15_clusters'].astype(str).values; dpt = a.obs['dpt_pseudotime'].values
np.savez('paul_prep.npz', X=X, lab=lab, dpt=dpt)
T, l = vp.lid_T(X)
import pandas as pd
df = pd.DataFrame(dict(lab=lab, lid=l, low=(T == 10), dpt=dpt)).groupby('lab').agg(n=('lid', 'size'), lid=('lid', 'median'), low=('low', 'mean'), dpt=('dpt', 'median')).sort_values('dpt')
print(df.round(2)); print('fraction low-T overall', (T == 10).mean(), 'finite dpt', np.isfinite(dpt).mean())
