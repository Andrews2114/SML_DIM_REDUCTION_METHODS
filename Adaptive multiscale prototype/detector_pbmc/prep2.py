import numpy as np, scanpy as sc, warnings, json; warnings.filterwarnings('ignore')
a = sc.read_h5ad('/mnt/user-data/uploads/SML_DIM_REDUCTION_METHODS/data/pbmc3k.h5ad'); print('raw', a.shape)
sc.pp.filter_cells(a, min_genes=200); sc.pp.filter_genes(a, min_cells=3)
a.var['mt'] = np.asarray(a.var_names.str.startswith('MT-'), dtype=bool)
sc.pp.calculate_qc_metrics(a, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)
a = a[(a.obs.n_genes_by_counts < 2500) & (a.obs.pct_counts_mt < 5)].copy(); print('after QC', a.shape)
sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a); a.raw = a
sc.pp.highly_variable_genes(a, n_top_genes=2000, flavor='seurat')
b = a[:, a.var.highly_variable].copy(); sc.pp.scale(b, max_value=10); sc.tl.pca(b, n_comps=50, random_state=0)
sc.pp.neighbors(b, n_neighbors=15, n_pcs=50, random_state=0)
sc.tl.leiden(b, resolution=1.0, random_state=0, flavor='igraph', n_iterations=2, directed=False, key_added='leiden1')
sc.tl.leiden(b, resolution=1.5, random_state=0, flavor='igraph', n_iterations=2, directed=False, key_added='leiden15')
X = b.obsm['X_pca'].astype(np.float64); old = np.load('/home/claude/oos/pbmc/pbmc3k_prep.npz', allow_pickle=True)
print('X matches earlier prep:', X.shape == old['X'].shape and np.allclose(np.abs(X), np.abs(old['X']), atol=1e-4))
M = {'Megakaryocyte': ['PPBP', 'PF4', 'GNG11'], 'DC': ['FCER1A', 'CLEC10A'], 'CD14mono': ['CD14', 'LYZ', 'S100A8', 'S100A9'],
     'FCGR3Amono': ['FCGR3A', 'MS4A7'], 'B': ['MS4A1', 'CD79A', 'CD79B'], 'NK': ['GNLY', 'KLRD1', 'GZMB'], 'CD8T': ['CD8A', 'CD8B'], 'T': ['CD3D', 'CD3E', 'IL7R']}
names = list(M); S = []
for k, g in M.items():
    g = [x for x in g if x in a.var_names]; sc.tl.score_genes(a, g, score_name='s_' + k, use_raw=False); S.append(a.obs['s_' + k].values)
S = np.array(S).T; Z = (S - S.mean(0)) / S.std(0); top = Z.argmax(1); mx = Z.max(1)
lab = np.where(mx > 1.0, top, -1)   # z>1 else unassigned
print({names[i]: int((lab == i).sum()) for i in range(len(names))}, 'unassigned', int((lab == -1).sum()))
np.savez('pbmc/det_prep.npz', X=X, leiden1=b.obs['leiden1'].astype(int).values, leiden15=b.obs['leiden15'].astype(int).values, marker=lab, names=np.array(names))
print('leiden1 sizes', sorted(b.obs['leiden1'].value_counts().tolist(), reverse=True))
