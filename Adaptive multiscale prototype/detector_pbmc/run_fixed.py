import json, os, sys, numpy as np, scipy.sparse as sp, scanpy as sc, warnings; warnings.filterwarnings('ignore')
import adaptive as A, sweep as S
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.manifold import trustworthiness
sc.settings.verbosity = 0
full = sc.read_h5ad('/mnt/user-data/uploads/SML_DIM_REDUCTION_METHODS/data/pbmc3k.h5ad')
sc.pp.filter_cells(full, min_genes=200); sc.pp.filter_genes(full, min_cells=3)
full.var['mt'] = np.asarray(full.var_names.str.startswith('MT-'), dtype=bool)
sc.pp.calculate_qc_metrics(full, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)
full = full[(full.obs.n_genes_by_counts < 2500) & (full.obs.pct_counts_mt < 5)].copy()
Dp = np.load('pbmc/det_prep.npz', allow_pickle=True); l1, lab, names = Dp['leiden1'], Dp['marker'], list(Dp['names']); DC = names.index('DC')
true_dc = np.where((l1 == 6) & (lab == DC))[0]; drop = (lab == DC) | (l1 == 6); base = np.where(~drop)[0]
print('true DCs', len(true_dc), 'base cells', len(base), flush=True)
GRID = np.array([5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200])
snap = lambda T: GRID[np.abs(np.log(np.clip(T, 5, 200))[:, None] - np.log(GRID)[None, :]).argmin(1)]
def prep(idx):
    a = full[idx].copy(); sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=2000, flavor='seurat'); a = a[:, a.var.highly_variable].copy()
    sc.pp.scale(a, max_value=10); sc.tl.pca(a, n_comps=50, random_state=0)
    sc.pp.neighbors(a, n_neighbors=15, n_pcs=50, random_state=0)
    sc.tl.leiden(a, resolution=1.0, random_state=0, flavor='igraph', n_iterations=2, directed=False)
    return a.obsm['X_pca'].astype(np.float64), a.obs['leiden'].astype(int).values
def var_perp(X, T):
    n = len(X); D2 = pairwise_distances(X, squared=True); C = np.zeros((n, n)); order = np.argsort(D2, 1)
    for t in np.unique(T):
        rows = np.where(T == t)[0]; P = A.cond_P(D2, float(t))[rows]; kk = int(min(3*t, n-1))
        keep = np.zeros_like(P, bool); keep[np.arange(len(rows))[:, None], order[rows, 1:kk+1]] = True
        P = np.where(keep, P, 0); C[rows] = P / P.sum(1, keepdims=True)
    return A.DenseAff(sp.csr_matrix((C + C.T) / (2*n)))
def d2b_T(m):
    T = np.where(m <= 2, 200.0, np.where(m <= 50, np.maximum(5.0, m/2.0), np.minimum(200.0, m/2.0))); return snap(T)
def mutual_comp_sizes(X, k=10):
    nn = NearestNeighbors(n_neighbors=k+1).fit(X).kneighbors(X, return_distance=False)[:, 1:]; n = len(X)
    G = sp.csr_matrix((np.ones(n*k), (np.repeat(np.arange(n), k), nn.ravel())), shape=(n, n)); M = G.multiply(G.T)
    _, comp = connected_components(M, directed=False); return np.bincount(comp)[comp]
out = {}; SEEDS = 2
for n_keep in (5, 10):
    for sub in range(4):
        rng = np.random.RandomState(100*n_keep + sub); kept = rng.choice(true_dc, n_keep, replace=False)
        idx = np.sort(np.concatenate([base, kept])); isdc = np.isin(idx, kept); labs = lab[idx]
        X, leid = prep(idx); n = len(X)
        T1 = snap(np.bincount(leid)[leid] / 2.0); msz = mutual_comp_sizes(X); T2 = snap(msz / 2.0); T2b = d2b_T(msz); TG = np.where(isdc, 5, 200)
        info = dict(D1_T_dc=T1[isdc].tolist(), D2_T_dc=T2[isdc].tolist(), D1_frac_small=float((T1 < 30).mean()), D2_frac_small=float((T2 < 30).mean()), D2b_T_dc=T2b[isdc].tolist(), D2b_frac_small=float((T2b < 30).mean()))
        print(f'n_keep={n_keep} sub={sub} n={n}', info, flush=True)
        types = [t for t in range(len(names)) if t != DC and (labs == t).sum() > 5]
        cenH = np.array([X[labs == t].mean(0) for t in types]); dci = np.where(isdc)[0]
        def metrics(Y):
            nn = NearestNeighbors(n_neighbors=n_keep).fit(Y).kneighbors(Y[dci], return_distance=False)[:, 1:]
            pur = float(isdc[nn].mean()); cenY = np.array([Y[labs == t].mean(0) for t in types])
            return dict(dc_purity=pur, cpd=float(spearmanr(pdist(cenH), pdist(cenY))[0]), trust=float(trustworthiness(X, Y, n_neighbors=15)))
        pol = {f'S{p}': S.make_aff(X, [p], [1.0], seed=0) for p in (30, 100, 200)}
        pol.update({'D1 Leiden size': var_perp(X, T1), 'D2 mutual-kNN comp': var_perp(X, T2), 'D2b fixed': var_perp(X, T2b), 'GT scale': var_perp(X, TG)})
        for nm, aff in pol.items():
            for s in range(SEEDS): out.setdefault(f'n{n_keep}', {}).setdefault(nm, []).append(metrics(A.embed(X, aff, s)))
        out.setdefault('info', {})[f'n{n_keep}_sub{sub}'] = info
        json.dump(out, open('fixed_results.json', 'w'))
        print({nm: round(float(np.mean([r['dc_purity'] for r in v[-SEEDS:]])), 2) for nm, v in out[f'n{n_keep}'].items()}, flush=True)
