import json, numpy as np, scipy.sparse as sp, warnings; warnings.filterwarnings('ignore')
import adaptive as A, sweep as S
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.manifold import trustworthiness
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
from scipy.sparse.csgraph import connected_components
d = load_digits(); Xall = PCA(30, random_state=0).fit_transform(StandardScaler().fit_transform(d.data)); yall = d.target
GRID = np.array([5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200])
snap = lambda T: GRID[np.abs(np.log(np.clip(T, 5, 200))[:, None] - np.log(GRID)[None, :]).argmin(1)]
def var_perp(X, T):
    n = len(X); D2 = pairwise_distances(X, squared=True); C = np.zeros((n, n)); order = np.argsort(D2, 1)
    for t in np.unique(T):
        rows = np.where(T == t)[0]; P = A.cond_P(D2, float(t))[rows]; kk = int(min(3*t, n-1))
        keep = np.zeros_like(P, bool); keep[np.arange(len(rows))[:, None], order[rows, 1:kk+1]] = True
        P = np.where(keep, P, 0); C[rows] = P / P.sum(1, keepdims=True)
    return A.DenseAff(sp.csr_matrix((C + C.T) / (2*n)))
def comp_sizes(X, k=10):
    nn = NearestNeighbors(n_neighbors=k+1).fit(X).kneighbors(X, return_distance=False)[:, 1:]; n = len(X)
    G = sp.csr_matrix((np.ones(n*k), (np.repeat(np.arange(n), k), nn.ravel())), shape=(n, n)); _, c = connected_components(G.multiply(G.T), directed=False); return np.bincount(c)[c]
def d2b(m): return snap(np.where(m <= 2, 200.0, np.where(m <= 50, np.maximum(5.0, m/2.0), np.minimum(200.0, m/2.0))))
out = {}
for r in (4, 8, 9):
    for sub in range(2):
        rng = np.random.RandomState(1000*r + sub); ridx = np.where(yall == r)[0]; kept = rng.choice(ridx, 8, replace=False)
        idx = np.sort(np.concatenate([np.where(yall != r)[0], kept])); X = Xall[idx]; y = yall[idx]; isr = np.isin(idx, kept); ri = np.where(isr)[0]
        cls = [c for c in range(10) if c != r]; cenH = np.array([X[y == c].mean(0) for c in cls]); m = comp_sizes(X); Td = d2b(m)
        def metrics(Y):
            nn = NearestNeighbors(n_neighbors=8).fit(Y).kneighbors(Y[ri], return_distance=False)[:, 1:]
            cenY = np.array([Y[y == c].mean(0) for c in cls]); nr = ~isr
            return dict(rare=float(isr[nn].mean()), glob=float(spearmanr(pdist(cenH), pdist(cenY))[0]),
                        acc=float(cross_val_score(KNeighborsClassifier(15), Y[nr], y[nr], cv=5).mean()), trust=float(trustworthiness(X, Y, n_neighbors=15)))
        pol = {f'S{p}': S.make_aff(X, [p], [1.0], seed=0) for p in (5, 10, 30, 100, 200)}
        pol['GT (rare 5, rest 100)'] = var_perp(X, np.where(isr, 5, 100)); pol['GT2 (rare 5, rest 30)'] = var_perp(X, np.where(isr, 5, 30)); pol['D2b detector'] = var_perp(X, Td)
        info = dict(d2b_T_rare=Td[isr].tolist(), d2b_small_frac=float((Td < 30).mean()))
        for nm, aff in pol.items():
            for s in range(3): out.setdefault(f'r{r}_s{sub}', {}).setdefault(nm, []).append(metrics(A.embed(X, aff, s)))
        out[f'r{r}_s{sub}']['_info'] = info; json.dump(out, open('digits_results.json', 'w'))
        print(f'r={r} sub={sub}', info, {k: round(float(np.mean([x['rare'] for x in v])), 2) for k, v in out[f'r{r}_s{sub}'].items() if k != '_info'}, flush=True)
