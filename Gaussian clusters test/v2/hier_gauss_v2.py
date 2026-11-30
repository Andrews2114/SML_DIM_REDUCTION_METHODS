"""v2: larger, heterogeneous hierarchical Gaussian test.
3 super-clusters x 4 sub-clusters, d=30. Sub-cluster sizes differ per super-cluster (150 / 300 / 600 points),
so no single perplexity is natural for all of the data (heterogeneous scales).
All perplexities <= 200 (<5% of n).
"""
import sys, os, json, itertools, numpy as np, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.environ.get('EXP', '/home/claude/exp'))
import sweep as S
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist, squareform
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_predict

G, M, DIM, SIGMA, SUBSEP = 3, 4, 30, 2.2, 6.0
SIZES = [150, 300, 600]                       # points per sub-cluster in super-cluster g
RATIOS = [float(a) for a in os.environ.get('RATIOS', '1.5,6,12').split(',')]
GRID = [10, 30, 50, 100, 150, 200]
w_ = lambda ps: [p/sum(ps) for p in ps]
POL = {f'S{p}': ([p], [1.0]) for p in GRID}
POL['MS-E{10,100}'] = ([10, 100], w_([10, 100]))
POL['MS-E{30,200}'] = ([30, 200], w_([30, 200]))
POL['MS-U{30,200}'] = ([30, 200], [.5, .5])
POL['MS-E{10,50,200}'] = ([10, 50, 200], w_([10, 50, 200]))
SEEDS = int(os.environ.get('SEEDS', 5))
OUT = os.environ.get('OUT', 'out_v2'); os.makedirs(OUT, exist_ok=True)

def make_data(r, seed):
    rng = np.random.RandomState(2000 + seed); D = r * SUBSEP
    sup = rng.randn(G, DIM) * D / np.sqrt(DIM)
    X, fine = [], []
    for g in range(G):
        for m in range(M):
            c = sup[g] + rng.randn(DIM) * SUBSEP / np.sqrt(DIM)
            X.append(c + SIGMA * rng.randn(SIZES[g], DIM)); fine += [g*M + m] * SIZES[g]
    fine = np.array(fine); return np.vstack(X), fine, fine // M

def metrics(X, Y, fine, coarse):
    cl = np.unique(fine)
    cen = lambda Z: np.vstack([Z[fine == k].mean(0) for k in cl])
    dl = pdist(cen(Y)); sup_of = cl // M
    same = np.array([sup_of[i] == sup_of[j] for i, j in itertools.combinations(range(len(cl)), 2)])
    sep = float(dl[~same].mean() / dl[same].mean())
    pred = cross_val_predict(KNeighborsClassifier(10), Y, fine, cv=5)
    ok = (pred == fine)
    out = dict(sep=sep, fine_acc=float(ok.mean()), glob=float(spearmanr(pdist(cen(X)), dl)[0]))
    for g in range(G): out[f'fine_acc_super{g+1}'] = float(ok[coarse == g].mean())
    return out

def run(r):
    out = f'{OUT}/r{r}.json'
    if os.path.exists(out): return
    res = {}
    for s in range(SEEDS):
        X, fine, coarse = make_data(r, s)
        for name, (perps, wts) in POL.items():
            aff = S.make_aff(X, perps, wts, seed=s); Y = S.embed(X, aff, s)
            res.setdefault(name, []).append(metrics(X, Y, fine, coarse))
            if s == 0: np.save(f'{OUT}/emb_r{r}_{name}_s0.npy', Y)
        print('r', r, 'seed', s, 'done', flush=True)
        json.dump(res, open(out + '.partial', 'w'))
    json.dump(res, open(out, 'w'))

if __name__ == '__main__':
    for r in RATIOS: run(r)
