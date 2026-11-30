"""Hierarchical Gaussian test: G superclusters x M subclusters, single vs multiscale t-SNE.
Generative model (d dims):
  super centre  c_g  ~ N(0, (D^2/d) I)            -> ||c_g - c_g'|| ~ D*sqrt(2)
  sub offset    o_gm ~ N(0, (s^2/d) I)            -> sub-centre = c_g + o_gm
  points        x    = sub-centre + sigma * N(0, I)
Gap ratio r = D/s controls how separated the two scales are.
"""
import sys, os, json, time, itertools, numpy as np, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.environ.get('EXP', '../experiments'))
import sweep as S
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

G, M, NPER, DIM, SIGMA, SUBSEP = 3, 4, 100, 30, 2.2, 6.0
RATIOS = [1.5, 3.0, 6.0, 12.0]
GRID = [5, 10, 30, 100, 200, 300]
w_ = lambda ps: [p/sum(ps) for p in ps]
POL = {f'S{p}': ([p], [1.0]) for p in GRID}
POL['MS-E{10,100}'] = ([10, 100], w_([10, 100]))
POL['MS-E{30,300}'] = ([30, 300], w_([30, 300]))
POL['MS-U{30,300}'] = ([30, 300], [.5, .5])
SEEDS = int(os.environ.get('SEEDS', 3))
OUT = os.environ.get('OUT', 'out'); os.makedirs(OUT, exist_ok=True)

def make_data(r, seed):
    rng = np.random.RandomState(1000 + seed)
    D = r * SUBSEP
    sup = rng.randn(G, DIM) * D / np.sqrt(DIM)
    X, fine, coarse = [], [], []
    for g in range(G):
        for m in range(M):
            c = sup[g] + rng.randn(DIM) * SUBSEP / np.sqrt(DIM)
            X.append(c + SIGMA * rng.randn(NPER, DIM))
            fine += [g*M + m] * NPER; coarse += [g] * NPER
    return np.vstack(X), np.array(fine), np.array(coarse)

def centroids(Y, lab):
    return np.vstack([Y[lab == k].mean(0) for k in np.unique(lab)])

def metrics(X, Y, fine, coarse):
    cf_h, cf_l = centroids(X, fine), centroids(Y, fine)
    dh, dl = pdist(cf_h), pdist(cf_l)
    glob = spearmanr(dh, dl)[0]                           # centroid-distance fidelity
    # sibling-NN: nearest other sub-centroid (in the map) lies in same supercluster
    from scipy.spatial.distance import squareform
    Dm = squareform(dl); np.fill_diagonal(Dm, np.inf)
    sup_of = np.arange(G*M) // M
    sib = float(np.mean(sup_of[Dm.argmin(1)] == sup_of))
    # local: fine-label kNN accuracy in map (5-fold CV), and super accuracy
    fa = float(cross_val_score(KNeighborsClassifier(10), Y, fine, cv=5).mean())
    ca = float(cross_val_score(KNeighborsClassifier(10), Y, coarse, cv=5).mean())
    # silhouette-like global separation: mean between-super / mean within-super centroid dist
    same = np.array([sup_of[i] == sup_of[j] for i, j in itertools.combinations(range(G*M), 2)])
    sep = float(dl[~same].mean() / dl[same].mean())
    return dict(glob=float(glob), sib=sib, fine_acc=fa, coarse_acc=ca, sep=sep)

def run(r):
    out = f'{OUT}/r{r}.json'
    if os.path.exists(out): return
    res = {}
    for s in range(SEEDS):
        X, fine, coarse = make_data(r, s)
        hd_fine = float(cross_val_score(KNeighborsClassifier(10), X, fine, cv=5).mean())
        res.setdefault('_hd_fine_acc', []).append(hd_fine)
        for name, (perps, wts) in POL.items():
            aff = S.make_aff(X, perps, wts, seed=s)
            Y = S.embed(X, aff, s)
            res.setdefault(name, []).append(metrics(X, Y, fine, coarse))
            np.save(f'{OUT}/emb_r{r}_{name}_s{s}.npy', Y) if s == 0 else None
        print('r', r, 'seed', s, 'done', flush=True)
    res['_labels_seed0'] = [make_data(r, 0)[1].tolist()]
    json.dump(res, open(out, 'w'))

if __name__ == '__main__':
    for r in ([float(a) for a in sys.argv[1:]] or RATIOS): run(r)
