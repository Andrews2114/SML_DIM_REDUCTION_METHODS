"""Out-of-sample pilot on PBMC 3k: how well does a fitted t-SNE map carry to unseen cells?
Extensions: T-default (openTSNE transform defaults: perplexity 5, k=25), T-matched (perplexity = training effective perplexity,
k = 3*perplexity), BARY (30-NN barycentric in PCA space).
Metrics on the 20% held-out cells: nn15 = overlap of 15 nearest TRAIN neighbours in PCA space vs in the map;
acc_fine / acc_coarse = kNN(15) accuracy in the train map; range = max|Y_test| / max|Y_train|."""
import sys, json, os, numpy as np, openTSNE, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/exp')
import sweep as S
from openTSNE import TSNE, TSNEEmbedding, affinity
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier
from sklearn.metrics import pairwise_distances
D = np.load('pbmc/pbmc3k_prep.npz', allow_pickle=True)
X, fine, coarse = D['X'], D['fine'], D['coarse']; n = len(X)
rng = np.random.RandomState(123); perm = rng.permutation(n); te = np.sort(perm[:n//5]); tr = np.sort(perm[n//5:])
Xtr, Xte = X[tr], X[te]; hd = NearestNeighbors(n_neighbors=15).fit(Xtr).kneighbors(Xte, return_distance=False)
d = pairwise_distances(Xte, Xtr, squared=True); idx = np.argsort(d, 1)[:, :30]; dd = np.take_along_axis(d, idx, 1)
bw = np.exp(-dd/np.median(dd, 1, keepdims=True)); bw /= bw.sum(1, keepdims=True)
w_ = lambda ps: [p/sum(ps) for p in ps]
# (perps, weights, matched perplexity for transform)  -- effective perplexity e^{JS} prod Perp^alpha as measured earlier on PBMC
POL = {'S10': ([10], [1.], 10), 'S30': ([30], [1.], 30), 'S100': ([100], [1.], 100), 'S200': ([200], [1.], 200),
       'MS-U{10,100}': ([10, 100], [.5, .5], 38), 'MS-E{10,100}': ([10, 100], w_([10, 100]), 86)}
SEEDS = int(os.environ.get('SEEDS', 4)); os.makedirs('out', exist_ok=True)
def ov(a, b): return float(np.mean([len(set(x) & set(y))/15 for x, y in zip(a, b)]))
def score(Ytr, Yte):
    mp = NearestNeighbors(n_neighbors=15).fit(Ytr).kneighbors(Yte, return_distance=False)
    out = dict(nn15=ov(hd, mp), range=float(np.abs(Yte).max()/np.abs(Ytr).max()))
    for nm, lab in (('fine', fine), ('coarse', coarse)):
        out['acc_'+nm] = float((KNeighborsClassifier(15).fit(Ytr, lab[tr]).predict(Yte) == lab[te]).mean())
    return out
def run(name):
    f = f'out/{name}.json'
    if os.path.exists(f): return
    perps, wts, pm = POL[name]; aff = S.make_aff(Xtr, perps, wts, seed=0); rows = []
    for s in range(SEEDS):
        init = openTSNE.initialization.random(len(Xtr), random_state=s)
        Ytr = np.asarray(TSNE(n_jobs=2, random_state=s).fit(Xtr, affinities=aff, initialization=init))
        r = dict(seed=s, BARY=score(Ytr, (Ytr[idx]*bw[:, :, None]).sum(1)))
        for tag, kw in (('T-default', dict()), ('T-matched', dict(perplexity=pm, k=min(3*pm, len(Xtr)-1)))):
            try:
                aux = affinity.PerplexityBasedNN(Xtr, perplexity=pm, n_jobs=2, random_state=0)
                emb = TSNEEmbedding(Ytr.copy(), aux, n_jobs=2, random_state=s)
                Yte = np.asarray(emb.transform(Xte, **kw)); r[tag] = score(Ytr, Yte)
            except Exception as e: r[tag] = dict(error=str(e)[:120])
        rows.append(r)
    json.dump(dict(policy=name, rows=rows), open(f, 'w'))
    m = lambda t, k: np.nanmean([x[t][k] for x in rows if k in x[t]])
    print(name, {t: (round(m(t, 'nn15'), 3), round(m(t, 'acc_fine'), 3), round(m(t, 'range'), 2)) for t in ('BARY', 'T-default', 'T-matched')}, flush=True)
if __name__ == '__main__':
    for nm in (sys.argv[1:] or POL): run(nm)
