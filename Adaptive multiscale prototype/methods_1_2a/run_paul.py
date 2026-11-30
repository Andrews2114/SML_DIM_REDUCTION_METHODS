import json, numpy as np, warnings; warnings.filterwarnings('ignore')
import vp, sweep as S, adaptive as A
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
from sklearn.neighbors import NearestNeighbors
from sklearn.manifold import trustworthiness
D = np.load('paul_prep.npz', allow_pickle=True); X, lab, dpt = D['X'], D['lab'], D['dpt']
cls = sorted(set(lab)); cenH = np.array([X[lab == c].mean(0) for c in cls])
BR = [['7MEP', '6Ery', '5Ery', '4Ery', '3Ery', '2Ery', '1Ery'], ['10GMP', '9GMP', '14Mo', '15Mo', '16Neu', '17Neu']]
rng = np.random.RandomState(0); pairs = []
for br in BR:
    idx = np.where(np.isin(lab, br))[0]; pairs.append((idx[rng.randint(0, len(idx), 4000)], idx[rng.randint(0, len(idx), 4000)]))
def metrics(Y):
    to = np.mean([spearmanr(np.abs(dpt[i]-dpt[j]), np.linalg.norm(Y[i]-Y[j], axis=1))[0] for i, j in pairs])
    nn = NearestNeighbors(n_neighbors=11).fit(Y).kneighbors(Y, return_distance=False)[:, 1:]
    return dict(traj_order=float(to), purity=float((lab[nn] == lab[:, None]).mean()),
                cpd=float(spearmanr(pdist(cenH), pdist(np.array([Y[lab == c].mean(0) for c in cls])))[0]), trust=float(trustworthiness(X, Y, n_neighbors=15)))
if __name__ == '__main__':
    T, _ = vp.lid_T(X)
    pol = {f'S{p}': (lambda p=p: S.make_aff(X, [p], [1.], seed=0)) for p in (10, 30, 100, 200)}; pol['M2a LID'] = lambda: vp.var_perp(X, T)
    res = {}
    for nm, mk in pol.items():
        aff = mk(); res[nm] = [metrics(A.embed(X, aff, s)) for s in range(5)]; json.dump(res, open('paul_results.json', 'w'))
        print(nm, {k: (round(float(np.mean([r[k] for r in res[nm]])), 3), round(float(np.std([r[k] for r in res[nm]], ddof=1)/np.sqrt(5)), 3)) for k in res[nm][0]}, flush=True)
