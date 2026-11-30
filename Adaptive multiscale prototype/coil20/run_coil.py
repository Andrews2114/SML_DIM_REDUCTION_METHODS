import json, numpy as np, warnings; warnings.filterwarnings('ignore')
import vp, sweep as S, adaptive as A
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
from sklearn.neighbors import NearestNeighbors
Z = np.load('coil_sets.npz'); out = {}
def make_metric(X, grp, pose, iscoil):
    gs = np.unique(grp); cenH = np.array([X[grp == g].mean(0) for g in gs]); rng = np.random.RandomState(0); P = []
    for o in np.unique(grp[iscoil]):
        idx = np.where(grp == o)[0]; i, j = idx[rng.randint(0, len(idx), 3000)], idx[rng.randint(0, len(idx), 3000)]; P.append((i, j))
    def m(Y):
        lo = np.mean([spearmanr(np.minimum(np.abs(pose[i]-pose[j]), 72-np.abs(pose[i]-pose[j])), np.linalg.norm(Y[i]-Y[j], axis=1))[0] for i, j in P])
        cpd = spearmanr(pdist(cenH), pdist(np.array([Y[grp == g].mean(0) for g in gs])))[0]
        nn = NearestNeighbors(n_neighbors=11).fit(Y).kneighbors(Y, return_distance=False)[:, 1:]
        return [float(lo), float(cpd), float((grp[nn] == grp[:, None]).mean())]
    return m
sets = {'A: COIL-20 alone': (Z['XA'], Z['objA'], Z['poseA'], np.ones(len(Z['XA']), bool)),
        'B: COIL loops + digits': (Z['XB'], Z['grpB'], Z['poseB'], Z['iscoilB'])}
for name, (X, grp, pose, ic) in sets.items():
    met = make_metric(X, grp, pose, ic); T, _ = vp.lid_T(X)
    pols = {f'S{p}': S.make_aff(X, [p], [1.], seed=0) for p in (10, 30, 100, 200)}; pols['2a'] = vp.var_perp(X, T)
    out[name] = {nm: [met(A.embed(X, aff, s)) for s in range(5)] for nm, aff in pols.items()}
    out[name + ' _lowT'] = dict(coil=float((T[ic] == 10).mean()), other=float((T[~ic] == 10).mean()) if (~ic).any() else None)
    json.dump(out, open('coil_results.json', 'w'))
    for nm, v in out[name].items(): a = np.array(v); print(name, nm, np.round(a.mean(0), 3), np.round(a.std(0, ddof=1)/np.sqrt(len(a)), 3), flush=True)
