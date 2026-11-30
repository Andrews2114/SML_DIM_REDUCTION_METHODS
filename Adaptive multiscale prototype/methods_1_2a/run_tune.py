import json, sys, numpy as np, warnings; warnings.filterwarnings('ignore')
import vp, sweep as S, adaptive as A, designed2 as D, curve_blobs as C
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
from sklearn.neighbors import NearestNeighbors
KS = (10, 20, 40); PAIRS = ((10, 100), (30, 100), (10, 200), (30, 200)); SING = (10, 30, 100, 200)
CONF = {f'k{k}_{lo}-{hi}': (k, lo, hi) for k in KS for lo, hi in PAIRS}
res = json.load(open('tune.json')) if len(sys.argv) > 1 else {}
def save(): json.dump(res, open('tune.json', 'w'))
def run(ds, datas, metric, seeds_per):
    r = res.setdefault(ds, {})
    for di, X in enumerate(datas):
        lids = {k: vp.lid_mle(X, k) for k in KS}
        pols = {f'S{p}': (lambda p=p: S.make_aff(X, [p], [1.], seed=0)) for p in SING}
        for nm, (k, lo, hi) in CONF.items():
            def mk(k=k, lo=lo, hi=hi):
                l = np.log(lids[k]); c = np.array([l.min(), l.max()])
                for _ in range(50):
                    g = np.abs(l[:, None] - c[None, :]).argmin(1); c = np.array([l[g == j].mean() if (g == j).any() else c[j] for j in (0, 1)])
                return vp.var_perp(X, np.where(g == 0, lo, hi))
            pols[nm] = mk
        for nm, mkf in pols.items():
            aff = mkf()
            for s in range(seeds_per): r.setdefault(nm, []).append(metric(di, A.embed(X, aff, s)))
        save(); print(ds, 'data', di, 'done', flush=True)
# curve + blobs
cd = [C.make(s) for s in range(3)]
run('curve', [d[0] for d in cd], lambda di, Y: (lambda m: [m['curve_order'], m['blob_order']])(C.metrics(Y, *cd[di][1:])), 1)
# tiny cluster
td = [D.make(seed=s) for s in range(3)]
run('tiny', [d[0] for d in td], lambda di, Y: (lambda o: [o[1], o[0]])(D.metrics(Y, *td[di][1:])), 1)
# PBMC
Dp = np.load('det_prep.npz', allow_pickle=True); Xp, lab, names = Dp['X'], Dp['marker'], list(Dp['names']); lm = lab >= 0
RARE = [names.index(t) for t in ('Megakaryocyte', 'DC', 'FCGR3Amono', 'NK')]; cenH = np.array([Xp[lab == k].mean(0) for k in range(len(names))])
def pm(di, Y):
    Yl, ll = Y[lm], lab[lm]; nn = NearestNeighbors(n_neighbors=11).fit(Yl).kneighbors(Yl, return_distance=False)[:, 1:]
    pur = np.array([(ll[nn[i]] == ll[i]).mean() for i in range(len(ll))])
    return [float(pur[np.isin(ll, RARE)].mean()), float(spearmanr(pdist(cenH), pdist(np.array([Y[lab == k].mean(0) for k in range(len(names))])))[0])]
run('pbmc', [Xp], pm, 2)
