import json, sys, numpy as np, warnings; warnings.filterwarnings('ignore')
import vp, sweep as S, adaptive as A, designed2 as D
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.manifold import trustworthiness
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
out = {}; save = lambda: json.dump(out, open('2a_failed.json', 'w'))
which = sys.argv[1:] or ['tiny', 'digits', 'pbmc', 'dc']
if 'tiny' in which:
    X, blob, tiny, K = D.make(); T, l = vp.lid_T(X); tm = tiny >= 0
    out['tiny_info'] = dict(lid_tiny=float(np.median(l[tm])), lid_blob=float(np.median(l[~tm])), lowT_tiny=float((T[tm] == 10).mean()), lowT_blob=float((T[~tm] == 10).mean()))
    recs = [dict(zip(('order', 'tiny', 'blobp'), D.metrics(A.embed(X, vp.var_perp(X, T), s), blob, tiny, K))) for s in range(5)]
    out['tiny'] = recs; save(); print('tiny', out['tiny_info'], {m: round(np.mean([r[m] for r in recs]), 3) for m in ('order', 'tiny')}, flush=True)
if 'digits' in which:
    d = load_digits(); Xall = PCA(30, random_state=0).fit_transform(StandardScaler().fit_transform(d.data)); yall = d.target
    for r in (4, 8, 9):
        for sub in range(2):
            rng = np.random.RandomState(1000*r + sub); kept = rng.choice(np.where(yall == r)[0], 8, replace=False)
            idx = np.sort(np.concatenate([np.where(yall != r)[0], kept])); X = Xall[idx]; y = yall[idx]; isr = np.isin(idx, kept); ri = np.where(isr)[0]
            cls = [c for c in range(10) if c != r]; cenH = np.array([X[y == c].mean(0) for c in cls]); T, l = vp.lid_T(X); aff = vp.var_perp(X, T); recs = []
            for s in range(3):
                Y = A.embed(X, aff, s); nn = NearestNeighbors(n_neighbors=8).fit(Y).kneighbors(Y[ri], return_distance=False)[:, 1:]
                recs.append(dict(rare=float(isr[nn].mean()), glob=float(spearmanr(pdist(cenH), pdist(np.array([Y[y == c].mean(0) for c in cls])))[0])))
            out.setdefault('digits', {})[f'r{r}_s{sub}'] = dict(recs=recs, lowT_rare=float((T[isr] == 10).mean()), lowT_all=float((T == 10).mean()))
            save(); print('digits', r, sub, round(np.mean([x['rare'] for x in recs]), 2), round(np.mean([x['glob'] for x in recs]), 2), 'lowT rare/all', (T[isr] == 10).mean(), round((T == 10).mean(), 2), flush=True)
if 'pbmc' in which:
    Dp = np.load('det_prep.npz', allow_pickle=True); X, lab, names = Dp['X'], Dp['marker'], list(Dp['names']); lm = lab >= 0
    RARE = [names.index(t) for t in ('Megakaryocyte', 'DC', 'FCGR3Amono', 'NK')]; cenH = np.array([X[lab == k].mean(0) for k in range(len(names))])
    T, l = vp.lid_T(X); aff = vp.var_perp(X, T); rows = []
    for s in range(5):
        Y = A.embed(X, aff, s); Yl, ll = Y[lm], lab[lm]; nn = NearestNeighbors(n_neighbors=11).fit(Yl).kneighbors(Yl, return_distance=False)[:, 1:]
        pur = np.array([(ll[nn[i]] == ll[i]).mean() for i in range(len(ll))])
        rows.append(dict(rare4=float(pur[np.isin(ll, RARE)].mean()), cpd=float(spearmanr(pdist(cenH), pdist(np.array([Y[lab == k].mean(0) for k in range(len(names))])))[0]), trust=float(trustworthiness(X, Y, n_neighbors=15))))
    out['pbmc'] = dict(rows=rows, lowT_frac=float((T == 10).mean()), lowT_by_type={names[k]: float((T[lab == k] == 10).mean()) for k in range(len(names))}); save()
    print('pbmc', {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}, out['pbmc']['lowT_by_type'], flush=True)
