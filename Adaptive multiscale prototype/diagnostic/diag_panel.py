import json, sys, os, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/gct')
import vp, sweep as S, adaptive as A, designed2 as D2, curve_blobs as CB
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
from sklearn.neighbors import NearestNeighbors
from sklearn.datasets import load_digits, make_swiss_roll
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def purity(Y, lab, k=10):
    nn = NearestNeighbors(n_neighbors=k+1).fit(Y).kneighbors(Y, return_distance=False)[:, 1:]; return float((lab[nn] == lab[:, None]).mean())
def cpd(X, Y, lab):
    c = np.unique(lab); return float(spearmanr(pdist(np.array([X[lab == k].mean(0) for k in c])), pdist(np.array([Y[lab == k].mean(0) for k in c])))[0])
def pair_order(Y, idx, geo, n=4000, seed=0):
    rng = np.random.RandomState(seed); i, j = idx[rng.randint(0, len(idx), n)], idx[rng.randint(0, len(idx), n)]
    return float(spearmanr(geo(i, j), np.linalg.norm(Y[i]-Y[j], axis=1))[0])

DS = {}
for nz in (0.05, 0.15, 0.3, 0.5):
    def f(nz=nz):
        X, ic, b, t, K = CB.make(0, noise=nz); return X, lambda Y: (lambda m: (m['curve_order'], m['blob_order']))(CB.metrics(Y, ic, b, t, K))
    DS[f'curve+blobs noise {nz}'] = f
for nt, off in ((5, 2.5), (8, 3.0), (15, 4.0)):
    def f(nt=nt, off=off):
        X, blob, tiny, K = D2.make(seed=0, n_tiny=nt, off=off); return X, lambda Y: (lambda o: (o[1], o[0]))(D2.metrics(Y, blob, tiny, K))
    DS[f'tiny clusters n{nt} off{off}'] = f
def f_hier():
    src = open('/home/claude/gct/hier_gauss.py').read().replace("os.environ.get('EXP', '../experiments')", "'/home/claude/exp'")
    ns = {}; exec(compile(src, 'hg', 'exec'), ns); X, fine, coarse = ns['make_data'](6.0, 0)
    return X, lambda Y: (lambda m: (m['fine_acc'], m['sep']))(ns['metrics'](X, Y, fine, coarse))
DS['hierarchical Gaussian'] = f_hier
def f_blobs():
    rng = np.random.RandomState(0); C = rng.randn(10, 30) * 4; lab = np.repeat(np.arange(10), 100); X = C[lab] + rng.randn(1000, 30)
    return X, lambda Y: (purity(Y, lab), cpd(X, Y, lab))
DS['10 equal blobs (null)'] = f_blobs
def f_roll():
    rng = np.random.RandomState(0); R, t = make_swiss_roll(800, noise=0.0, random_state=0); h = R[:, 1]
    Q = np.linalg.qr(rng.randn(30, 3))[0]; Xr = R @ Q.T + 0.05 * rng.randn(800, 30)
    arc = 0.5 * (t * np.sqrt(1 + t**2) + np.arcsinh(t))          # arc length of the spiral r = t
    u = rng.randn(30); u /= np.linalg.norm(u); off = rng.randn(30); off = 80 * off / np.linalg.norm(off)
    B = np.vstack([off + k * 7 * u + rng.randn(100, 30) for k in range(4)]); X = np.vstack([Xr, B])
    ri = np.arange(800); blab = np.repeat(np.arange(4), 100); bi = np.arange(800, 1200)
    geo = lambda i, j: np.sqrt((arc[i]-arc[j])**2 + (h[i]-h[j])**2)
    def m(Y):
        cen = np.array([Y[bi][blab == k].mean(0) for k in range(4)])
        return pair_order(Y, ri, geo), float(spearmanr(pdist(cen), pdist(np.arange(4)[:, None]))[0])
    return X, m
DS['swiss roll + blobs'] = f_roll
dg = load_digits(); Xdg = PCA(30, random_state=0).fit_transform(StandardScaler().fit_transform(dg.data)); ydg = dg.target
DS['digits (all)'] = lambda: (Xdg, lambda Y: (purity(Y, ydg), cpd(Xdg, Y, ydg)))
for r in (4, 8):
    def f(r=r):
        rng = np.random.RandomState(1000*r); kept = rng.choice(np.where(ydg == r)[0], 8, replace=False)
        idx = np.sort(np.concatenate([np.where(ydg != r)[0], kept])); X = Xdg[idx]; y = ydg[idx]; isr = np.isin(idx, kept); ri = np.where(isr)[0]; nr = ~isr
        def m(Y):
            nn = NearestNeighbors(n_neighbors=8).fit(Y).kneighbors(Y[ri], return_distance=False)[:, 1:]
            cls = [c for c in range(10) if c != r]
            return float(isr[nn].mean()), float(spearmanr(pdist(np.array([X[y == c].mean(0) for c in cls])), pdist(np.array([Y[y == c].mean(0) for c in cls])))[0])
        return X, m
    DS[f'digits rare {r}'] = f
def f_pbmc():
    Dp = np.load('det_prep.npz', allow_pickle=True); X, lab, names = Dp['X'], Dp['marker'], list(Dp['names']); lm = lab >= 0
    RARE = [names.index(t) for t in ('Megakaryocyte', 'DC', 'FCGR3Amono', 'NK')]
    def m(Y):
        Yl, ll = Y[lm], lab[lm]; nn = NearestNeighbors(n_neighbors=11).fit(Yl).kneighbors(Yl, return_distance=False)[:, 1:]
        pur = np.array([(ll[nn[i]] == ll[i]).mean() for i in range(len(ll))]); return float(pur[np.isin(ll, RARE)].mean()), cpd(X[lm], Y[lm], ll)
    return X, m
DS['PBMC 3k'] = f_pbmc
def f_paul():
    import run_paul as RP
    return RP.X, lambda Y: (lambda m: (m['traj_order'], m['cpd']))(RP.metrics(Y))
DS['Paul15'] = f_paul

def ashman(X):
    l = np.log(vp.lid_mle(X, 20)); c = np.array([l.min(), l.max()])
    for _ in range(50):
        g = np.abs(l[:, None] - c[None, :]).argmin(1); c = np.array([l[g == j].mean() if (g == j).any() else c[j] for j in (0, 1)])
    a, b = l[g == 0], l[g == 1]; L = np.exp(l)
    return dict(D=float(np.sqrt(2) * abs(a.mean() - b.mean()) / np.sqrt(a.var() + b.var())), ratio=float(np.median(L[g == 1]) / np.median(L[g == 0])), frac_low=float((g == 0).mean()))

out = json.load(open('diag.json')) if os.path.exists('diag.json') else {}
for name, mk in DS.items():
    if name in out: continue
    X, metric = mk(); diag = ashman(X); T, _ = vp.lid_T(X)
    pols = {f'S{p}': S.make_aff(X, [p], [1.], seed=0) for p in (10, 30, 100, 200)}; pols['2a'] = vp.var_perp(X, T)
    res = {nm: [list(metric(A.embed(X, aff, s))) for s in range(3)] for nm, aff in pols.items()}
    out[name] = dict(n=len(X), diag=diag, res=res); json.dump(out, open('diag.json', 'w'))
    print(name, len(X), {k: round(v, 2) for k, v in diag.items()}, flush=True)
