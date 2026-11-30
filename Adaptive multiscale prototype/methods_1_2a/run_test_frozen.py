import json, numpy as np, warnings; warnings.filterwarnings('ignore')
import vp, sweep as S, adaptive as A
from score_tune import scores
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
from sklearn.neighbors import NearestNeighbors
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
sel = json.load(open('tune_selected.json'))['selected']; k = int(sel.split('_')[0][1:]); lo, hi = map(int, sel.split('_')[1].split('-'))
print('frozen config', sel, k, lo, hi, flush=True); out = {}
# Paul15: reuse single-perplexity results from run_paul.py (same seeds), add tuned config
P = json.load(open('paul_results.json')); D0 = np.load('paul_prep.npz', allow_pickle=True); X, lab, dpt = D0['X'], D0['lab'], D0['dpt']
import run_paul as RP
T, _ = vp.lid_T(X, k=k, lo=lo, hi=hi); aff = vp.var_perp(X, T)
P['tuned'] = [RP.metrics(A.embed(X, aff, s)) for s in range(5)]
r = {nm: [[x['traj_order'], x['cpd']] for x in v] for nm, v in P.items() if nm in ('S10', 'S30', 'S100', 'S200', 'M2a LID', 'tuned')}
sc, best, M = scores(r); out['paul'] = dict(means={nm: M[nm].tolist() for nm in r}, scores=sc, best_single=best, lowT=float((T == lo).mean()))
print('paul', {nm: [round(x, 3) for x in M[nm]] for nm in r}, 'gain tuned', round(sc['tuned'] - best, 3), 'gain default', round(sc['M2a LID'] - best, 3), flush=True)
# digits: reuse singles from the earlier digits run, add tuned config, same cells & seeds
DR = json.load(open('/home/claude/det/digits_results.json'))
d = load_digits(); Xall = PCA(30, random_state=0).fit_transform(StandardScaler().fit_transform(d.data)); yall = d.target
rr = {nm: [] for nm in ('S10', 'S30', 'S100', 'S200', 'tuned')}
for r_ in (4, 8, 9):
    for sub in range(2):
        rng = np.random.RandomState(1000*r_ + sub); kept = rng.choice(np.where(yall == r_)[0], 8, replace=False)
        idx = np.sort(np.concatenate([np.where(yall != r_)[0], kept])); Xd = Xall[idx]; y = yall[idx]; isr = np.isin(idx, kept); ri = np.where(isr)[0]
        cls = [c for c in range(10) if c != r_]; cenH = np.array([Xd[y == c].mean(0) for c in cls]); T, _ = vp.lid_T(Xd, k=k, lo=lo, hi=hi); aff = vp.var_perp(Xd, T)
        for s in range(3):
            Y = A.embed(Xd, aff, s); nn = NearestNeighbors(n_neighbors=8).fit(Y).kneighbors(Y[ri], return_distance=False)[:, 1:]
            rr['tuned'].append([float(isr[nn].mean()), float(spearmanr(pdist(cenH), pdist(np.array([Y[y == c].mean(0) for c in cls])))[0])])
        for nm in ('S10', 'S30', 'S100', 'S200'): rr[nm] += [[x['rare'], x['glob']] for x in DR[f'r{r_}_s{sub}'][nm]]
sc, best, M = scores(rr); out['digits'] = dict(means={nm: M[nm].tolist() for nm in rr}, scores=sc, best_single=best)
print('digits', {nm: [round(x, 3) for x in M[nm]] for nm in rr}, 'gain tuned', round(sc['tuned'] - best, 3), flush=True)
json.dump(out, open('test_frozen.json', 'w'))
