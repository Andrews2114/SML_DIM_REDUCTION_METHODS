# POST-HOC (chosen after seeing results): bimodality of log-LID by BIC, 1 vs 2 Gaussian components. No threshold to pick: positive = 2 components preferred.
import json, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.mixture import GaussianMixture
import diag_panel as DP, vp
R = json.load(open('diag.json')); out = {}
for name, mk in DP.DS.items():
    X, _ = mk(); l = np.log(vp.lid_mle(X, 20))[:, None]
    b1 = GaussianMixture(1, random_state=0).fit(l).bic(l); g2 = GaussianMixture(2, n_init=5, random_state=0).fit(l); b2 = g2.bic(l)
    w = g2.weights_.min(); out[name] = dict(dBIC_per_point=float((b1 - b2) / len(l)), minor_weight=float(w))
    print(f'{name:28s} dBIC/n {out[name]["dBIC_per_point"]:+.3f}  minor component weight {w:.2f}', flush=True)
json.dump(out, open('posthoc_bic.json', 'w'))
