import json, numpy as np, curve_blobs as C, vp, sweep as S, adaptive as A
res = {}
for noise in (0.05, 0.15, 0.3, 0.5):
    for s in range(3):
        X, ic, b, t, K = C.make(s, noise=noise); Tl, l = vp.lid_T(X)
        info = dict(lid_curve=float(np.median(l[ic])), lid_blob=float(np.median(l[~ic])), curve_lowT=float((Tl[ic] == 10).mean()), blob_lowT=float((Tl[~ic] == 10).mean()))
        pol = {'S10': S.make_aff(X, [10], [1.]), 'S100': S.make_aff(X, [100], [1.]), 'GT': vp.var_perp(X, np.where(ic, 10, 100)), 'LID': vp.var_perp(X, Tl)}
        for nm, aff in pol.items(): res.setdefault(str(noise), {}).setdefault(nm, []).append(C.metrics(A.embed(X, aff, s), ic, b, t, K))
        res[str(noise)].setdefault('_info', []).append(info)
    R = res[str(noise)]; print('noise', noise, R['_info'][0], {k: [round(np.mean([r[m] for r in v]), 2) for m in ('curve_order', 'blob_order')] for k, v in R.items() if k != '_info'}, flush=True)
    json.dump(res, open('noise_results.json', 'w'))
