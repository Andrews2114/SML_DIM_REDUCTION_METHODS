import json, numpy as np, curve_blobs as C, vp, sweep as S, adaptive as A
res = {}
for s in range(5):
    X, ic, b, t, K = C.make(s); Tl, _ = vp.lid_T(X)
    pol = {f'S{p}': S.make_aff(X, [p], [1.0], seed=0) for p in (5, 10, 30, 100, 200)}
    pol['GT (curve 10, blobs 100)'] = vp.var_perp(X, np.where(ic, 10, 100)); pol['M2a LID'] = vp.var_perp(X, Tl); pol['M1 density'] = vp.var_perp(X, vp.density_T(X))
    for nm, aff in pol.items(): res.setdefault(nm, []).append(C.metrics(A.embed(X, aff, s), ic, b, t, K))
    print('seed', s, flush=True); json.dump(res, open('A_results.json', 'w'))
for nm, v in res.items(): print(nm, {k: round(float(np.mean([r[k] for r in v])), 3) for k in v[0]})
