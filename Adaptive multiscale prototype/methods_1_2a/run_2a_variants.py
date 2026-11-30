# Robustness of the tiny-cluster success: same 9 dataset variants and seeds as the earlier oracle robustness test (run_robust.py, part C).
import json, numpy as np, vp, adaptive as A, designed2 as D
R0 = json.load(open('/home/claude/exp/robust_results.json'))['C']; out = {}
m = lambda L, k: float(np.mean([r[k] for r in L]))
for n_tiny in (5, 8, 15):
    for off in (2.5, 3.0, 4.0):
        key = f'n_tiny={n_tiny},off={off}'; recs = []
        for s in range(4):
            X, blob, tiny, K = D.make(seed=s, n_tiny=n_tiny, off=off); T, _ = vp.lid_T(X)
            o, tp, bp = D.metrics(A.embed(X, vp.var_perp(X, T), s), blob, tiny, K); recs.append(dict(order=o, tiny=tp, score=min(o, tp)))
        res = R0[key]; best = max((k for k in res if k.startswith('S')), key=lambda k: m(res[k], 'score'))
        out[key] = dict(m2a=m(recs, 'score'), best_single=best, best_single_score=m(res[best], 'score'), oracle=m(res['oracle'], 'score'))
        print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[key].items()}, flush=True)
json.dump(out, open('2a_variants.json', 'w'))
g = [v['m2a'] - v['best_single_score'] for v in out.values()]; print('2a minus best single: mean %+.3f min %+.3f max %+.3f; wins %d/9' % (np.mean(g), min(g), max(g), sum(x > 0 for x in g)))
