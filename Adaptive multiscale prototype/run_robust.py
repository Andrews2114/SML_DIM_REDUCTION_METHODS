"""Robustness of the ORACLE adaptive multiscale vs single perplexity on the tiny-cluster dataset.
score = min(order, tiny)  (both goals must hold).  A: seeds; B: assignment errors; C: dataset variants."""
import json, sys, os, numpy as np, adaptive as A, designed2 as D, sweep as S
SING = [5, 15, 30, 50, 75, 150]
def data(seed=0, n_tiny=8, off=3.0): return D.make(seed=seed, n_tiny=n_tiny, off=off)
def oracleT(tiny, n_tiny, tiny_T=None, blob_T=50.0):
    t = tiny_T if tiny_T is not None else max(5.0, 0.6*n_tiny)
    return np.where(tiny >= 0, t, blob_T)
def ev(X, aff, blob, tiny, K, seed):
    o, tp, bp = D.metrics(A.embed(X, aff, seed), blob, tiny, K); return dict(order=o, tiny=tp, blobp=bp, score=min(o, tp))
out = {}
which = sys.argv[1:] or ['A', 'B', 'C']
if 'A' in which:   # 20 seeds, default dataset
    X, blob, tiny, K = data(); P = {f'S{p}': S.make_aff(X, [p], [1.0]) for p in (30, 75)}
    P['oracle'] = A.adaptive_P(X, T_override=oracleT(tiny, 8)); P['fixed mix {5,150}'] = A.adaptive_P(X, fixed_weights=[.5, 0, 0, .5])
    out['A'] = {k: [ev(X, a, blob, tiny, K, s) for s in range(20)] for k, a in P.items()}
    for k, v in out['A'].items(): print('A', k, {m: (round(np.mean([r[m] for r in v]), 3), round(np.std([r[m] for r in v], ddof=1), 3)) for m in ('order', 'tiny', 'score')}, flush=True)
if 'B' in which:   # assignment errors on default dataset, 6 seeds
    X, blob, tiny, K = data(); tm = tiny >= 0; base = oracleT(tiny, 8); out['B'] = {}
    for kind, vals in (('tiny_recall', [1, .75, .5, .25, 0]), ('symmetric_flip', [0, .02, .05, .1, .25])):
        for v in vals:
            recs = []
            for s in range(6):
                rng = np.random.RandomState(100 + s); T = base.copy()
                if kind == 'tiny_recall': miss = tm & (rng.rand(len(T)) > v); T[miss] = 50.0
                else:
                    fl = rng.rand(len(T)) < v; T[fl] = np.where(tm[fl], 50.0, 5.0)
                recs.append(ev(X, A.adaptive_P(X, T_override=T), blob, tiny, K, s))
            out['B'][f'{kind}={v}'] = recs
            print('B', kind, v, {m: round(np.mean([r[m] for r in recs]), 3) for m in ('order', 'tiny', 'score')}, flush=True)
if 'C' in which:   # dataset variants, 4 seeds each
    out['C'] = {}
    for n_tiny in (5, 8, 15):
        for off in (2.5, 3.0, 4.0):
            key = f'n_tiny={n_tiny},off={off}'; res = {}
            for s in range(4):
                X, blob, tiny, K = data(seed=s, n_tiny=n_tiny, off=off)
                pol = {f'S{p}': S.make_aff(X, [p], [1.0]) for p in SING}
                pol['oracle'] = A.adaptive_P(X, T_override=oracleT(tiny, n_tiny)); pol['fixed mix'] = A.adaptive_P(X, fixed_weights=[.25]*4)
                for k, a in pol.items(): res.setdefault(k, []).append(ev(X, a, blob, tiny, K, s))
            out['C'][key] = res
            best = max((k for k in res if k.startswith('S')), key=lambda k: np.mean([r['score'] for r in res[k]]))
            f = lambda k: round(float(np.mean([r['score'] for r in res[k]])), 3)
            print('C', key, 'oracle', f('oracle'), '| best single', best, f(best), '| S30', f('S30'), '| fixed mix', f('fixed mix'), flush=True)
json.dump(out, open('robust_results.json', 'w'))
