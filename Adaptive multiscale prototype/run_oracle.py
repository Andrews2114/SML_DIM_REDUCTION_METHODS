import json, numpy as np, adaptive as A, designed2 as D, sweep as S
X, blob, tiny, K = D.make(); tm = tiny >= 0; SEEDS = 8
res = {}
def run(label, aff):
    recs = [D.metrics(A.embed(X, aff, s), blob, tiny, K) for s in range(SEEDS)]
    f = lambda i: (float(np.mean([r[i] for r in recs])), float(np.std([r[i] for r in recs], ddof=1)/np.sqrt(SEEDS)))
    res[label] = dict(order=f(0), tiny=f(1), blobp=f(2)); print(label, {k: tuple(np.round(v, 3)) for k, v in res[label].items()}, flush=True)
for pp in (5, 15, 30, 50, 75, 150): run(f'S{pp}', S.make_aff(X, [pp], [1.0]))
run('fixed mix {5,150} 50/50', A.adaptive_P(X, fixed_weights=[.5, 0, 0, .5]))
run('fixed mix {5,15,50,150} uniform', A.adaptive_P(X, fixed_weights=[.25]*4))
for tb in (50, 150):
    T = np.where(tm, 5.0, float(tb)); run(f'oracle: tiny->5, blob->{tb}', A.adaptive_P(X, T_override=T))
run('oracle (wrong way): tiny->150, blob->5', A.adaptive_P(X, T_override=np.where(tm, 150.0, 5.0)))
json.dump(res, open('oracle_results.json', 'w'), indent=1)
