import sys, json, numpy as np
sys.path.insert(0, '/home/claude/gct'); sys.path.insert(0, '/home/claude/exp')
import hier_gauss_v2 as H, adaptive as A, sweep as S
SC = [30, 100, 200]; res = {}
for s in range(3):
    X, fine, coarse = H.make_data(6.0, s)
    sub = np.array(H.SIZES)[coarse]                      # true sub-cluster size of each point's super-cluster
    pol = {'S150': S.make_aff(X, [150], [1.0]), 'S200': S.make_aff(X, [200], [1.0]),
           'fixed mix {30,200}': A.adaptive_P(X, scales=SC, fixed_weights=[.5, 0, .5]),
           'oracle T=min(size,200)': A.adaptive_P(X, scales=SC, T_override=np.minimum(sub, 200.0)),
           'oracle T=size/3': A.adaptive_P(X, scales=SC, T_override=np.clip(sub/3.0, 30, 200))}
    for k, a in pol.items():
        m = H.metrics(X, A.embed(X, a, s), fine, coarse); res.setdefault(k, []).append(m)
    print('seed', s, 'done', flush=True)
for k, v in res.items(): print(k, {m: round(float(np.mean([r[m] for r in v])), 3) for m in ('fine_acc', 'sep', 'fine_acc_super1', 'fine_acc_super3')})
json.dump(res, open('v2_oracle.json', 'w'))
