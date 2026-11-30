import json, numpy as np
SING = ['S10', 'S30', 'S100', 'S200']
def scores(r):
    M = {nm: np.mean(np.array(v), 0) for nm, v in r.items()}; S = np.array([M[s] for s in SING]); lo, hi = S.min(0), S.max(0)
    sc = {nm: float(np.min((m - lo) / (hi - lo))) for nm, m in M.items()}
    return sc, max(sc[s] for s in SING), M
if __name__ == '__main__':
    R = json.load(open('tune.json')); gains = {}
    for ds, r in R.items():
        sc, best, M = scores(r)
        for nm in r:
            if nm not in SING: gains.setdefault(nm, {})[ds] = sc[nm] - best
        print(ds, 'best single', max(SING, key=lambda s: sc[s]), round(best, 3))
    rows = sorted(((np.mean(list(g.values())), nm, g) for nm, g in gains.items() if len(g) == len(R)), reverse=True)
    for m, nm, g in rows: print(f'{nm:12s} mean gain {m:+.3f}', {k: round(v, 3) for k, v in g.items()})
    json.dump(dict(selected=rows[0][1], table=[(nm, m, g) for m, nm, g in rows]), open('tune_selected.json', 'w'))
    print('SELECTED', rows[0][1])
