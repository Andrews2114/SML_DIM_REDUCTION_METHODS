import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = json.load(open('robust_results.json')); m = lambda L, k: float(np.mean([r[k] for r in L])); sd = lambda L, k: float(np.std([r[k] for r in L], ddof=1))
L = ['# Robustness of the oracle adaptive multiscale (tiny-cluster dataset)\n', 'score = min(global order, tiny-cluster purity): both goals must hold.\n', '## A. Seed spread (20 seeds, default dataset)\n', '| policy | order | tiny | score (mean, sd) |', '|---|---|---|---|']
for k, v in R['A'].items(): L.append(f'| {k} | {m(v,"order"):.3f} | {m(v,"tiny"):.3f} | {m(v,"score"):.3f} (sd {sd(v,"score"):.3f}) |')
L += ['\n## B. Wrong scale assignments (6 seeds)\n', '| assignment error | order | tiny | score |', '|---|---|---|---|']
for k, v in R['B'].items(): L.append(f'| {k} | {m(v,"order"):.3f} | {m(v,"tiny"):.3f} | {m(v,"score"):.3f} |')
L += ['\n## C. Dataset variants (4 seeds each); score of oracle vs best single perplexity (chosen per variant, i.e. tuned) vs default S30 vs fixed uniform mix\n', '| variant | oracle | best single (tuned) | S30 | fixed mix |', '|---|---|---|---|---|']
gains = []
for key, res in R['C'].items():
    best = max((k for k in res if k.startswith('S')), key=lambda k: m(res[k], 'score'))
    L.append(f'| {key} | {m(res["oracle"],"score"):.3f} | {m(res[best],"score"):.3f} ({best}) | {m(res["S30"],"score"):.3f} | {m(res["fixed mix"],"score"):.3f} |')
    gains.append(m(res['oracle'], 'score') - m(res[best], 'score'))
L.append(f'\nOracle minus tuned-best-single score across 9 variants: mean {np.mean(gains):+.3f}, min {min(gains):+.3f}, max {max(gains):+.3f}.')
open('results_robust.md', 'w').write('\n'.join(L)); print('\n'.join(L))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), facecolor='#fcfcfb')
rec = [1, .75, .5, .25, 0]; ax[0].plot(rec, [m(R['B'][f'tiny_recall={v}'], 'tiny') for v in rec], '-o', color='#eb6834', label='oracle with tiny-cluster recall')
ax[0].axhline(m(R['A']['S75'], 'tiny'), color='#2a78d6', ls='--', label='perplexity 75 (same order 0.97)'); ax[0].axhline(m(R['A']['S30'], 'tiny'), color='#6250d6', ls=':', label='perplexity 30 (order only 0.58)')
ax[0].set_xlabel('fraction of tiny-cluster points given the small scale'); ax[0].set_ylabel('tiny-cluster purity'); ax[0].invert_xaxis(); ax[0].legend(fontsize=7); ax[0].grid(alpha=.2)
keys = list(R['C']); x = np.arange(len(keys)); bests = [max((k for k in R['C'][q] if k.startswith('S')), key=lambda k: m(R['C'][q][k], 'score')) for q in keys]
ax[1].bar(x-.2, [m(R['C'][q]['oracle'], 'score') for q in keys], .4, color='#eb6834', label='oracle'); ax[1].bar(x+.2, [m(R['C'][q][b], 'score') for q, b in zip(keys, bests)], .4, color='#2a78d6', label='best single perplexity (tuned per variant)')
ax[1].set_xticks(x); ax[1].set_xticklabels([k.replace('n_tiny=', 'n').replace(',off=', '/') for k in keys], rotation=45, fontsize=7); ax[1].set_ylabel('score = min(order, tiny)'); ax[1].set_ylim(0, 1.25); ax[1].legend(fontsize=7); ax[1].grid(alpha=.2, axis='y')
plt.tight_layout(); plt.savefig('robust.png', dpi=150, facecolor='#fcfcfb')
