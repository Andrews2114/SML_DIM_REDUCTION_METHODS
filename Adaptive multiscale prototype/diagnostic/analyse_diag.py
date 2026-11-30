import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
R = json.load(open('diag.json')); SING = ['S10', 'S30', 'S100', 'S200']; rows = []
for nm, v in R.items():
    M = {p: np.mean(np.array(x), 0) for p, x in v['res'].items()}; S = np.array([M[s] for s in SING])
    lo = S.min(0); rng = np.maximum(S.max(0) - lo, 0.02)
    sc = {p: float(np.min((m - lo) / rng)) for p, m in M.items()}; gain = sc['2a'] - max(sc[s] for s in SING)
    best = max(SING, key=lambda s: sc[s])
    rows.append(dict(name=nm, D=v['diag']['D'], ratio=v['diag']['ratio'], frac_low=v['diag']['frac_low'], gain=gain, best=best, L2a=M['2a'][0], G2a=M['2a'][1], Lb=M[best][0], Gb=M[best][1]))
rows.sort(key=lambda r: -r['D'])
D = np.array([r['D'] for r in rows]); g = np.array([r['gain'] for r in rows])
rho = spearmanr(D, g)[0]; rng = np.random.RandomState(0)
perm = np.array([spearmanr(D, rng.permutation(g))[0] for _ in range(20000)]); p = float((perm >= rho).mean())
pred = D > 2; actual = g > 0; acc = float((pred == actual).mean())
L = ['# Label-free diagnostic for adaptive per-point perplexity (pre-registration: PREREGISTERED_diagnostic.md)\n',
     '| dataset | Ashman D | LID ratio | frac low | gain of 2a | 2a (L / G) | best single (L / G) | D>2 predicts | 2a helped |', '|---|---|---|---|---|---|---|---|---|']
for r in rows:
    L.append(f"| {r['name']} | {r['D']:.2f} | {r['ratio']:.2f} | {r['frac_low']:.2f} | {r['gain']:+.2f} | {r['L2a']:.3f} / {r['G2a']:.3f} | {r['best']}: {r['Lb']:.3f} / {r['Gb']:.3f} | {'yes' if r['D'] > 2 else 'no'} | {'yes' if r['gain'] > 0 else 'no'} |")
L += [f'\nSpearman(D, gain) = {rho:.2f}, one-sided permutation p = {p:.4f} (20,000 permutations, n = {len(rows)}).',
      f'Rule D > 2: accuracy {acc:.2f} ({int((pred == actual).sum())}/{len(rows)}). Misclassified: ' + (', '.join(r['name'] for r, a, b in zip(rows, pred, actual) if a != b) or 'none') + '.']
print('\n'.join(L))
REAL = {'digits (all)', 'digits rare 4', 'digits rare 8', 'PBMC 3k', 'Paul15'}
fig, ax = plt.subplots(figsize=(8.5, 5.4), facecolor='#fcfcfb'); ax.set_facecolor('#fcfcfb')
for r in rows:
    real = r['name'] in REAL; gc = np.clip(r['gain'], -1.2, 1.2)
    ax.scatter(r['D'], gc, s=60, c='#eb6834' if real else '#2a78d6', marker='s' if real else 'o', edgecolors='#fcfcfb', linewidths=1, zorder=3)
    OFF = {'tiny clusters n8 off3.0': (6, 8), 'digits rare 8': (6, -12), 'digits rare 4': (-8, 8), '10 equal blobs (null)': (6, 9), 'tiny clusters n5 off2.5': (6, -11), 'digits (all)': (6, -4)}
    SHORT = {'10 equal blobs (null)': 'equal blobs (null)'}
    ax.annotate(SHORT.get(r['name'], r['name']), (r['D'], gc), textcoords='offset points', xytext=OFF.get(r['name'], (6, 3)), fontsize=7.5, color='#52514e', ha='right' if r['name'] == 'digits rare 4' else 'left')
ax.axvspan(1.9, 2.8, color='#d8d7d2', alpha=.5, lw=0); ax.text(2.33, -1.12, 'what splitting a\nsingle peak gives', ha='center', fontsize=7.5, color='#52514e'); ax.axhline(0, color='#8f8e88', lw=1)
ax.set_xscale('log'); ax.set_xlim(1.9, 18); ax.set_ylim(-1.25, 0.75); ax.set_xticks([2, 3, 4, 6, 10, 15]); ax.set_xticklabels(['2', '3', '4', '6', '10', '15']); ax.minorticks_off(); ax.set_xlabel("Ashman's D of the two local-dimension groups (label-free, log scale)"); ax.set_ylabel('gain of adaptive scale over best single perplexity (clipped)')
ax.scatter([], [], c='#2a78d6', marker='o', label='synthetic'); ax.scatter([], [], c='#eb6834', marker='s', label='real'); ax.legend(frameon=False, fontsize=8, loc='lower right')
ax.set_title(f'Does the data itself predict when adaptive scale helps?  Spearman {rho:.2f}, p = {p:.3f}', fontsize=11); ax.grid(alpha=.2)
plt.tight_layout(); plt.savefig('diagnostic.png', dpi=150, facecolor='#fcfcfb')
