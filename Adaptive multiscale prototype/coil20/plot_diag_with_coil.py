import json, numpy as np, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
SING = ['S10', 'S30', 'S100', 'S200']
def scores(r):   # pre-registered scoring: rescale to singles' range, range floored at 0.02
    M = {p: np.mean(np.array(x), 0) for p, x in r.items()}; S = np.array([M[s] for s in SING]); lo = S.min(0); rg = np.maximum(S.max(0) - lo, 0.02)
    sc = {p: float(np.min((m - lo) / rg)) for p, m in M.items()}; return sc, max(sc[s] for s in SING), M
R = json.load(open('diag.json')); C = json.load(open('/home/claude/coil/coil_results.json'))
REAL = {'digits (all)', 'digits rare 4', 'digits rare 8', 'PBMC 3k', 'Paul15'}
pts = []
for nm, v in R.items():
    sc, best, _ = scores({p: x for p, x in v['res'].items()}); pts.append((nm, v['diag']['D'], sc['2a'] - best, 'real' if nm in REAL else 'synthetic'))
for nm, D in (('A: COIL-20 alone', 2.48), ('B: COIL loops + digits', 3.37)):
    sc, best, _ = scores({p: [x[:2] for x in v] for p, v in C[nm].items()}); pts.append(('COIL-20 alone' if nm.startswith('A') else 'COIL loops + digits', D, sc['2a'] - best, 'new'))
fig, ax = plt.subplots(figsize=(8.8, 5.5), facecolor='#fcfcfb'); ax.set_facecolor('#fcfcfb')
ax.axvspan(1.9, 2.8, color='#d8d7d2', alpha=.5, lw=0); ax.text(2.33, -1.12, 'what splitting a\nsingle peak gives', ha='center', fontsize=7.5, color='#52514e')
ST = {'synthetic': ('#2a78d6', 'o', 60), 'real': ('#eb6834', 's', 60), 'new': ('#0b0b0b', '*', 220)}
OFF = {'tiny clusters n8 off3.0': (6, 8), 'digits rare 8': (6, -12), 'digits rare 4': (-8, -14), '10 equal blobs (null)': (6, 9), 'tiny clusters n5 off2.5': (6, -11), 'digits (all)': (6, -4), 'COIL-20 alone': (-8, 9), 'COIL loops + digits': (8, -4)}
for nm, D, g, kind in pts:
    c, m, s = ST[kind]; gc = np.clip(g, -1.2, 1.2)
    ax.scatter(D, gc, s=s, c=c, marker=m, edgecolors='#fcfcfb', linewidths=1, zorder=4 if kind == 'new' else 3)
    ax.annotate({'10 equal blobs (null)': 'equal blobs (null)'}.get(nm, nm), (D, gc), textcoords='offset points', xytext=OFF.get(nm, (6, 3)), fontsize=8 if kind == 'new' else 7.5,
                color='#0b0b0b' if kind == 'new' else '#52514e', weight='bold' if kind == 'new' else 'normal', ha='right' if nm in ('digits rare 4', 'COIL-20 alone') else 'left')
ax.axhline(0, color='#8f8e88', lw=1); ax.set_xscale('log'); ax.set_xlim(1.9, 18); ax.set_ylim(-1.25, 0.8)
ax.set_xticks([2, 3, 4, 6, 10, 15]); ax.set_xticklabels(['2', '3', '4', '6', '10', '15']); ax.minorticks_off()
ax.set_xlabel("Ashman's D of the two local-dimension groups (label-free, log scale)"); ax.set_ylabel('gain of adaptive scale over best single perplexity (clipped)')
for k, lab in (('synthetic', 'synthetic'), ('real', 'real'), ('new', 'COIL-20, tested after the diagnostic')):
    c, m, s = ST[k]; ax.scatter([], [], c=c, marker=m, s=s if k != 'new' else 120, label=lab)
ax.legend(frameon=False, fontsize=8, loc='lower right'); ax.grid(alpha=.2)
ax.set_title('Label-free diagnostic vs actual gain of adaptive scale (17 datasets)', fontsize=11)
plt.tight_layout(); plt.savefig('diagnostic_with_coil.png', dpi=150, facecolor='#fcfcfb')
