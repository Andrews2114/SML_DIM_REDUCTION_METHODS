"""One t-SNE run on one dataset, single perplexity or multiscale mixture, with its L/G scores.

Examples (from the repository root):
  python scripts/run_tsne.py tiny_n8_off3.0 --perplexity 30
  python scripts/run_tsne.py tiny_n8_off3.0 --mix 10 100 --weights 0.5 0.5 --seed 1 --plot
  python scripts/run_tsne.py paul15 --mix 5 15 50 150 --out results/paul15_mix.npz
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datasets.io import load
from mstsne import joint_affinities, mixture_affinities, embed, score


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="name of a file in data/ without extension, e.g. tiny_n8_off3.0")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--perplexity", type=float, default=30)
    g.add_argument("--mix", type=float, nargs="+", help="perplexities of the mixture")
    ap.add_argument("--weights", type=float, nargs="+", help="mixture weights (default equal)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-iter", type=int, default=750)
    ap.add_argument("--backend", choices=["opentsne", "numpy"], default="opentsne")
    ap.add_argument("--out", help="save the embedding (.npz with Y, L, G)")
    ap.add_argument("--plot", action="store_true", help="save a PNG of the map next to --out (or in results/)")
    a = ap.parse_args()

    X, meta = load(a.dataset)
    if a.mix:
        P = mixture_affinities(X, a.mix, a.weights, seed=a.seed, backend=a.backend)
        tag = "mix" + "-".join("%g" % p for p in a.mix) + ("_w" + "-".join("%g" % w for w in a.weights) if a.weights else "")
    else:
        P = joint_affinities(X, a.perplexity, seed=a.seed, backend=a.backend)
        tag = "perp%g" % a.perplexity
    Y = embed(P, seed=a.seed, n_iter=a.n_iter, backend=a.backend)
    L, G = score(a.dataset, Y, X, meta)
    print("%s %s seed=%d  L=%.3f  G=%.3f  min=%.3f" % (a.dataset, tag, a.seed, L, G, min(L, G)))

    out = a.out or os.path.join("results", "%s_%s_s%d.npz" % (a.dataset, tag, a.seed))
    if a.out or a.plot:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        np.savez(out, Y=Y, L=L, G=G)
    if a.plot:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        c = meta["pseudotime"] if "pseudotime" in meta else meta["label"]
        plt.figure(figsize=(5, 5))
        plt.scatter(Y[:, 0], Y[:, 1], c=c, s=4, cmap="viridis" if "pseudotime" in meta else "tab20")
        plt.title("%s  %s  L=%.2f G=%.2f" % (a.dataset, tag, L, G), fontsize=9); plt.axis("off")
        plt.savefig(out.replace(".npz", ".png"), dpi=150, bbox_inches="tight")
        print("saved", out.replace(".npz", ".png"))


if __name__ == "__main__":
    main()
