"""Shared matplotlib style for the slide figures (serif text, colours of the slide deck)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREY = "#2F4B9A", "#D2722E", "#8A8A8A"
INK, MUTED = "#111111", "#222222"     # all text dark
SLIDE_BG = "#F3F2EE"           # background of the slides; figures are saved transparent

NAMES = {
    "tiny_n8_off3.0": "Tiny clusters\n(8 pts)",
    "tiny_n5_off2.5": "Tiny clusters\n(5 pts)",
    "coil_digits": "COIL-20\n+ digits",
    "paul15": "Paul15",
    "bonemarrow_sub3000_seed0": "Bone marrow",
}


def setup():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 11,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": "#BBBBBB", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#DDDDDD", "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "savefig.transparent": True, "savefig.bbox": "tight", "savefig.dpi": 250,
    })


def save(fig, path_no_ext, tight=True):
    for ext in ("pdf", "png"):
        fig.savefig(path_no_ext + "." + ext, **({} if tight else {"bbox_inches": fig.bbox_inches}))
    print("saved", path_no_ext + ".{pdf,png}")
