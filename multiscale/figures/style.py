"""Shared figure style for the multiscale figures."""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

# colours ---------------------------------------------------------------------
PARENT_A = ["#1f4e9c", "#3a7bd5", "#8cb6ef"]   # one shade per subcluster
PARENT_B = ["#a8471c", "#e0782f", "#f3b27a"]
SUB_COLORS = PARENT_A + PARENT_B               # indexed by subcluster 0..5
PARENT_DARK = [PARENT_A[0], PARENT_B[0]]       # fill of tiny-cluster markers
TINY_EDGE = "#111111"
TEXT = "#2a2a2a"
MUTED = "#5b6579"
GRID = "#e3e3e3"

_LM_PATH = "/usr/share/texmf/fonts/opentype/public/lm/lmroman10-regular.otf"
# searched in this order; ~/.fonts holds a user copy on machines without TeX fonts
_LM_CANDIDATES = [_LM_PATH,
                  os.path.expanduser("~/.fonts/lmroman10-regular.otf"),
                  os.path.expanduser("~/.local/share/fonts/lmroman10-regular.otf")]


def _serif_family():
    for path in _LM_CANDIDATES:
        if os.path.exists(path):
            lm_dir = os.path.dirname(path)
            for f in os.listdir(lm_dir):
                if f.startswith("lmroman10-") and f.endswith(".otf"):
                    font_manager.fontManager.addfont(os.path.join(lm_dir, f))
            return font_manager.FontProperties(fname=path).get_name()
    names = {f.name for f in font_manager.fontManager.ttflist}
    return "Latin Modern Roman" if "Latin Modern Roman" in names else "DejaVu Serif"


FAMILY = None   # set by apply(): the serif family actually used


def apply():
    """Apply the shared rcParams."""
    global FAMILY
    family = FAMILY = _serif_family()
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [family, "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": TEXT,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,          # turn on per-axis where axes have meaning
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })


def meaningful_grid(ax):
    """Light grey grid, for axes whose coordinates have meaning."""
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def save(fig, path_without_extension):
    """Write ``<path>.pdf`` and ``<path>.png`` (dpi 200)."""
    p = Path(path_without_extension)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p.with_suffix(".pdf"))
    fig.savefig(p.with_suffix(".png"), dpi=200)


apply()
