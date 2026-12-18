"""Common style of the result figures: Times-like serif text, left and bottom axis lines with inward ticks on all four
sides, framed legends, dashed reference grids and vector PDF output at the column widths of the double-column Elsevier
layout."""
import glob
import os
import string

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

W2 = 522 / 72.27                # full text width of the double-column Elsevier layout (in)
WC = 252 / 72.27                # column width of the double-column Elsevier layout (in)

for _f in glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-*.otf") + \
        glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre/texgyretermes-*.otf"):
    font_manager.fontManager.addfont(_f)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.8, "axes.edgecolor": "k",
    "axes.grid": False, "axes.axisbelow": False, "axes.labelpad": 2.5, "lines.linewidth": 1.2, "lines.markersize": 4.0,
    "lines.markeredgewidth": 1.0, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 3.2, "ytick.major.size": 3.2, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
    "xtick.major.pad": 3, "ytick.major.pad": 2.5, "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "k",
    "legend.framealpha": 1.0, "legend.facecolor": "w", "legend.borderpad": 0.35, "legend.handletextpad": 0.5,
    "legend.labelspacing": 0.25, "legend.columnspacing": 1.2, "legend.borderaxespad": 0.45, "patch.linewidth": 0.6,
    "hatch.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "standard", "savefig.dpi": 400,
    "image.interpolation": "nearest", "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left"})

OUT = os.environ.get("PGAIF_FIGURES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdf"))
GRIDC = "#9A9A9A"


def label(fig, axs, ys, letters=None):
    """(a), (b), ... centred below each axes; ys is one height in inches or one per axes."""
    H = fig.get_size_inches()[1]
    if not hasattr(ys, "__len__"):
        ys = [ys] * len(axs)
    for ax, c, y in zip(axs, letters or string.ascii_lowercase, ys):
        p = ax.get_position()
        fig.text((p.x0 + p.x1) / 2, y / H, f"({c})", ha="center", va="bottom", fontsize=8.5)


def sublabel(fig, axs, ys, texts, fontsize=8):
    """'(a) description' centred below each axes; ys is one height in inches or one per axes."""
    H = fig.get_size_inches()[1]
    if not hasattr(ys, "__len__"):
        ys = [ys] * len(axs)
    for ax, t, y in zip(axs, texts, ys):
        p = ax.get_position()
        fig.text((p.x0 + p.x1) / 2, y / H, t, ha="center", va="bottom", fontsize=fontsize)


def frame_legend(lg):
    lg.get_frame().set_linewidth(0.7)
    return lg


def kgrid(ax, axis="y"):
    """Thin dashed grid behind the data."""
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, color=GRIDC, lw=0.4, ls=(0, (3, 2.5)), zorder=0)


def save(fig, name):
    """Vector PDF without a creation date, so that a rerun reproduces the file."""
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".pdf")
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    return path
