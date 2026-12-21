"""Common style of the result figures: Times-like serif text, boxed axes with inward ticks on all four sides, no grid,
framed legends and vector PDF output at the column widths of the double-column Elsevier layout."""
import glob
import os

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
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.8, "axes.edgecolor": "k",
    "axes.grid": False, "axes.axisbelow": False, "axes.labelpad": 2.5, "lines.linewidth": 1.2, "lines.markersize": 4.0,
    "lines.markeredgewidth": 1.0, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 3.2, "ytick.major.size": 3.2, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
    "xtick.major.pad": 3, "ytick.major.pad": 2.5, "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "k",
    "legend.framealpha": 1.0, "legend.facecolor": "w", "legend.borderpad": 0.35, "legend.handletextpad": 0.5,
    "legend.labelspacing": 0.25, "legend.columnspacing": 1.2, "legend.borderaxespad": 0.45, "patch.linewidth": 0.6,
    "hatch.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "standard", "savefig.dpi": 400,
    "image.interpolation": "nearest", "axes.spines.top": True, "axes.spines.right": True,
    "axes.titlelocation": "center"})

PW, PH = 2.35, 1.60   # size of one panel in every result figure with one or two panels per row (in)
SUB_FS = 8            # sub-label "(a) ..." below each panel

OUT = os.environ.get("PGAIF_FIGURES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdf"))


def grid_figure(draw, nrows, ncols, labels=None, pw=PW, ph=PH, L=0.62, gap=0.85, width=W2, legend=None,
                row_space=0.18, pad=0.07, margin=0.04, passes=4):
    """Figure of nrows x ncols panels of equal size pw x ph (in), laid out from the top.

    draw(fig, axs) fills axs[r][c] (it may add colorbars) and may return an object for legend(fig, out, anchor), which
    places a figure legend at the top. The passes measure the drawn ink and fix the top margin, the gaps between the
    rows, the height and the horizontal offset, so that each sub-label sits `pad` below the lowest ink of its row,
    `row_space` separates a sub-label from the next row, and the ink is centred on the page width."""
    top, gaps, dx, H = 0.2, [1.0] * (nrows - 1), 0.0, 1.0 + nrows * (ph + 1.2)
    for it in range(passes):
        fig = plt.figure(figsize=(width, H))
        axs, ytop, y = [], [], top
        for r in range(nrows):
            ytop.append(y)
            axs.append([fig.add_axes([(dx + L + c * (pw + gap)) / width, (H - y - ph) / H, pw / width, ph / H])
                        for c in range(ncols)])
            y += ph + (gaps[r] if r < nrows - 1 else 0.0)
        out = draw(fig, axs)
        lg = frame_legend(legend(fig, out, (0.5, 1 - margin / H))) if legend else None
        fig.canvas.draw(); rd = fig.canvas.get_renderer(); dpi = fig.dpi
        rows_ax, below, over = [], [], []
        for r in range(nrows):
            y0, y1 = H - ytop[r] - ph, H - ytop[r]
            ra = [a for a in fig.axes if y0 - 1e-3 <= (a.get_position().y0 + a.get_position().y1) / 2 * H <= y1 + 1e-3]
            bbs = [a.get_tightbbox(rd) for a in ra]
            rows_ax.append(ra)
            over.append(max(0.0, max(b.y1 for b in bbs) / dpi - y1))
            ink0 = min(b.y0 for b in bbs) / dpi
            if labels:
                ts = []
                for a, t in zip(axs[r], labels[r]):
                    p_ = a.get_position()
                    ts.append(fig.text((p_.x0 + p_.x1) / 2, (ink0 - pad) / H, t, ha="center", va="top", fontsize=SUB_FS))
                fig.canvas.draw()
                ink0 = min(t.get_window_extent(rd).y0 for t in ts) / dpi
            below.append(y0 - ink0)
        xb = [a.get_tightbbox(rd) for a in fig.axes] + [t.get_window_extent(rd) for t in fig.texts]
        x0, x1 = min(b.x0 for b in xb) / dpi, max(b.x1 for b in xb) / dpi
        if it == passes - 1:
            fig._layout_report = dict(left=round(x0, 3), right=round(width - x1, 3), height=round(H, 3))
            return fig
        plt.close(fig)
        lh = lg.get_window_extent(rd).height / dpi + 0.10 if lg else 0.0
        top = margin + lh + over[0]
        gaps = [below[r] + row_space + over[r + 1] for r in range(nrows - 1)]
        H = top + nrows * ph + sum(gaps) + below[-1] + margin
        dx += ((width - x1) - x0) / 2


def frame_legend(lg):
    lg.get_frame().set_linewidth(0.7)
    return lg


def save(fig, name):
    """Vector PDF without a creation date, so that a rerun reproduces the file."""
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".pdf")
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    return path
