"""Figs. 3 to 8 of the manuscript and the data panels of Fig. 1, drawn from results/ (written by scripts/02 to 04).

Layout: every panel of a figure with one or two panels per row has the same size (style.PW x style.PH), every sub-label sits
at the same distance below its row, and each figure is centred on the text width.

Style: boxed axes with inward ticks, no grid, saturated colours without green, black edges on filled marks and framed
legends. Each operating condition keeps one colour, marker and line style in every figure, and the single conditions
share the colour of the evidence block that carries them (wind and dynamics, obstacle and safety, sensor and
consistency, actuator and actuation). PG-AIF is blue and the CUSUM comparator grey. Every colour is repeated by a
marker, hatch or line style, so each figure stays readable in greyscale.
"""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from style import plt, WC, frame_legend, grid_figure, save  # noqa: E402  (sets the rcParams)
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

# ------------------------------------------------------------------ palette
BLUE = "#0072BD"; ORANGE = "#D95319"; GOLD = "#B8860B"; PURPLE = "#7E2F8E"; RED = "#A2142F"; BROWN = "#8C564B"
NAVY = "#123E73"; SKY = "#5B9BD5"; BLACK = "#000000"; GRAY = "#6B6B6B"
SEQ = LinearSegmentedColormap.from_list("seq", ["#FFFFFF", "#8DB8E0", "#2C6FB4", NAVY, "#08203F"])
# diverging map that reuses the blue ramp of SEQ below zero and the warm colours of the palette above zero
DIV = LinearSegmentedColormap.from_list("div", ["#08203F", NAVY, "#2C6FB4", "#8DB8E0", "#FFFFFF",
                                                "#F2B08F", ORANGE, RED, "#5C0A1C"])


def lum(c):
    r, g, b = to_rgb(c)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def tcol(rgba):
    return "w" if lum(rgba[:3]) < 0.45 else "k"


def bar_patch(c, h, fill=None):
    return Patch(facecolor=fill or c, edgecolor="k" if fill is None else c, hatch=h, lw=0.6)


def hbar(ax, x, v, w, c, h="", fill=None, **kw):
    """Bar with a black edge; with fill='w' the bar is white with hatching in colour c."""
    if fill is None:
        ax.bar(x, v, w, color=c, edgecolor="k", hatch=h, lw=0.6, zorder=2, **kw)
    else:
        ax.bar(x, v, w, color=fill, edgecolor=c, hatch=h, lw=0.8, zorder=2, **kw)
        ax.bar(x, v, w, color="none", edgecolor="k", lw=0.6, zorder=3, **kw)


BLOCK = {"D": (BLUE, "-", "Dynamics (D)"), "S": (ORANGE, "--", "Safety (S)"), "C": (GOLD, "-.", "Consistency (C)"),
         "A": (PURPLE, ":", "Actuation (A)")}
MODELS7 = ["PG-AIF", "PG-AIF instantaneous", "Logistic reg.", "RBF-SVM", "Random forest", "XGBoost", "TinyTCN", "Residual signature"]
SHORT = {"PG-AIF instantaneous": "PG-AIF instant."}
CLS = ["Wind", "Obstacle", "Sensor", "GNSS drift", "Actuator", "Payload", "W+S", "O+A"]
# one colour, marker and line style per operating condition, used in every figure
CLASS = {"Wind": (BLUE, "o", "-"), "Obstacle": (ORANGE, "s", "--"), "Sensor": (GOLD, "^", "-."),
         "GNSS drift": (RED, "v", (0, (3, 1.2, 1, 1.2, 1, 1.2))), "Actuator": (PURPLE, "D", ":"),
         "Payload": (BROWN, "P", (0, (5, 1.5, 1, 1.5))), "W+S": (BLACK, "X", "-"), "O+A": (GRAY, "*", "-")}
CSTY = {k: v[:2] for k, v in CLASS.items()}
CURVES = CLS
LONG = {"Actuator": "Actuator degradation", "Obstacle": "Obstacle proximity", "Payload": "Payload shift"}
S = ["Nominal", "Wind", "Obstacle", "Sensor", "GNSS drift", "Actuator", "Payload", "W+S", "O+A"]
PROT = ["iid", "mission", "magnitude"]; PLAB = ["IID", "Held-out mission", "Held-out magnitude"]
DT = 0.05

# ------------------------------------------------------------------ data
D = os.environ.get("PGAIF_RESULTS", os.path.join(os.path.dirname(HERE), "results"))
mr = json.load(open(os.path.join(D, "main_results.json")))
xr = json.load(open(os.path.join(D, "extra_results.json")))
th = pickle.load(open(os.path.join(D, "theory.pkl"), "rb"))
iu = np.triu_indices(9, 1)
bcu, lre, lrs = th["bc_up"][iu], th["lr_error"][iu], th["lr_error_sampled"][iu]
ev = th["event_rate"]
k_up = float(th["kappa"][1:, 0].max()); k_lo = float(th["kappa"][0, 1:].max())


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def heat(ax, M, rows, cols, fs=7.0):
    norm = Normalize(0, 100)
    im = ax.imshow(M, cmap=SEQ, norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=fs, color=tcol(SEQ(norm(M[i, j]))))
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    ax.tick_params(top=False, right=False, length=0)
    return im


def cbar(fig, ax, im, label_text, ticks, dx=0.07, extend="neither"):
    p = ax.get_position(); W = fig.get_size_inches()[0]
    cx = fig.add_axes([p.x1 + dx / W, p.y0, 0.08 / W, p.height])
    cb = fig.colorbar(im, cax=cx, ticks=ticks, extend=extend)
    cb.ax.tick_params(labelsize=7, direction="in", length=2.5); cb.outline.set_linewidth(0.7)
    cb.set_label(label_text, fontsize=8, labelpad=2)
    return cb


def above(ax, ncol, **kw):
    """Framed legend just above the axes, spanning its width."""
    return frame_legend(ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02, 1.0, 0.1), mode="expand", ncol=ncol,
                                  borderaxespad=0.0, **kw))


# ------------------------------------------------------------------ Fig. 4: isolation
def fig_isolation():
    def draw(fig, axs):
        ax = axs[0][0]
        rowlab = [SHORT.get(m, m) for m in MODELS7]
        heat(ax, np.array([100 * np.array(mr["magnitude"]["models"][m]["recall"]) for m in MODELS7]), rowlab, S)
        ax.set_xlabel("True state", labelpad=1)
    return grid_figure(draw, 1, 1, None, width=WC, L=0.86)


# ------------------------------------------------------------------ Fig. 5: signatures and faithfulness
CHAN = [r"$e_p$", r"$e_v$", r"$e_a$", r"$e_\omega$", r"$d_{\min}$", r"$\rho_{\rm coll}$", r"$v_c$", r"$t_{\rm margin}$",
        r"$r_{\rm IG}$", r"$r_h$", r"$r_{\rm innov}$", r"$\sigma_{\rm sens}$", r"$u_{\rm effort}$", r"$r_{\rm cmd}$",
        r"$s_{\rm sat}$", r"$\Delta u$"]


def _fmt(v):
    s = "0.0" if abs(v) < 0.05 else (f"{v:.0f}" if abs(v) >= 9.95 else f"{v:.1f}")
    return s.replace("-", "\u2212")


def fig_fingerprint():
    def draw(fig, axs):
        ax = axs[0][0]
        M = th["fingerprint"]; norm = Normalize(-4, 4)
        im = ax.imshow(M, cmap=DIV, norm=norm, aspect="auto")
        for i in range(9):
            for j in range(16):
                ax.text(j, i, _fmt(M[i, j]), ha="center", va="center", fontsize=6.8, color=tcol(DIV(norm(M[i, j]))))
        ax.set_yticks(range(9)); ax.set_yticklabels(S)
        ax.set_xticks(range(16)); ax.set_xticklabels(CHAN, fontsize=7.5); ax.tick_params(top=False, right=False, length=0, pad=1.5)
        for b in (3.5, 7.5, 11.5):
            ax.axvline(b, color="k", lw=0.9)
        trf = blended_transform_factory(ax.transData, ax.transAxes)
        for k, b in enumerate("DSCA"):
            ax.plot([4 * k - 0.35, 4 * k + 3.35], [1.045, 1.045], color="k", lw=0.8, transform=trf, clip_on=False)
            ax.text(4 * k + 1.5, 1.07, b, transform=trf, ha="center", va="bottom", fontsize=8)
        cb = cbar(fig, ax, im, "Standardized class mean", [-4, -2, 0, 2, 4], extend="both")
        cb.ax.set_yticklabels([f"{t:g}".replace("-", "\u2212") for t in [-4, -2, 0, 2, 4]])
    return grid_figure(draw, 1, 1, None, pw=5.86, ph=1.95, L=0.62)


# ------------------------------------------------------------------ Fig. 7: episodes
EPI = [("Obstacle", "Obstacle"), ("GNSS drift", "GNSS drift"), ("Actuator", "Actuator")]


def fig_episodes():
    tk = np.arange(300) * DT; s0 = 10

    def draw(fig, axs):
        for col, (key, short) in enumerate(EPI):
            e = th["episodes"][key]
            at, ab = axs[0][col], axs[1][col]
            at.plot(tk[s0:], e["pd"][s0:], color=BLACK, lw=1.2, ls="-", zorder=3)
            at.plot(tk[s0:], e["qtrue"][s0:], color=CLASS[key][0], lw=1.3, ls=(0, (3.2, 1.4)), zorder=4)
            blk = e["block"]
            for b in "DSCA":
                c, ls, _ = BLOCK[b]
                ab.plot(tk[s0:], blk[s0:, "DSCA".index(b)], color=c, ls=ls, lw=0.95, zorder=3)
            ab.axhline(0, color="k", lw=0.5); ab.set_yscale("symlog", linthresh=1.0, linscale=0.8)
            ab.set_ylim(-300, 6000); ab.set_yticks([-100, -10, -1, 0, 1, 10, 100, 1000])
            ab.set_yticklabels(["\u2212100", "\u221210", "\u22121", "0", "1", "10", "100", "1000"])
            ab.yaxis.set_minor_locator(plt.NullLocator())
            for ax in (at, ab):
                for xb in (e["k_on"] * DT, e["k_off"] * DT):
                    ax.axvline(xb, color=GRAY, lw=0.8, ls=(0, (4, 2)), zorder=2)
                ax.set_xlim(0.5, 15); ax.set_xticks([1, 4, 7, 10, 13]); ax.set_xlabel("Time (s)")
                if col > 0:
                    ax.tick_params(labelleft=False)
            at.set_ylim(-0.03, 1.06); at.set_yticks([0, 0.5, 1])
            if col == 0:
                at.set_ylabel("Posterior"); ab.set_ylabel(r"$\varepsilon_k^b(c)$ (nats)", labelpad=1)

    def leg(fig, out, anchor):
        qh = tuple(Line2D([], [], color=CLASS[k][0], lw=1.3, ls=(0, (3.2, 1.4))) for k in ("Obstacle", "GNSS drift", "Actuator"))
        h1 = [Line2D([], [], color=BLACK, lw=1.2), qh, Line2D([], [], color=GRAY, lw=0.8, ls=(0, (4, 2)))]
        h2 = [Line2D([], [], color=BLOCK[b][0], ls=BLOCK[b][1], lw=1.0) for b in "DSCA"]
        labs = [r"Detection score $P_k^{\rm d}$", r"True-state posterior $q_k(c)$", "Intervention on/off"] + \
            [BLOCK[b][2] for b in "DSCA"]
        return fig.legend(h1 + h2, labs, loc="upper center", bbox_to_anchor=anchor, ncol=4, handlelength=2.0, columnspacing=1.2,
                          handler_map={tuple: HandlerTuple(ndivide=None, pad=0.1)})
    al = {k: th["episodes"][k]["alpha"] for k, _ in EPI}
    top = [f"({'abc'[i]}) {sh}, $\\alpha={al[k]:.2f}$" for i, (k, sh) in enumerate(EPI)]
    bot = [f"({'def'[i]}) Block evidence, {sh.lower().replace('gnss', 'GNSS')}" for i, (k, sh) in enumerate(EPI)]
    return grid_figure(draw, 2, 3, [top, bot], pw=2.08, ph=1.30, L=0.58, gap=0.17, legend=leg)


# ------------------------------------------------------------------ Fig. 3: theory checks
def gamma_l(l, pa, p0):
    return np.logaddexp(np.log(pa) + l, np.log(1 - p0)) - np.logaddexp(np.log(1 - pa) + l, np.log(p0))


def pred_delay(xi, l0, gam, pa, p0, kmax=400):
    lg = np.log(gam / (1 - gam)); l = l0
    for k in range(1, kmax + 1):
        l = gamma_l(l, pa, p0) + xi
        if l >= lg:
            return (k - 1) * DT
    return np.nan


def fig_theory():
    lp = th["lumped"]; xm = th["xi_min"]
    xg = np.r_[np.linspace(xm * 1.0005, 1, 200), np.logspace(0, 1.5, 60)]
    dg = np.array([pred_delay(x, th["pre_onset_logodds"], th["gamma"], lp["phia"], lp["phi0"]) for x in xg])

    def draw(fig, axs):
        (ax_a, ax_b), (ax_c, ax_d) = axs
        for c_ in CLS:
            r = ev[ev[:, 0] == S.index(c_)]; col, mk = CSTY[c_]
            ax_a.plot(r[:, 1], r[:, 4], mk, ms=2.8, mfc="none", mec=col, mew=0.75, ls="none", zorder=3, label=c_)
        ax_a.plot(xg, dg, color="k", lw=1.0, zorder=4, label="Corollary 1")
        ax_a.axvline(xm, color="k", lw=0.9, ls=(0, (4, 2)), zorder=2)
        ax_a.text(xm - 0.006, 0.90, r"$\bar\xi_{\min}(\gamma)$", transform=ax_a.get_xaxis_transform(), ha="right", va="center",
                  fontsize=7.5)
        ax_a.set_xscale("symlog", linthresh=0.1, linscale=0.6); ax_a.set_xlim(-1, 30)
        dmax = np.nanmax(ev[:, 4]); ax_a.set_ylim(-0.1, max(2.0, 1.05 * dmax))
        ax_a.set_xticks([-1, -0.1, 0, 0.1, 1, 10]); ax_a.set_xticklabels(["\u22121", "\u22120.1", "0", "0.1", "1", "10"])
        ax_a.set_xlabel(r"Early evidence rate $\bar\xi$ (nats per frame)"); ax_a.set_ylabel("First-detection delay (s)")
        above(ax_a, 5, handletextpad=0.15, columnspacing=0.4, markerscale=1.3, handlelength=1.3)
        floor = 3e-5
        et = np.where(lre > 0, lre, floor); es = np.where(lrs > 0, lrs, floor)
        ax_b.plot(bcu, et, "o", ms=3.4, mfc=BLUE, mec="k", mew=0.4, ls="none", zorder=3, label="Test frames")
        ax_b.plot(bcu, es, "s", ms=3.2, mfc="w", mec=ORANGE, mew=0.9, ls="none", zorder=4, label="Frames drawn from the emissions")
        xx = np.logspace(-9, 0.2, 20)
        ax_b.plot(xx, xx / 2, color="k", lw=0.9, ls=(0, (4, 2)), zorder=2, label=r"Theorem 2, $\frac{1}{2}\mathrm{BC}$")
        ax_b.set_xscale("log"); ax_b.set_yscale("log"); ax_b.set_xlim(1e-8, 1.5); ax_b.set_ylim(1.5e-5, 3.0)
        ax_b.set_xlabel(r"Bound on $\mathrm{BC}_{ij}^{\mathcal{B}}$"); ax_b.set_ylabel("Likelihood-ratio error")
        above(ax_b, 2, handletextpad=0.3, columnspacing=0.6, handlelength=1.6)
        g = th["prior_gain_true_vs_nominal"]
        ax_c.hist(g, bins=np.linspace(-13, 13, 105), color=BLUE, edgecolor="k", lw=0.3, zorder=2)
        ax_c.set_yscale("log")
        for x_ in (k_up, -k_lo):
            ax_c.axvline(x_, color="k", lw=0.9, ls=(0, (4, 2)), zorder=3)
        ax_c.text(k_up + 0.35, 2.2e4, r"$\kappa_{c0}$", ha="left", va="center", fontsize=7.5)
        ax_c.text(-k_lo + 0.35, 2.2e4, r"$-\kappa_{0c}$", ha="left", va="center", fontsize=7.5)
        ax_c.set_xlim(-13, 13); ax_c.set_ylim(0.7, 1e5)
        ax_c.set_xlabel(r"Prior gain $\log\{m_k^{-}(c)/m_k^{-}(0)\}$ (nats)"); ax_c.set_ylabel("Active frames")
        SEN = [("GNSS", BLUE, "o"), ("Accelerometer", ORANGE, "s"), ("Gyroscope", GOLD, "^"), ("Barometer", PURPLE, "D")]
        for k, col, mk in SEN:
            ax_d.plot(bcu, th["bc_up_sensor"][k][iu], mk, ms=3.2, mfc="none", mec=col, mew=0.9, ls="none", label=k, zorder=3)
        ax_d.plot([1e-9, 2], [1e-9, 2], color="k", lw=0.9, ls=(0, (4, 2)), zorder=2)
        ax_d.set_xscale("log"); ax_d.set_yscale("log"); ax_d.set_xlim(1e-8, 1.5); ax_d.set_ylim(1e-8, 1.5)
        ax_d.set_yticks([1e-6, 1e-4, 1e-2, 1]); ax_d.set_xlabel(r"Bound on $\mathrm{BC}_{ij}^{\mathcal{B}}$, all channels")
        ax_d.set_ylabel("Bound, sensor withdrawn")
        frame_legend(ax_d.legend(loc="lower right", handletextpad=0.3))
    return grid_figure(draw, 2, 2, [["(a) Early evidence rate and detection delay", "(b) Bhattacharyya bound and frame error"],
                                    ["(c) Prior gain and its bounds", "(d) Bound under the loss of a sensor"]], L=0.62, gap=0.82)


# ------------------------------------------------------------------ Fig. 6: online detection
def dot_rows(ax, ypos, labels):
    """Horizontal guide lines and category labels of a dot plot, first row on top."""
    for y in ypos:
        ax.axhline(y, color="#BDBDBD", lw=0.5, zorder=1)
    ax.set_yticks(ypos); ax.set_yticklabels(labels); ax.set_ylim(ypos[-1] + 0.6, ypos[0] - 0.6)
    ax.tick_params(axis="y", right=False, length=0)


def fig_online():
    def draw(fig, axs):
        ax_a, ax_b = axs[0]
        oc = mr["iid"]["models"]["PG-AIF"]["onset_curves"]; tt = (np.arange(100) - 20) * DT
        gam = mr["iid"]["models"]["PG-AIF"]["gamma"]
        for k in CLS:
            c, mk, ls = CLASS[k]
            ax_a.plot(tt, np.array(oc[k]), color=c, ls=ls, marker=mk, markevery=(4, 9), ms=2.8, mfc="w", mec=c, mew=0.85, lw=1.1,
                      label=k)
        ax_a.axhline(gam, color="k", lw=0.8, ls=(0, (4, 2)))
        ax_a.text(-0.85, gam + 0.03, r"$\gamma$", ha="left", va="bottom", fontsize=7.5)
        ax_a.axvline(0, color="k", lw=0.8, ls=(0, (1.5, 1.5)))
        ax_a.set_xlim(-1, 4); ax_a.set_ylim(-0.03, 1.05)
        ax_a.set_xlabel("Time from onset (s)"); ax_a.set_ylabel(r"Mean detection score $P_k^{\rm d}$")
        frame_legend(ax_a.legend(loc="lower right", borderaxespad=0.35, labelspacing=0.12, ncol=2, columnspacing=0.6,
                                 handlelength=1.8, handletextpad=0.3))
        METH = [("PG-AIF", BLUE, "", None), ("PG-AIF instantaneous", BLUE, "////", "w"), ("XGBoost + HMM", GRAY, "", None)]
        bw = 0.26
        for k, (nm, c, h, fill) in enumerate(METH):
            ai = mr["iid"]["models"][nm]["alarm_isolation"] if nm.startswith("PG-AIF") else xr["online_iid"][nm]["alarm_isolation"]
            for j, c_ in enumerate(CLS):
                hbar(ax_b, j + (k - 1) * bw, ai["correct_delay_class"][c_], bw, c, h, fill=fill)
        ax_b.set_xticks(range(8)); ax_b.set_xticklabels(CLS, rotation=30, ha="right", rotation_mode="anchor")
        ax_b.set_xlim(-0.6, 7.6); ax_b.tick_params(axis="x", top=False, length=0)
        ax_b.set_ylim(0, 2.6); ax_b.set_yticks([0, 0.5, 1.0, 1.5, 2.0]); ax_b.set_ylabel("Correct isolation (s)")
        frame_legend(ax_b.legend([bar_patch(BLUE, ""), bar_patch(BLUE, "////", "w"), bar_patch(GRAY, "")],
                                 ["PG-AIF", "PG-AIF instant.", "XGBoost + HMM"], loc="upper left", handlelength=1.4))
    return grid_figure(draw, 1, 2, [["(a) Mean detection score aligned on the onset", "(b) Time to the first correct isolation"]],
                       L=0.62, gap=0.85)


# ------------------------------------------------------------------ Fig. 8: ablation
ABL = ["Full PG-AIF", "One component", "Four components", "Full covariance in blocks", "No block structure", "Raw sensor channels",
       "Stationary prior", "Unit temperature", "Stationary prior, unit temperature"]
ABL_LAB = {"Full PG-AIF": "PG-AIF", "Full covariance in blocks": "Full block covariance", "Raw sensor channels": "Raw channels",
           "Stationary prior, unit temperature": "Stationary prior, $T=1$", "Unit temperature": "Markov prior, $T=1$"}


def fig_ablation():
    def draw(fig, axs):
        ax = axs[0][0]
        y = np.arange(len(ABL))
        vi = np.array([100 * xr["ablation_iid"][a]["macro_f1"] for a in ABL])
        vm = np.array([100 * xr["ablation_magnitude"][a]["macro_f1"] for a in ABL])
        dot_rows(ax, y, [ABL_LAB.get(a, a) for a in ABL])
        for yy, a_, b_ in zip(y, vi, vm):
            ax.plot([a_, b_], [yy, yy], color=BLUE, lw=0.8, zorder=2)
        ax.plot(vi, y, "o", ms=4.4, mfc=BLUE, mec="k", mew=0.6, ls="none", zorder=3, label="IID")
        ax.plot(vm, y, "o", ms=4.4, mfc="w", mec=BLUE, mew=1.1, ls="none", zorder=3, label="Held-out magnitude")
        ax.set_xlim(50, 101.5); ax.set_xlabel("Event macro-F1 (%)")
        frame_legend(ax.legend(loc="lower left", borderaxespad=0.35, handletextpad=0.3))
    return grid_figure(draw, 1, 1, None, width=WC, L=1.05)


# ------------------------------------------------------------------ Fig. 1: data panels of the framework
F1 = [("D", BLUE, "-", 2, r"$e_a$"), ("S", ORANGE, "--", 4, r"$d_{\min}$"), ("C", GOLD, "-.", 9, r"$r_h$"),
      ("A", PURPLE, ":", 13, r"$r_{\rm cmd}$")]


def fig1_panels(out=os.path.join(HERE, "tikz")):
    """Evidence and outputs of the obstacle episode of Fig. 7, drawn for the framework diagram (Fig. 1)."""
    e = th["episodes"]["Obstacle"]
    pool = np.load(os.path.join(os.path.dirname(HERE), "data", "pool.npz"))
    n = int(np.flatnonzero((pool["m_state"] == 2) & (pool["m_k_on"] == e["k_on"]) & (pool["m_k_off"] == e["k_off"])
                           & (pool["m_mission"] == e["mission"]) & (np.abs(pool["m_alpha"] - e["alpha"]) < 1e-9))[0])
    E = pool["E"][n]; tk = np.arange(E.shape[0]) * DT; s0 = 10; ton, toff = e["k_on"] * DT, e["k_off"] * DT
    pre = slice(s0, e["k_on"])
    # evidence: one channel per block, standardized by its own frames before the onset
    fig = plt.figure(figsize=(3.30 / 2.54, 3.50 / 2.54))
    for i, (b, c, ls, ch, lab) in enumerate(F1):
        ax = fig.add_axes([0.27, 0.81 - 0.185 * i, 0.66, 0.15])
        x = (E[:, ch] - E[pre, ch].mean()) / (E[pre, ch].std() + 1e-9)
        ax.plot(tk[s0:], x[s0:], color=c, ls=ls, lw=0.9)
        for xb in (ton, toff):
            ax.axvline(xb, color=GRAY, lw=0.6, ls=(0, (3, 2)))
        ax.set_xlim(0.5, 15); ax.set_yticks([])
        for sp in ("top", "right", "left") if i == 3 else ("top", "right", "left", "bottom"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="x", which="both", top=False, bottom=(i == 3), length=2, labelsize=6.5, labelbottom=(i == 3))
        ax.set_xticks([0, 5, 10, 15])
        ax.text(-0.05, 0.5, f"{b}  {lab}", transform=ax.transAxes, ha="right", va="center", fontsize=7)
    ax.set_xlabel("Time (s)", fontsize=7, labelpad=1)
    fig.savefig(os.path.join(out, "fig1_evidence.pdf"), metadata={"CreationDate": None, "ModDate": None}); plt.close(fig)
    # outputs: detection score and posterior of the true state, block evidence at the alarm
    ka = int(np.argmax(e["pd"] >= th["gamma"]))
    fig = plt.figure(figsize=(4.20 / 2.54, 3.50 / 2.54))
    ax = fig.add_axes([0.19, 0.66, 0.76, 0.30])
    ax.plot(tk[s0:], e["pd"][s0:], color=BLACK, lw=1.0)
    ax.plot(tk[s0:], e["qtrue"][s0:], color=ORANGE, lw=1.0, ls=(0, (3.2, 1.4)))
    ax.axhline(th["gamma"], color=GRAY, lw=0.6, ls=(0, (3, 2)))
    ax.set_xlim(0.5, 15); ax.set_ylim(-0.05, 1.08); ax.set_yticks([0, 1]); ax.set_xticks([0, 5, 10, 15])
    ax.tick_params(labelsize=6.5, length=2); ax.set_xlabel("Time (s)", fontsize=7, labelpad=1)
    ax.set_ylabel(r"$P_k^{\rm d}$, $q_k(c)$", fontsize=7, labelpad=1)
    ax.text(1.0, th["gamma"] + 0.04, r"$\gamma$", fontsize=7, ha="left", va="bottom")
    ax = fig.add_axes([0.19, 0.20, 0.76, 0.26])
    v = e["block"][ka]
    for i, (b, c, ls, ch, lab) in enumerate(F1):
        ax.barh(i, v[i], color=c, edgecolor="k", lw=0.4, height=0.62)
    ax.set_yticks(range(4)); ax.set_yticklabels([b for b, *_ in F1]); ax.invert_yaxis()
    ax.set_xlim(-2, 1.15 * max(v)); ax.axvline(0, color="k", lw=0.5)
    ax.tick_params(labelsize=6.5, length=2, left=False, right=False)
    ax.set_xlabel(r"$\varepsilon_k^b(c)$ at the alarm (nats)", fontsize=7, labelpad=1)
    fig.savefig(os.path.join(out, "fig1_outputs.pdf"), metadata={"CreationDate": None, "ModDate": None}); plt.close(fig)


FIGS = {"fig_isolation": fig_isolation, "fig_fingerprint": fig_fingerprint, "fig_online": fig_online,
        "fig_episodes": fig_episodes, "fig_theory": fig_theory, "fig_ablation": fig_ablation}
FIGNUM = {"fig_theory": 3, "fig_isolation": 4, "fig_online": 5, "fig_fingerprint": 6, "fig_episodes": 7, "fig_ablation": 8}

if __name__ == "__main__":
    fig1_panels()
    for name in sorted(FIGS, key=FIGNUM.get):
        f = FIGS[name](); path = save(f, name); plt.close(f)
        print(f"Fig. {FIGNUM[name]}: {path}")
